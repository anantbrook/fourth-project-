"""Train the custom CNN or one of the torchvision transfer-learning models."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from aerial_ai.data import AerialImageDataset, CLASS_NAMES, class_counts
from aerial_ai.metrics import classification_metrics
from aerial_ai.models import MODEL_NAMES, create_model
from aerial_ai.runtime import choose_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    y_true, y_pred = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())
    metrics = classification_metrics(y_true, y_pred, list(CLASS_NAMES))
    metrics["loss"] = total_loss / max(len(loader.dataset), 1)
    return metrics


def save_training_curve(history: list[dict], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train")
    axes[0].plot(epochs, [row["valid_loss"] for row in history], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="Train")
    axes[1].plot(epochs, [row["valid_accuracy"] for row in history], label="Validation")
    axes[1].plot(epochs, [row["valid_macro_f1"] for row in history], label="Validation macro F1")
    axes[1].set_title("Accuracy and macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/classification_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--model", choices=MODEL_NAMES, default="custom_cnn")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps when supported")
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use torchvision ImageNet weights for transfer-learning models (default: enabled).",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32:
        parser.error("epochs/batch-size must be positive and image-size must be at least 32")
    set_seed(args.seed)
    device = choose_device(args.device)
    train_data = AerialImageDataset(args.data_dir, "train", args.image_size)
    valid_data = AerialImageDataset(args.data_dir, "valid", args.image_size)
    workers = max(args.num_workers, 0)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(train_data, shuffle=True, **loader_options)
    valid_loader = DataLoader(valid_data, shuffle=False, **loader_options)

    model = create_model(args.model, len(CLASS_NAMES), pretrained=args.pretrained)
    model.to(device)
    counts = class_counts(train_data)
    class_weights = torch.tensor(
        [len(train_data) / (len(CLASS_NAMES) * counts[name]) for name in CLASS_NAMES],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    run_dir = args.output_dir / args.model
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best.pt"
    history: list[dict] = []
    best_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    started = time.perf_counter()

    print(f"Device: {device}")
    print(f"Training images: {counts}; validation images: {class_counts(valid_data)}")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        valid_metrics = run_epoch(model, valid_loader, criterion, device)
        scheduler.step(valid_metrics["macro_f1"])
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "valid_loss": valid_metrics["loss"],
            "valid_accuracy": valid_metrics["accuracy"],
            "valid_macro_f1": valid_metrics["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(json.dumps(row))
        if valid_metrics["macro_f1"] > best_f1:
            best_f1 = valid_metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_name": args.model,
                    "model_state_dict": model.state_dict(),
                    "class_names": list(CLASS_NAMES),
                    "image_size": args.image_size,
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225],
                    "best_epoch": best_epoch,
                    "best_validation_macro_f1": best_f1,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after epoch {epoch}.")
                break

    elapsed = time.perf_counter() - started
    if not checkpoint_path.exists():
        raise RuntimeError("Training ended without producing a checkpoint.")
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    save_training_curve(history, run_dir / "training_curves.png")
    summary = {
        "model_name": args.model,
        "data_dir": str(args.data_dir),
        "train_counts": counts,
        "valid_counts": class_counts(valid_data),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "training_seconds": elapsed,
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "pretrained": bool(args.pretrained and args.model != "custom_cnn"),
        "seed": args.seed,
    }
    (run_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Training summary: {run_dir / 'training_summary.json'}")


if __name__ == "__main__":
    main()
