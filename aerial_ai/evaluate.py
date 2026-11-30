"""Evaluate a saved classifier on the test or validation split."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from aerial_ai.data import AerialImageDataset
from aerial_ai.metrics import classification_metrics, format_classification_report
from aerial_ai.runtime import choose_device, load_model_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/classification_dataset"))
    parser.add_argument("--split", choices=("test", "valid"), default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = choose_device(args.device)
    model, checkpoint, device = load_model_bundle(args.checkpoint, device)
    dataset = AerialImageDataset(args.data_dir, args.split, checkpoint["image_size"])
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(args.num_workers, 0),
        pin_memory=device.type == "cuda",
        persistent_workers=max(args.num_workers, 0) > 0,
    )
    criterion = nn.CrossEntropyLoss()
    y_true, y_pred = [], []
    total_loss = 0.0
    started = time.perf_counter()
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            total_loss += criterion(logits, labels).item() * labels.size(0)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    elapsed = time.perf_counter() - started
    metrics = classification_metrics(y_true, y_pred, dataset.classes)
    metrics.update(
        {
            "model_name": checkpoint["model_name"],
            "split": args.split,
            "loss": total_loss / max(len(dataset), 1),
            "inference_seconds": elapsed,
            "checkpoint": str(args.checkpoint),
        }
    )
    output_dir = args.checkpoint.parent
    suffix = "" if args.split == "test" else f"_{args.split}"
    json_path = output_dir / f"evaluation{suffix}.json"
    report_path = output_dir / f"classification_report{suffix}.txt"
    matrix_path = output_dir / f"confusion_matrix{suffix}.csv"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report = format_classification_report(metrics)
    report_path.write_text(report + "\n", encoding="utf-8")
    with matrix_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["actual/predicted", *dataset.classes])
        for name, row in zip(dataset.classes, metrics["confusion_matrix"]):
            writer.writerow([name, *row])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = metrics["confusion_matrix"]
    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=range(len(dataset.classes)),
        yticks=range(len(dataset.classes)),
        xticklabels=dataset.classes,
        yticklabels=dataset.classes,
        xlabel="Predicted label",
        ylabel="Actual label",
        title=f"Confusion matrix ({args.split})",
    )
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            axis.text(col_index, row_index, str(value), ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(output_dir / f"confusion_matrix{suffix}.png", dpi=160)
    plt.close(figure)

    print(report)
    print(f"Evaluation metrics: {json_path}")


if __name__ == "__main__":
    main()
