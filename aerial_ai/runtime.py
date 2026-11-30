"""Shared checkpoint loading and image preprocessing."""
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from aerial_ai.data import IMAGENET_MEAN, IMAGENET_STD
from aerial_ai.models import create_model


def choose_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch installation.")
    if device.type == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise RuntimeError("MPS was requested but is not available in this PyTorch installation.")
    return device


def load_model_bundle(checkpoint_path: str | Path, device: torch.device | None = None):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    device = device or choose_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = create_model(
        checkpoint["model_name"],
        num_classes=len(checkpoint["class_names"]),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint, device


def image_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_rgb_image(path: str | Path) -> Image.Image:
    with Image.open(path) as source:
        return source.convert("RGB")


def predict_pil(model, image: Image.Image, image_size: int, device: torch.device):
    tensor = image_transform(image_size)(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
    return probabilities
