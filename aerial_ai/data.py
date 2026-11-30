"""Dataset discovery and image transforms for the binary classification task."""
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = ("bird", "drone")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_SPLIT_NAMES = {
    "train": ("train", "training"),
    "valid": ("valid", "val", "validation"),
    "test": ("test", "testing"),
}


def resolve_split_dir(data_dir: str | Path, split: str) -> Path:
    """Find a split directory, accepting common names such as val/valid."""
    root = Path(data_dir).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    aliases = _SPLIT_NAMES.get(split, (split,))
    for candidate in (root, root / "classification_dataset"):
        if not candidate.is_dir():
            continue
        children = {p.name.lower(): p for p in candidate.iterdir() if p.is_dir()}
        for alias in aliases:
            if alias.lower() in children:
                return children[alias.lower()]
    expected = ", ".join(aliases)
    raise FileNotFoundError(
        f"Could not find the {split!r} split under {root}. "
        f"Expected a directory named one of: {expected}."
    )


def build_transform(image_size: int, training: bool = False):
    ops = [transforms.Resize((image_size, image_size))]
    if training:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=12),
                transforms.RandomResizedCrop(
                    image_size,
                    scale=(0.94, 1.0),
                    ratio=(0.98, 1.02),
                    antialias=True,
                ),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10),
            ]
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


class AerialImageDataset(Dataset):
    """Read the expected split/class folder layout with stable bird/drone labels."""

    def __init__(self, data_dir: str | Path, split: str, image_size: int = 224):
        self.split_dir = resolve_split_dir(data_dir, split)
        self.classes = list(CLASS_NAMES)
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        class_dirs = {p.name.lower(): p for p in self.split_dir.iterdir() if p.is_dir()}
        self.samples: list[tuple[Path, int]] = []
        missing: list[str] = []
        for class_name in self.classes:
            folder = class_dirs.get(class_name)
            if folder is None:
                missing.append(class_name)
                continue
            paths = sorted(
                p for p in folder.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            self.samples.extend((path, self.class_to_idx[class_name]) for path in paths)
            if not paths:
                missing.append(f"{class_name} (no images)")
        if missing:
            raise ValueError(
                f"Missing class folders or images in {self.split_dir}: {', '.join(missing)}. "
                f"Expected folders named {CLASS_NAMES[0]!r} and {CLASS_NAMES[1]!r}."
            )
        self.transform = build_transform(image_size, training=(split == "train"))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Could not read image {path}: {exc}") from exc
        return self.transform(image), label


def class_counts(dataset: AerialImageDataset) -> dict[str, int]:
    counts = {name: 0 for name in CLASS_NAMES}
    for _, label in dataset.samples:
        counts[CLASS_NAMES[label]] += 1
    return counts
