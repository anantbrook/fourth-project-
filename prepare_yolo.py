"""Create an Ultralytics dataset YAML from common YOLO folder layouts."""
from __future__ import annotations

import argparse
from pathlib import Path


def image_dir_candidates(root: Path, aliases: tuple[str, ...]):
    for alias in aliases:
        yield root / "images" / alias
        yield root / alias / "images"
        yield root / alias


def is_image_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(
        child.is_file() and child.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for child in path.iterdir()
    )


def find_image_dir(root: Path, aliases: tuple[str, ...], label: str, required: bool = True):
    for candidate in image_dir_candidates(root, aliases):
        if is_image_dir(candidate):
            return candidate
    if required:
        options = ", ".join(str(path) for path in image_dir_candidates(root, aliases))
        raise FileNotFoundError(f"Could not find {label} images. Checked: {options}")
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, help="Output YAML path (defaults to <data-dir>/data.yaml).")
    parser.add_argument("--class-names", nargs="+", default=["bird", "drone"])
    args = parser.parse_args()

    root = args.data_dir.expanduser().resolve()
    train_dir = find_image_dir(root, ("train", "training"), "train")
    valid_dir = find_image_dir(root, ("val", "valid", "validation"), "validation")
    test_dir = find_image_dir(root, ("test", "testing"), "test", required=False)
    yaml_path = args.output or root / "data.yaml"
    yaml_path = yaml_path.expanduser().resolve()

    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML is required; install it with: pip install PyYAML") from exc

    config = {
        "path": str(root),
        "train": str(train_dir.resolve()),
        "val": str(valid_dir.resolve()),
        "names": args.class_names,
    }
    if test_dir is not None:
        config["test"] = str(test_dir.resolve())
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"Created {yaml_path}")
    print(f"Classes, in annotation class-id order: {args.class_names}")
    if test_dir is None:
        print("No test image split was found; train/validation paths were written.")


if __name__ == "__main__":
    main()
