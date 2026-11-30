"""Create a shareable aggregate profile for the local YOLO bird/drone export.

The profile deliberately contains counts and binned geometry only. It never writes
image bytes, labels, filenames, or absolute workstation paths, so it can be
committed and used by the hosted Streamlit dashboard without publishing the data.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLIT_CANDIDATES = {
    "Train": ("Train/Images", "train/images", "images/train"),
    "Validation": ("valid/images", "Valid/Images", "val/images", "images/valid"),
    "Test": ("test/images", "Test/Images", "images/test"),
}
CLASS_NAMES = ("Bird", "drone")
AREA_BINS = (0.0, 0.005, 0.02, 0.06, math.inf)
AREA_LABELS = ("< 0.5%", "0.5–2%", "2–6%", "≥ 6%")
ASPECT_BINS = (0.0, 0.5, 1.0, 2.0, math.inf)
ASPECT_LABELS = ("< 0.5", "0.5–1.0", "1.0–2.0", "≥ 2.0")
QUARTER_LABELS = ("0–25%", "25–50%", "50–75%", "75–100%")


def is_valid_detection_profile(profile: object) -> bool:
    """Check the public JSON shape before using an aggregate profile in the app."""
    if not isinstance(profile, dict):
        return False
    if profile.get("schema_version") != 1 or profile.get("profile_type") != "yolo_detection_aggregate":
        return False
    count_fields = (
        "total_images", "total_labels", "total_paired", "total_unpaired",
        "total_orphan_labels", "invalid_rows",
    )
    split_count_fields = ("images", "labels", "paired", "unpaired", "orphan_labels", "invalid_rows")
    if any(type(profile.get(field)) is not int or profile[field] < 0 for field in count_fields):
        return False

    splits = profile.get("splits")
    if not isinstance(splits, dict):
        return False
    for split_name in SPLIT_CANDIDATES:
        row = splits.get(split_name)
        if not isinstance(row, dict):
            return False
        if any(type(row.get(field)) is not int or row[field] < 0 for field in split_count_fields):
            return False
        objects = row.get("objects")
        if not isinstance(objects, dict) or any(
            type(objects.get(class_name)) is not int or objects[class_name] < 0
            for class_name in CLASS_NAMES
        ):
            return False
    if sum(splits[name]["images"] for name in SPLIT_CANDIDATES) != profile["total_images"]:
        return False
    if sum(splits[name]["labels"] for name in SPLIT_CANDIDATES) != profile["total_labels"]:
        return False
    if sum(splits[name]["paired"] for name in SPLIT_CANDIDATES) != profile["total_paired"]:
        return False
    if sum(splits[name]["unpaired"] for name in SPLIT_CANDIDATES) != profile["total_unpaired"]:
        return False
    if sum(splits[name]["orphan_labels"] for name in SPLIT_CANDIDATES) != profile["total_orphan_labels"]:
        return False
    if sum(splits[name]["invalid_rows"] for name in SPLIT_CANDIDATES) != profile["invalid_rows"]:
        return False

    total_objects = profile.get("total_objects")
    if not isinstance(total_objects, dict) or any(
        type(total_objects.get(class_name)) is not int or total_objects[class_name] < 0
        for class_name in CLASS_NAMES
    ):
        return False

    distributions = profile.get("distributions")
    if not isinstance(distributions, dict):
        return False
    dimensions = {
        "class_by_split": {"Split", "Class", "Annotations"},
        "box_area": {"Bin", "Annotations"},
        "box_aspect_ratio": {"Bin", "Annotations"},
        "box_centers": {"X", "Y", "Annotations"},
    }
    for name, required_fields in dimensions.items():
        rows = distributions.get(name)
        if not isinstance(rows, list) or any(
            not isinstance(row, dict)
            or not required_fields.issubset(row)
            or type(row.get("Annotations")) is not int
            or row["Annotations"] < 0
            for row in rows
        ):
            return False
    total_boxes = sum(total_objects.values())
    if any(
        sum(row["Annotations"] for row in distributions[name]) != total_boxes
        for name in ("class_by_split", "box_area", "box_aspect_ratio", "box_centers")
    ):
        return False
    return True


def _first_existing(root: Path, candidates: Iterable[str]) -> Path | None:
    return next((root / candidate for candidate in candidates if (root / candidate).is_dir()), None)


def _image_files(directory: Path | None) -> list[Path]:
    if directory is None:
        return []
    try:
        return [
            path for path in directory.iterdir()
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
        ]
    except OSError:
        return []


def _bucket(value: float, boundaries: tuple[float, ...]) -> int:
    for index, upper in enumerate(boundaries[1:]):
        if value < upper:
            return index
    return len(boundaries) - 2


def _read_yolo_paths(config_path: Path) -> tuple[bool, bool]:
    """Return config-exists and path-valid flags without depending on PyYAML."""
    if not config_path.is_file():
        return False, False
    raw_paths: dict[str, str] = {}
    try:
        for line in config_path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition(":")
            key = key.strip()
            if separator and key in {"path", "train", "val", "test"}:
                raw_paths[key] = value.strip().strip("\"'")
        root = Path(raw_paths.get("path", ".")).expanduser()
        if not root.is_absolute():
            root = config_path.parent / root
        required = {"train", "val"}
        valid = required.issubset(raw_paths) and all(
            (root / raw_paths[name]).resolve().is_dir()
            for name in ("train", "val", "test")
            if name in raw_paths
        )
    except (OSError, ValueError):
        valid = False
    return True, valid


def scan_detection_dataset(project_root: Path) -> dict:
    """Return aggregate detection data from a common YOLO split layout."""
    root = project_root.expanduser().resolve()
    splits: dict[str, dict] = {}
    area_counts = [0] * len(AREA_LABELS)
    aspect_counts = [0] * len(ASPECT_LABELS)
    center_counts = [[0 for _ in range(4)] for _ in range(4)]
    class_by_split: list[dict] = []

    for split_name, candidates in SPLIT_CANDIDATES.items():
        image_dir = _first_existing(root, candidates)
        if image_dir is None:
            row = {
                "images": 0, "labels": 0, "paired": 0, "unpaired": 0,
                "orphan_labels": 0, "objects": {name: 0 for name in CLASS_NAMES},
                "invalid_rows": 0,
            }
            splits[split_name] = row
            class_by_split.extend({"Split": split_name, "Class": name, "Annotations": 0} for name in CLASS_NAMES)
            continue

        label_dir = image_dir.parent / "labels"
        images = _image_files(image_dir)
        try:
            label_files = [path for path in label_dir.iterdir() if path.is_file() and path.suffix.casefold() == ".txt"] if label_dir.is_dir() else []
        except OSError:
            label_files = []
        image_stems = {path.stem.casefold() for path in images}
        label_stems = {path.stem.casefold() for path in label_files}
        objects = {name: 0 for name in CLASS_NAMES}
        invalid_rows = 0

        for label_path in label_files:
            try:
                rows = label_path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError):
                invalid_rows += 1
                continue
            for row_text in rows:
                parts = row_text.split()
                if not parts:
                    continue
                try:
                    class_id = int(parts[0])
                    x_center, y_center, width, height = (float(value) for value in parts[1:])
                    valid = (
                        class_id in (0, 1)
                        and len(parts) == 5
                        and all(math.isfinite(value) and 0 <= value <= 1 for value in (x_center, y_center, width, height))
                        and width > 0 and height > 0
                    )
                except (TypeError, ValueError):
                    valid = False
                    class_id = -1
                if not valid:
                    invalid_rows += 1
                    continue
                class_name = CLASS_NAMES[class_id]
                objects[class_name] += 1
                area_counts[_bucket(width * height, AREA_BINS)] += 1
                aspect_counts[_bucket(width / height, ASPECT_BINS)] += 1
                x_index = min(3, int(x_center * 4))
                y_index = min(3, int(y_center * 4))
                center_counts[y_index][x_index] += 1

        paired = sum(path.stem.casefold() in label_stems for path in images)
        row = {
            "images": len(images),
            "labels": len(label_files),
            "paired": paired,
            "unpaired": max(0, len(images) - paired),
            "orphan_labels": sum(stem not in image_stems for stem in label_stems),
            "objects": objects,
            "invalid_rows": invalid_rows,
        }
        splits[split_name] = row
        class_by_split.extend(
            {"Split": split_name, "Class": name, "Annotations": objects[name]}
            for name in CLASS_NAMES
        )

    config_exists, config_paths_valid = _read_yolo_paths(root / "data.yaml")
    total_objects = {name: sum(row["objects"][name] for row in splits.values()) for name in CLASS_NAMES}
    return {
        "schema_version": 1,
        "profile_type": "yolo_detection_aggregate",
        "profile_source": "local YOLO scan; aggregate counts and binned geometry only",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "generator": "aerial_ai.dataset_profile",
        "splits": splits,
        "config_exists": config_exists,
        "config_paths_valid": config_paths_valid,
        "total_images": sum(row["images"] for row in splits.values()),
        "total_labels": sum(row["labels"] for row in splits.values()),
        "total_paired": sum(row["paired"] for row in splits.values()),
        "total_unpaired": sum(row["unpaired"] for row in splits.values()),
        "total_orphan_labels": sum(row["orphan_labels"] for row in splits.values()),
        "total_objects": total_objects,
        "invalid_rows": sum(row["invalid_rows"] for row in splits.values()),
        "distributions": {
            "class_by_split": class_by_split,
            "box_area": [{"Bin": label, "Annotations": count} for label, count in zip(AREA_LABELS, area_counts)],
            "box_aspect_ratio": [{"Bin": label, "Annotations": count} for label, count in zip(ASPECT_LABELS, aspect_counts)],
            "box_centers": [
                {"X": QUARTER_LABELS[x_index], "Y": QUARTER_LABELS[y_index], "Annotations": center_counts[y_index][x_index]}
                for y_index in range(4) for x_index in range(4)
            ],
        },
    }


def write_detection_profile(project_root: Path, output_path: Path) -> dict:
    """Scan a project and write its safe, shareable dashboard profile.

    A machine that has only the Git checkout must not replace a useful committed
    profile with an empty scan, so an existing non-empty valid profile is kept
    when no local detection images are available.
    """
    profile = scan_detection_dataset(project_root)
    if profile["total_images"] == 0 and output_path.is_file():
        try:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            if is_valid_detection_profile(existing) and existing["total_images"] > 0:
                return existing
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."), help="Project root containing YOLO split folders.")
    parser.add_argument("--output", type=Path, default=Path("reports/dataset_profile.json"), help="Aggregate JSON profile to write.")
    args = parser.parse_args()
    profile = write_detection_profile(args.data_dir, args.output)
    print(f"Saved dataset profile: {args.output}")
    print(f"Images: {profile['total_images']:,}; labels: {profile['total_labels']:,}; boxes: {sum(profile['total_objects'].values()):,}")


if __name__ == "__main__":
    main()
