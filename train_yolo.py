"""Train an optional Ultralytics YOLOv8 object detector."""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data.yaml"))
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0, help="Data-loader workers; 0 is the most reliable choice on Windows.")
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of training images used per epoch (0, 1].")
    parser.add_argument("--project", type=Path, default=Path("yolo_runs"))
    parser.add_argument("--name", default="bird_drone")
    parser.add_argument("--device", default=None, help="For example: 0, cpu, or leave unset for auto.")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Dataset YAML not found: {args.data}. Run prepare_yolo.py first.")
    if not 0 < args.fraction <= 1:
        parser.error("fraction must be greater than 0 and at most 1")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install optional detection dependencies: pip install -r requirements-yolo.txt") from exc

    model = YOLO(args.weights)
    options = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.image_size,
        "batch": args.batch_size,
        "workers": args.workers,
        "fraction": args.fraction,
        "project": str(args.project),
        "name": args.name,
    }
    if args.device:
        options["device"] = args.device
    model.train(**options)
    print(f"YOLO training finished. Run directory: {args.project / args.name}")


if __name__ == "__main__":
    main()
