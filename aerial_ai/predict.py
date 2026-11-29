"""Run single-image or folder inference with a trained classifier."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aerial_ai.data import IMAGE_EXTENSIONS
from aerial_ai.runtime import choose_device, load_model_bundle, load_rgb_image, predict_pil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="An image file or a folder of images.")
    parser.add_argument("--output", type=Path, help="Optional JSON output path.")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    model, checkpoint, device = load_model_bundle(args.checkpoint, choose_device(args.device))
    source = args.input
    if source.is_file():
        image_paths = [source]
    elif source.is_dir():
        image_paths = sorted(
            p for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    else:
        parser.error(f"Input does not exist: {source}")
    if not image_paths:
        parser.error(f"No supported images found in {source}")

    results = []
    for image_path in image_paths:
        image = load_rgb_image(image_path)
        scores = predict_pil(model, image, checkpoint["image_size"], device)
        best_index = max(range(len(scores)), key=scores.__getitem__)
        results.append(
            {
                "image": str(image_path),
                "prediction": checkpoint["class_names"][best_index],
                "confidence": scores[best_index],
                "probabilities": dict(zip(checkpoint["class_names"], scores)),
            }
        )
    rendered = json.dumps(results, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Saved predictions to {args.output}")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
