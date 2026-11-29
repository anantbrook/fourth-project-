"""Build a Markdown and CSV comparison from completed model evaluations."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("reports/model_comparison.md"))
    args = parser.parse_args()

    rows = []
    if args.artifacts_dir.is_dir():
        for evaluation_path in sorted(args.artifacts_dir.glob("*/evaluation.json")):
            evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
            summary_path = evaluation_path.parent / "training_summary.json"
            summary = (
                json.loads(summary_path.read_text(encoding="utf-8"))
                if summary_path.is_file()
                else {}
            )
            validation_f1 = summary.get("best_validation_macro_f1")
            test_f1 = evaluation.get("macro_f1")
            rows.append(
                {
                    "model": evaluation.get("model_name", evaluation_path.parent.name),
                    "accuracy": evaluation.get("accuracy"),
                    "macro_f1": evaluation.get("macro_f1"),
                    "macro_precision": evaluation.get("macro_precision"),
                    "macro_recall": evaluation.get("macro_recall"),
                    "test_samples": evaluation.get("samples"),
                    "validation_macro_f1": validation_f1,
                    "validation_test_f1_gap": (
                        abs(float(validation_f1) - float(test_f1))
                        if validation_f1 is not None and test_f1 is not None
                        else None
                    ),
                    "training_seconds": summary.get("training_seconds"),
                    "inference_seconds": evaluation.get("inference_seconds"),
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.output.with_suffix(".csv")
    fields = [
        "model",
        "accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "test_samples",
        "validation_macro_f1",
        "validation_test_f1_gap",
        "training_seconds",
        "inference_seconds",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Model Comparison",
        "",
        "Precision, Recall, F1, and accuracy below come from each model's held-out test split. Choose a model using validation macro F1; use test metrics as final evidence rather than for model selection.",
        "",
    ]
    if rows:
        lines.append("| Model | Validation macro F1 | Test macro F1 gap | Accuracy | Test macro F1 | Macro Precision | Macro Recall | Test images | Train seconds | Inference seconds |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in rows:
            def cell(value, digits=3):
                if value is None:
                    return "n/a"
                if isinstance(value, (int, float)) and digits is not None:
                    return f"{value:.{digits}f}"
                return str(value)
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(row["model"]),
                        cell(row["validation_macro_f1"]),
                        cell(row["validation_test_f1_gap"]),
                        cell(row["accuracy"]),
                        cell(row["macro_f1"]),
                        cell(row["macro_precision"]),
                        cell(row["macro_recall"]),
                        cell(row["test_samples"], None),
                        cell(row["training_seconds"], 1),
                        cell(row["inference_seconds"], 2),
                    ]
                )
                + " |"
            )
        validation_rows = [row for row in rows if row["validation_macro_f1"] is not None]
        if validation_rows:
            selected = max(validation_rows, key=lambda row: float(row["validation_macro_f1"]))
            lines.extend(["", f"Validation-based candidate: **{selected['model']}** (validation macro F1 {float(selected['validation_macro_f1']):.3f})."])
        else:
            lines.extend(["", "Validation macro F1 is missing; do not select a model from the held-out test scores."])
    else:
        lines.extend(
            [
                "No evaluated model outputs are available yet.",
                "",
                "Train and evaluate each model, then rerun the comparison command.",
            ]
        )
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved comparison report: {args.output}")
    print(f"Saved comparison data: {csv_path}")


if __name__ == "__main__":
    main()
