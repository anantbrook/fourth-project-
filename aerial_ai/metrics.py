"""Small dependency-free classification metrics."""
from __future__ import annotations


def classification_metrics(y_true: list[int], y_pred: list[int], class_names: list[str]):
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    n_classes = len(class_names)
    matrix = [[0 for _ in range(n_classes)] for _ in range(n_classes)]
    for actual, predicted in zip(y_true, y_pred):
        matrix[actual][predicted] += 1

    total = len(y_true)
    correct = sum(matrix[i][i] for i in range(n_classes))
    per_class = {}
    precision_values, recall_values, f1_values = [], [], []
    for i, name in enumerate(class_names):
        tp = matrix[i][i]
        fp = sum(matrix[row][i] for row in range(n_classes) if row != i)
        fn = sum(matrix[i][col] for col in range(n_classes) if col != i)
        support = sum(matrix[i])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        }
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

    return {
        "accuracy": correct / total if total else 0.0,
        "macro_precision": sum(precision_values) / n_classes if n_classes else 0.0,
        "macro_recall": sum(recall_values) / n_classes if n_classes else 0.0,
        "macro_f1": sum(f1_values) / n_classes if n_classes else 0.0,
        "samples": total,
        "class_names": list(class_names),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def format_classification_report(metrics: dict) -> str:
    rows = [
        "class              precision    recall  f1-score   support",
        "-----------------------------------------------------------",
    ]
    for name, values in metrics["per_class"].items():
        rows.append(
            f"{name:<18} {values['precision']:>9.3f} {values['recall']:>9.3f} "
            f"{values['f1_score']:>9.3f} {values['support']:>9d}"
        )
    rows.extend(
        [
            "-----------------------------------------------------------",
            f"accuracy                                  {metrics['accuracy']:>9.3f} "
            f"{metrics['samples']:>9d}",
            f"macro avg          {metrics['macro_precision']:>9.3f} "
            f"{metrics['macro_recall']:>9.3f} {metrics['macro_f1']:>9.3f} "
            f"{metrics['samples']:>9d}",
        ]
    )
    return "\n".join(rows)
