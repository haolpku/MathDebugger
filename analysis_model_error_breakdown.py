"""
Systematic error-type breakdown by model (R4-W6).

For each model's predictions, computes:
- Confusion matrix per task
- Per-error-type accuracy and F1
- Most common misclassification patterns
- Summary table across all models

Usage:
  python analysis_model_error_breakdown.py \
    --task type_question \
    --dataset math \
    --predictions_dir check_type_question/output \
    --labels check_type_question/data/math.json
"""

import json
import argparse
import os
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report
)


TASK_CONFIG = {
    "type_question": {
        "label_key": "type",
        "categories": ["expression_error", "lack_of_conditions", "contradictions", "unrealistic"],
        "label_map": {"expression_error": 0, "lack_of_conditions": 1, "contradictions": 2, "unrealistic": 3},
    },
    "type_answer": {
        "label_key": "type",
        "categories": ["logic error", "computing error", "expression error"],
        "label_map": {"logic error": 0, "computing error": 1, "expression error": 2},
    },
    "correct_question": {
        "label_key": "type",
        "categories": ["Incorrect", "Correct"],
        "label_map": {"correct": 1, "expression_error": 0, "lack_of_conditions": 0,
                       "contradictions": 0, "unrealistic": 0},
        "pred_map": {"correct": 1, "incorrect": 0},
    },
    "correct_answer": {
        "label_key": "extent",
        "categories": ["Incorrect", "Correct"],
        "label_map": {"no error": 1, "not obvious error": 0, "obvious error": 0},
        "pred_map": {"correct": 1, "incorrect": 0},
    },
}


def extract_labels_preds(task, label_data, pred_data, config):
    labels, preds = [], []
    label_map = config["label_map"]
    label_key = config["label_key"]

    for i in range(min(len(label_data), len(pred_data))):
        lbl_raw = label_data[i][label_key]
        pred_raw = pred_data[i].get("result", "")

        if task.startswith("correct"):
            if lbl_raw not in label_map:
                continue
            labels.append(label_map[lbl_raw])
            preds.append(config.get("pred_map", {}).get(pred_raw, 0))
        else:
            if lbl_raw not in label_map:
                continue
            labels.append(label_map[lbl_raw])
            if pred_raw in label_map:
                preds.append(label_map[pred_raw])
            else:
                preds.append(-1)

    labels = np.array(labels)
    preds = np.array(preds)

    if (preds == -1).any():
        rng = np.random.RandomState(42)
        valid_classes = sorted(set(labels))
        for i in range(len(preds)):
            if preds[i] == -1:
                preds[i] = rng.choice(valid_classes)

    return labels, preds


def analyze_single_model(model_name, labels, preds, categories, task):
    acc = accuracy_score(labels, preds)
    if task.startswith("correct"):
        f1 = f1_score(labels, preds, zero_division=0)
    else:
        f1 = f1_score(labels, preds, average="macro", zero_division=0)

    cm = confusion_matrix(labels, preds, labels=list(range(len(categories))))

    print(f"\n{'─'*50}")
    print(f"Model: {model_name}")
    print(f"  Accuracy: {acc:.4f}, {'Macro-' if not task.startswith('correct') else ''}F1: {f1:.4f}")
    print(f"  N = {len(labels)}, Other/unparsed mapped randomly")

    print(f"\n  Confusion Matrix:")
    header = "  " + f"{'Pred→':<15}" + "".join(f"{c[:12]:<14}" for c in categories)
    print(header)
    for i, row_name in enumerate(categories):
        row_str = "".join(f"{cm[i, j]:<14}" for j in range(len(categories)))
        print(f"  {row_name:<15}{row_str}")

    # Most common misclassifications
    errors = []
    for i in range(len(labels)):
        if labels[i] != preds[i]:
            true_cat = categories[labels[i]] if labels[i] < len(categories) else "?"
            pred_cat = categories[preds[i]] if preds[i] < len(categories) else "?"
            errors.append((true_cat, pred_cat))

    if errors:
        print(f"\n  Top misclassification patterns:")
        for (true_c, pred_c), cnt in Counter(errors).most_common(5):
            print(f"    {true_c} → {pred_c}: {cnt} ({100*cnt/len(labels):.1f}%)")

    return {"model": model_name, "accuracy": acc, "f1": f1}


def main():
    parser = argparse.ArgumentParser(description="Systematic error-type breakdown by model")
    parser.add_argument("--task", required=True, choices=list(TASK_CONFIG.keys()))
    parser.add_argument("--dataset", required=True, choices=["gsm8k", "math"])
    parser.add_argument("--predictions_dir", required=True, help="Directory containing prediction JSONs")
    parser.add_argument("--labels", required=True, help="Path to labels JSON")
    args = parser.parse_args()

    config = TASK_CONFIG[args.task]
    categories = config["categories"]

    with open(args.labels, "r", encoding="utf-8") as f:
        label_data = json.load(f)

    pred_dir = Path(args.predictions_dir)
    pred_files = sorted(pred_dir.glob(f"*{args.dataset}*.json"))

    if not pred_files:
        print(f"No prediction files found matching '*{args.dataset}*.json' in {pred_dir}")
        return

    print(f"{'='*60}")
    print(f"Systematic Error-Type Breakdown")
    print(f"Task: {args.task} | Dataset: {args.dataset} | Labels: {len(label_data)} items")
    print(f"Found {len(pred_files)} prediction files")
    print(f"{'='*60}")

    summary = []
    for pf in pred_files:
        model_name = pf.stem
        try:
            with open(pf, "r", encoding="utf-8") as f:
                pred_data = json.load(f)
            labels, preds = extract_labels_preds(args.task, label_data, pred_data, config)
            result = analyze_single_model(model_name, labels, preds, categories, args.task)
            summary.append(result)
        except Exception as e:
            print(f"\n  Skipping {model_name}: {e}")

    if summary:
        print(f"\n{'='*60}")
        print(f"Summary Table (sorted by accuracy)")
        print(f"{'='*60}")
        print(f"  {'Model':<45} {'Acc':>7} {'F1':>7}")
        print(f"  {'-'*45} {'-'*7} {'-'*7}")
        for s in sorted(summary, key=lambda x: x["accuracy"], reverse=True):
            print(f"  {s['model']:<45} {s['accuracy']:>7.4f} {s['f1']:>7.4f}")


if __name__ == "__main__":
    main()
