"""
Error type × difficulty cross-tabulation analysis (R1-W3 / R2-W3).

Analyzes model performance stratified by both error type AND difficulty level,
showing whether detection difficulty correlates with seed problem difficulty.

Usage:
  python analysis_error_type_difficulty.py \
    --task type_question \
    --predictions_gsm8k check_type_question/output/cot_gsm8k_GPT_gpt-4o.json \
    --predictions_math check_type_question/output/cot_math_GPT_gpt-4o.json \
    --model_name GPT-4o
"""

import json
import argparse
import numpy as np
from collections import defaultdict
from sklearn.metrics import accuracy_score, f1_score


TASK_CONFIG = {
    "correct_question": {
        "label_key": "type",
        "label_map": {"correct": 1, "expression_error": 0, "lack_of_conditions": 0,
                       "contradictions": 0, "unrealistic": 0},
        "pred_map": {"correct": 1, "incorrect": 0},
        "error_types": ["expression_error", "lack_of_conditions", "contradictions", "unrealistic", "correct"],
        "metric": "binary",
    },
    "correct_answer": {
        "label_key": "extent",
        "label_map": {"no error": 1, "not obvious error": 0, "obvious error": 0},
        "pred_map": {"correct": 1, "incorrect": 0},
        "error_types": None,
        "type_key": "type",
        "metric": "binary",
    },
    "type_question": {
        "label_key": "type",
        "label_map": {"expression_error": 0, "lack_of_conditions": 1, "contradictions": 2, "unrealistic": 3},
        "error_types": ["expression_error", "lack_of_conditions", "contradictions", "unrealistic"],
        "metric": "multiclass",
    },
    "type_answer": {
        "label_key": "type",
        "label_map": {"logic error": 0, "computing error": 1, "expression error": 2},
        "error_types": ["logic error", "computing error", "expression error"],
        "metric": "multiclass",
    },
}


def load_and_pair(label_path, pred_path):
    with open(label_path, "r", encoding="utf-8") as f:
        labels = json.load(f)
    with open(pred_path, "r", encoding="utf-8") as f:
        preds = json.load(f)
    assert len(labels) == len(preds), f"Length mismatch: {len(labels)} vs {len(preds)}"
    return labels, preds


def analyze(task, labels, preds, difficulty_name, config):
    label_map = config["label_map"]
    error_types = config["error_types"]
    label_key = config["label_key"]

    # Group by error type
    groups = defaultdict(lambda: {"labels": [], "preds": []})

    for i in range(len(labels)):
        lbl_raw = labels[i][label_key]
        pred_raw = preds[i].get("result", "")

        if config["metric"] == "binary":
            if lbl_raw not in label_map:
                continue
            lbl = label_map[lbl_raw]
            pred = config["pred_map"].get(pred_raw, 0)
            error_type = labels[i].get("type") or lbl_raw
        else:
            if lbl_raw not in label_map:
                continue
            lbl = label_map[lbl_raw]
            if pred_raw in label_map:
                pred = label_map[pred_raw]
            else:
                pred = np.random.RandomState(42 + i).choice(list(label_map.values()))
            error_type = lbl_raw

        groups[error_type]["labels"].append(lbl)
        groups[error_type]["preds"].append(pred)
        groups["ALL"]["labels"].append(lbl)
        groups["ALL"]["preds"].append(pred)

    print(f"\n  {'Error Type':<25} {'N':>5}  {'Accuracy':>8}  {'F1':>8}")
    print(f"  {'-'*25} {'-'*5}  {'-'*8}  {'-'*8}")

    for etype in (error_types or []) + ["ALL"]:
        if etype not in groups or not groups[etype]["labels"]:
            continue
        y_true = groups[etype]["labels"]
        y_pred = groups[etype]["preds"]
        acc = accuracy_score(y_true, y_pred)
        if config["metric"] == "multiclass":
            f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        else:
            f1 = f1_score(y_true, y_pred, zero_division=0)
        n = len(y_true)
        marker = " ←" if etype == "ALL" else ""
        print(f"  {etype:<25} {n:>5}  {acc:>8.4f}  {f1:>8.4f}{marker}")


def main():
    parser = argparse.ArgumentParser(description="Error type × difficulty analysis")
    parser.add_argument("--task", required=True, choices=list(TASK_CONFIG.keys()))
    parser.add_argument("--predictions_gsm8k", required=True, help="Predictions for gsm8k (SIMPLE)")
    parser.add_argument("--predictions_math", required=True, help="Predictions for math (CHALLENGING)")
    parser.add_argument("--labels_gsm8k", default=None)
    parser.add_argument("--labels_math", default=None)
    parser.add_argument("--model_name", default="Model")
    args = parser.parse_args()

    config = TASK_CONFIG[args.task]
    task_dirs = {
        "correct_question": "check_correct_question",
        "correct_answer": "check_correct_answer",
        "type_question": "check_type_question",
        "type_answer": "check_type_answer",
    }
    td = task_dirs[args.task]

    gsm8k_labels_path = args.labels_gsm8k or f"{td}/data/gsm8k.json"
    math_labels_path = args.labels_math or f"{td}/data/math.json"

    print(f"{'='*60}")
    print(f"Error Type × Difficulty Analysis: {args.model_name}")
    print(f"Task: {args.task}")
    print(f"{'='*60}")

    labels_gsm, preds_gsm = load_and_pair(gsm8k_labels_path, args.predictions_gsm8k)
    print(f"\n── SIMPLE (GSM8K, N={len(labels_gsm)}) ──")
    analyze(args.task, labels_gsm, preds_gsm, "SIMPLE", config)

    labels_math, preds_math = load_and_pair(math_labels_path, args.predictions_math)
    print(f"\n── CHALLENGING (MATH, N={len(labels_math)}) ──")
    analyze(args.task, labels_math, preds_math, "CHALLENGING", config)

    all_labels = labels_gsm + labels_math
    all_preds = preds_gsm + preds_math
    print(f"\n── COMBINED (N={len(all_labels)}) ──")
    analyze(args.task, all_labels, all_preds, "COMBINED", config)


if __name__ == "__main__":
    main()
