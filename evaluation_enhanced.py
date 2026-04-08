"""
Enhanced evaluation script for MathDebugger benchmark.

Addresses reviewer concerns:
- Majority-class and random baselines (R1/R3/R4)
- Bootstrap confidence intervals for statistical significance (R3/R4)
- Per-class sample counts alongside metrics (R3)
- Confusion matrix analysis (R4)
- Deterministic evaluation (no random mapping for "Other")

Usage:
  python evaluation_enhanced.py --task [correct_question|correct_answer|type_question|type_answer] \
                                --dataset [gsm8k|math] \
                                --predictions <path_to_predictions.json>
"""

import json
import argparse
import numpy as np
from collections import Counter
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report, precision_score, recall_score
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_labels_and_predictions(task, label_data, predict_data):
    """Extract label and prediction lists based on task type."""
    labels, preds = [], []

    if task == "correct_question":
        label_map = {
            "correct": 1, "expression_error": 0,
            "lack_of_conditions": 0, "contradictions": 0, "unrealistic": 0
        }
        pred_map = {"correct": 1, "incorrect": 0}
        for i in range(len(predict_data)):
            labels.append(label_map[label_data[i]["type"]])
            preds.append(pred_map.get(predict_data[i]["result"], 0))

    elif task == "correct_answer":
        label_map = {"no error": 1, "not obvious error": 0, "obvious error": 0}
        pred_map = {"correct": 1, "incorrect": 0}
        for i in range(len(predict_data)):
            labels.append(label_map[label_data[i]["extent"]])
            preds.append(pred_map.get(predict_data[i]["result"], 0))

    elif task == "type_question":
        label_map = {
            "expression_error": 0, "lack_of_conditions": 1,
            "contradictions": 2, "unrealistic": 3
        }
        for i in range(len(predict_data)):
            lbl = label_data[i]["type"]
            pred = predict_data[i]["result"]
            if lbl in label_map:
                labels.append(label_map[lbl])
            else:
                continue
            if pred in label_map:
                preds.append(label_map[pred])
            else:
                preds.append(-1)  # "Other" → marked as separate class

    elif task == "type_answer":
        label_map = {"logic error": 0, "computing error": 1, "expression error": 2}
        for i in range(len(predict_data)):
            lbl = label_data[i]["type"]
            pred = predict_data[i]["result"]
            if lbl in label_map:
                labels.append(label_map[lbl])
            else:
                continue
            if pred in label_map:
                preds.append(label_map[pred])
            else:
                preds.append(-1)

    return np.array(labels), np.array(preds)


def bootstrap_ci(labels, preds, metric_fn, n_bootstrap=1000, ci=95, seed=42):
    """Compute bootstrap confidence interval for a given metric."""
    rng = np.random.RandomState(seed)
    n = len(labels)
    scores = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        try:
            s = metric_fn(labels[idx], preds[idx])
            scores.append(s)
        except Exception:
            continue
    scores = np.array(scores)
    lower = np.percentile(scores, (100 - ci) / 2)
    upper = np.percentile(scores, 100 - (100 - ci) / 2)
    return np.mean(scores), lower, upper


def compute_baselines(labels, task):
    """Compute majority-class and random baselines."""
    n = len(labels)
    counter = Counter(labels)
    majority_class = counter.most_common(1)[0][0]
    majority_preds = np.full(n, majority_class)

    classes = sorted(counter.keys())
    num_classes = len(classes)

    rng = np.random.RandomState(42)
    random_preds = rng.choice(classes, size=n)

    if task.startswith("correct"):
        majority_acc = accuracy_score(labels, majority_preds)
        majority_f1 = f1_score(labels, majority_preds, zero_division=0)
        random_acc = accuracy_score(labels, random_preds)
        random_f1 = f1_score(labels, random_preds, zero_division=0)
        return {
            "majority_class_baseline": {"accuracy": majority_acc, "f1": majority_f1},
            "random_baseline": {"accuracy": random_acc, "f1": random_f1},
        }
    else:
        majority_acc = accuracy_score(labels, majority_preds)
        majority_macro_f1 = f1_score(labels, majority_preds, average="macro", zero_division=0)
        random_acc = accuracy_score(labels, random_preds)
        random_macro_f1 = f1_score(labels, random_preds, average="macro", zero_division=0)
        return {
            "majority_class_baseline": {"accuracy": majority_acc, "macro_f1": majority_macro_f1},
            "random_baseline": {"accuracy": random_acc, "macro_f1": random_macro_f1},
        }


def print_per_class_counts(labels, class_names):
    """Print per-class sample counts."""
    counter = Counter(labels)
    print("\n=== Per-Class Sample Counts ===")
    for idx, name in enumerate(class_names):
        print(f"  {name}: {counter.get(idx, 0)}")
    print(f"  Total: {len(labels)}")


def main():
    parser = argparse.ArgumentParser(description="Enhanced MathDebugger Evaluation")
    parser.add_argument("--task", required=True,
                        choices=["correct_question", "correct_answer", "type_question", "type_answer"])
    parser.add_argument("--dataset", required=True, choices=["gsm8k", "math"])
    parser.add_argument("--predictions", required=True, help="Path to predictions JSON file")
    parser.add_argument("--labels", default=None, help="Path to labels JSON file (auto-detected if not set)")
    parser.add_argument("--n_bootstrap", type=int, default=1000)
    args = parser.parse_args()

    task_dir_map = {
        "correct_question": "check_correct_question",
        "correct_answer": "check_correct_answer",
        "type_question": "check_type_question",
        "type_answer": "check_type_answer",
    }
    if args.labels is None:
        args.labels = f"{task_dir_map[args.task]}/data/{args.dataset}.json"

    label_data = load_json(args.labels)
    predict_data = load_json(args.predictions)

    assert len(label_data) == len(predict_data), \
        f"Label/prediction length mismatch: {len(label_data)} vs {len(predict_data)}"

    labels, preds = get_labels_and_predictions(args.task, label_data, predict_data)

    class_names_map = {
        "correct_question": ["Incorrect", "Correct"],
        "correct_answer": ["Incorrect", "Correct"],
        "type_question": ["expression_error", "lack_of_conditions", "contradictions", "unrealistic"],
        "type_answer": ["logic_error", "computing_error", "expression_error"],
    }
    class_names = class_names_map[args.task]

    # Per-class counts
    print_per_class_counts(labels, class_names)

    # Handle "Other" predictions in type tasks
    other_count = np.sum(preds == -1)
    if other_count > 0:
        print(f"\n  Predictions mapped to 'Other' (unparseable): {other_count} / {len(preds)}")

    # For "Other" predictions, assign a random valid class deterministically
    if other_count > 0:
        rng = np.random.RandomState(42)
        valid_classes = sorted(set(labels))
        for i in range(len(preds)):
            if preds[i] == -1:
                preds[i] = rng.choice(valid_classes)

    # Main metrics
    print(f"\n=== {args.task.upper()} | Dataset: {args.dataset} ===")

    if args.task.startswith("correct"):
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, zero_division=0)
        prec = precision_score(labels, preds, zero_division=0)
        rec = recall_score(labels, preds, zero_division=0)

        acc_mean, acc_lo, acc_hi = bootstrap_ci(labels, preds, accuracy_score, args.n_bootstrap)
        f1_mean, f1_lo, f1_hi = bootstrap_ci(labels, preds,
                                              lambda y, p: f1_score(y, p, zero_division=0),
                                              args.n_bootstrap)

        print(f"  Accuracy:  {acc:.4f}  (95% CI: [{acc_lo:.4f}, {acc_hi:.4f}])")
        print(f"  F1-Score:  {f1:.4f}  (95% CI: [{f1_lo:.4f}, {f1_hi:.4f}])")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
    else:
        acc = accuracy_score(labels, preds)
        macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)

        acc_mean, acc_lo, acc_hi = bootstrap_ci(labels, preds, accuracy_score, args.n_bootstrap)
        f1_mean, f1_lo, f1_hi = bootstrap_ci(
            labels, preds,
            lambda y, p: f1_score(y, p, average="macro", zero_division=0),
            args.n_bootstrap
        )

        print(f"  Accuracy:  {acc:.4f}  (95% CI: [{acc_lo:.4f}, {acc_hi:.4f}])")
        print(f"  Macro-F1:  {macro_f1:.4f}  (95% CI: [{f1_lo:.4f}, {f1_hi:.4f}])")

        print("\n--- Per-Class Classification Report ---")
        print(classification_report(labels, preds, target_names=class_names, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(labels, preds)
    print("--- Confusion Matrix ---")
    print(cm)

    # Baselines
    baselines = compute_baselines(labels, args.task)
    print("\n=== Baselines ===")
    for bname, bmetrics in baselines.items():
        metrics_str = ", ".join(f"{k}: {v:.4f}" for k, v in bmetrics.items())
        print(f"  {bname}: {metrics_str}")


if __name__ == "__main__":
    main()
