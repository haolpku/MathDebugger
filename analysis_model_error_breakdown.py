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

import argparse
from collections import Counter
from pathlib import Path

from evaluation.core import TASK_CONFIGS, evaluate_records, load_records


def analyze_single_model(model_name, label_data, pred_data, task):
    # Use the same validated records and metric definitions as evaluate.py.
    results = evaluate_records(task, label_data, pred_data, n_bootstrap=0)
    config = TASK_CONFIGS[task]
    categories = config["class_names"]
    columns = results["confusion_columns"]
    acc = results["accuracy"]
    f1 = results["f1_no_error" if config["binary"] else "macro_f1"]
    cm = results["confusion_matrix"]

    print(f"\n{'─'*50}")
    print(f"Model: {model_name}")
    print(f"  Accuracy: {acc:.4f}, {'' if config['binary'] else 'Macro-'}F1: {f1:.4f}")
    print(f"  N = {results['n_examples']}, Other/unparsed: {results['unparseable']} (always incorrect)")

    print(f"\n  Confusion Matrix:")
    header = "  " + f"{'Pred→':<15}" + "".join(f"{c[:12]:<14}" for c in columns)
    print(header)
    for i, row_name in enumerate(categories):
        row_str = "".join(f"{count:<14}" for count in cm[i])
        print(f"  {row_name:<15}{row_str}")

    # Include Other in the error patterns without inventing a class prediction.
    errors = Counter({
        (true_cat, pred_cat): cm[i][j]
        for i, true_cat in enumerate(categories)
        for j, pred_cat in enumerate(columns)
        if i != j and cm[i][j]
    })
    if errors:
        print(f"\n  Top misclassification patterns:")
        for (true_c, pred_c), cnt in errors.most_common(5):
            print(f"    {true_c} → {pred_c}: {cnt} ({100*cnt/results['n_examples']:.1f}%)")

    return {"model": model_name, "accuracy": acc, "f1": f1}


def main():
    parser = argparse.ArgumentParser(description="Systematic error-type breakdown by model")
    parser.add_argument("--task", required=True, choices=list(TASK_CONFIGS.keys()))
    parser.add_argument("--dataset", required=True, choices=["gsm8k", "math"])
    parser.add_argument("--predictions_dir", required=True, help="Directory containing prediction JSONs")
    parser.add_argument("--labels", required=True, help="Path to labels JSON")
    args = parser.parse_args()

    label_data = load_records(args.labels)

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
            pred_data = load_records(pf)
            result = analyze_single_model(model_name, label_data, pred_data, args.task)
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
