"""Command-line interface for the official MathDebugger evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from .core import TASK_CONFIGS, evaluate_records, load_records


REPO_ROOT = Path(__file__).resolve().parents[1]
TASK_DIRECTORIES = {
    "correct_question": "check_correct_question",
    "correct_answer": "check_correct_answer",
    "type_question": "check_type_question",
    "type_answer": "check_type_answer",
}


def _default_labels(task: str, dataset: str) -> Path:
    return REPO_ROOT / TASK_DIRECTORIES[task] / "data" / f"{dataset}.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate MathDebugger predictions")
    parser.add_argument("--task", required=True, choices=sorted(TASK_CONFIGS))
    parser.add_argument("--dataset", choices=["gsm8k", "math"])
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--n-bootstrap", "--n_bootstrap", dest="n_bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path)
    return parser


def _print_results(results: dict) -> None:
    def metric_line(label: str, value: float, interval) -> None:
        suffix = ""
        if interval is not None:
            suffix = "  (95% CI: [{:.4f}, {:.4f}])".format(*interval)
        print("{:<18}{:.4f}{}".format(label + ":", value, suffix))

    print(f"\n=== {results['task'].upper()} ===")
    print(f"Examples:         {results['n_examples']}")
    print(f"Unparseable:      {results['unparseable']} ({results['unparseable_rate']:.2%})")
    print("Class counts:     " + ", ".join(
        "{}={}".format(name, count) for name, count in results["class_counts"].items()
    ))
    metric_line("Accuracy", results["accuracy"], results["accuracy_ci_95"])
    if "f1_no_error" in results:
        metric_line("F1 (no-error)", results["f1_no_error"], results["f1_no_error_ci_95"])
        metric_line("F1 (error)", results["f1_error"], None)
    metric_line("Macro-F1", results["macro_f1"], results.get("macro_f1_ci_95"))
    print("\nConfusion matrix (columns: " + ", ".join(results["confusion_columns"]) + ")")
    for row in results["confusion_matrix"]:
        print("  " + " ".join(f"{value:6d}" for value in row))
    print("\nBaselines")
    for name, metrics in results["baselines"].items():
        print("  {}: {}".format(
            name,
            ", ".join("{}={:.4f}".format(metric, value) for metric, value in metrics.items()),
        ))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.labels is None:
        if args.dataset is None:
            raise SystemExit("Provide --dataset when --labels is not specified.")
        args.labels = _default_labels(args.task, args.dataset)

    results = evaluate_records(
        args.task,
        load_records(args.labels),
        load_records(args.predictions),
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    _print_results(results)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(f"\nSaved metrics to {args.output_json}")
    return 0


def legacy_main(
    task: str,
    default_labels: str,
    default_predictions: str,
    argv: Optional[Sequence[str]] = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Compatibility wrapper; prefer `python evaluate.py`."
    )
    parser.add_argument("--labels", default=default_labels)
    parser.add_argument("--predictions", default=default_predictions)
    parser.add_argument("--n-bootstrap", type=int, default=0)
    args = parser.parse_args(argv)
    return main([
        "--task", task,
        "--labels", args.labels,
        "--predictions", args.predictions,
        "--n-bootstrap", str(args.n_bootstrap),
    ])
