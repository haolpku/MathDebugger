"""Shared, dependency-free evaluation logic for all MathDebugger tasks."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple, Union


OTHER = -1

TASK_CONFIGS = {
    "correct_question": {
        "gold_field": "type",
        "gold_map": {
            "correct": 1,
            "expression_error": 0,
            "lack_of_conditions": 0,
            "contradictions": 0,
            "unrealistic": 0,
        },
        "pred_map": {"correct": 1, "incorrect": 0},
        "class_names": ["incorrect", "correct"],
        "binary": True,
    },
    "correct_answer": {
        "gold_field": "extent",
        "gold_map": {"no error": 1, "not obvious error": 0, "obvious error": 0},
        "pred_map": {"correct": 1, "incorrect": 0},
        "class_names": ["incorrect", "correct"],
        "binary": True,
    },
    "type_question": {
        "gold_field": "type",
        "gold_map": {
            "expression_error": 0,
            "lack_of_conditions": 1,
            "contradictions": 2,
            "unrealistic": 3,
        },
        "pred_map": {
            "expression_error": 0,
            "lack_of_conditions": 1,
            "contradictions": 2,
            "unrealistic": 3,
        },
        "class_names": [
            "expression_error",
            "lack_of_conditions",
            "contradictions",
            "unrealistic",
        ],
        "binary": False,
    },
    "type_answer": {
        "gold_field": "type",
        "gold_map": {"logic error": 0, "computing error": 1, "expression error": 2},
        "pred_map": {"logic error": 0, "computing error": 1, "expression error": 2},
        "class_names": ["logic error", "computing error", "expression error"],
        "binary": False,
    },
}


def load_records(path: Union[str, Path]) -> List[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ValueError("Expected a JSON list of objects: {}".format(path))
    return records


def order_predictions(predictions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Validate and order predictions by their optional 0- or 1-based IDs."""
    has_id = ["id" in item for item in predictions]
    if not any(has_id):
        return predictions
    if not all(has_id):
        raise ValueError("Prediction IDs must be present on every record or on none of them.")

    ids = [item["id"] for item in predictions]
    if not all(isinstance(item_id, int) and not isinstance(item_id, bool) for item_id in ids):
        raise ValueError("Prediction IDs must be integers.")
    if len(set(ids)) != len(ids):
        raise ValueError("Prediction IDs must be unique.")

    n = len(predictions)
    valid_zero_based = set(range(n))
    valid_one_based = set(range(1, n + 1))
    if set(ids) != valid_zero_based and set(ids) != valid_one_based:
        raise ValueError(
            "Prediction IDs must form a contiguous 0-based or 1-based sequence; "
            "got {}...".format(sorted(ids)[:5])
        )
    return sorted(predictions, key=lambda item: item["id"])


def _normalize(value: Any) -> str:
    return str(value).strip().lower() if value is not None else ""


def extract_labels_and_predictions(
    task: str,
    labels: List[Dict[str, Any]],
    predictions: List[Dict[str, Any]],
) -> Tuple[List[int], List[int]]:
    if task not in TASK_CONFIGS:
        raise ValueError("Unknown task: {}".format(task))
    if not labels:
        raise ValueError("Label data must not be empty.")
    if len(labels) != len(predictions):
        raise ValueError(
            "Label/prediction length mismatch: {} labels vs {} predictions".format(
                len(labels), len(predictions)
            )
        )

    predictions = order_predictions(predictions)
    config = TASK_CONFIGS[task]
    y_true = []
    y_pred = []
    for index, (gold, prediction) in enumerate(zip(labels, predictions)):
        gold_value = _normalize(gold.get(config["gold_field"]))
        if gold_value not in config["gold_map"]:
            raise ValueError(
                "Unsupported gold label at index {}: {!r}".format(
                    index, gold.get(config["gold_field"])
                )
            )
        y_true.append(config["gold_map"][gold_value])
        y_pred.append(config["pred_map"].get(_normalize(prediction.get("result")), OTHER))
    return y_true, y_pred


def _accuracy(y_true: List[int], y_pred: List[int]) -> float:
    return sum(gold == pred for gold, pred in zip(y_true, y_pred)) / len(y_true)


def _binary_f1(y_true: List[int], y_pred: List[int], positive: int) -> float:
    true_positive = sum(gold == positive and pred == positive for gold, pred in zip(y_true, y_pred))
    false_positive = sum(gold != positive and pred == positive for gold, pred in zip(y_true, y_pred))
    false_negative = sum(gold == positive and pred != positive for gold, pred in zip(y_true, y_pred))
    denominator = 2 * true_positive + false_positive + false_negative
    return 0.0 if denominator == 0 else (2 * true_positive) / denominator


def _macro_f1(y_true: List[int], y_pred: List[int], labels: List[int]) -> float:
    return sum(_binary_f1(y_true, y_pred, label) for label in labels) / len(labels)


def _percentile(values: List[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def bootstrap_interval(
    y_true: List[int],
    y_pred: List[int],
    metric: Callable[[List[int], List[int]], float],
    n_bootstrap: int,
    seed: int,
) -> Union[List[float], None]:
    if n_bootstrap <= 0:
        return None
    rng = random.Random(seed)
    scores = []
    for _ in range(n_bootstrap):
        indices = [rng.randrange(len(y_true)) for _ in y_true]
        sampled_true = [y_true[index] for index in indices]
        sampled_pred = [y_pred[index] for index in indices]
        scores.append(metric(sampled_true, sampled_pred))
    return [float(_percentile(scores, 0.025)), float(_percentile(scores, 0.975))]


def _confusion_with_other(
    y_true: List[int], y_pred: List[int], n_classes: int
) -> List[List[int]]:
    matrix = [[0 for _ in range(n_classes + 1)] for _ in range(n_classes)]
    for gold, prediction in zip(y_true, y_pred):
        column = prediction if 0 <= prediction < n_classes else n_classes
        matrix[gold][column] += 1
    return matrix


def _baselines(
    y_true: List[int], binary: bool, real_labels: List[int], seed: int
) -> Dict[str, Any]:
    majority = Counter(y_true).most_common(1)[0][0]
    majority_predictions = [majority] * len(y_true)
    rng = random.Random(seed)
    random_predictions = [rng.choice(real_labels) for _ in y_true]

    if binary:
        metric = lambda gold, pred: _binary_f1(gold, pred, 1)
        metric_name = "f1_no_error"
    else:
        metric = lambda gold, pred: _macro_f1(gold, pred, real_labels)
        metric_name = "macro_f1"
    return {
        "majority": {
            "accuracy": _accuracy(y_true, majority_predictions),
            metric_name: metric(y_true, majority_predictions),
        },
        "random": {
            "accuracy": _accuracy(y_true, random_predictions),
            metric_name: metric(y_true, random_predictions),
        },
    }


def evaluate_records(
    task: str,
    labels: List[Dict[str, Any]],
    predictions: List[Dict[str, Any]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate predictions using the protocol reported in the paper.

    Unparseable predictions are assigned to ``Other`` (encoded as -1), never
    mapped to a benchmark class, and therefore always count as incorrect.
    """
    y_true, y_pred = extract_labels_and_predictions(task, labels, predictions)
    config = TASK_CONFIGS[task]
    real_labels = list(range(len(config["class_names"])))
    binary = config["binary"]
    unparseable = sum(prediction == OTHER for prediction in y_pred)

    results = {
        "task": task,
        "n_examples": len(y_true),
        "unparseable": unparseable,
        "unparseable_rate": unparseable / len(y_true),
        "class_counts": {
            name: sum(gold == index for gold in y_true)
            for index, name in enumerate(config["class_names"])
        },
        "accuracy": _accuracy(y_true, y_pred),
        "accuracy_ci_95": bootstrap_interval(
            y_true, y_pred, _accuracy, n_bootstrap, seed
        ),
        "confusion_matrix": _confusion_with_other(y_true, y_pred, len(real_labels)),
        "confusion_columns": list(config["class_names"]) + ["Other"],
        "baselines": _baselines(y_true, binary, real_labels, seed),
    }

    if binary:
        no_error_metric = lambda gold, pred: _binary_f1(gold, pred, 1)
        error_metric = lambda gold, pred: _binary_f1(gold, pred, 0)
        macro_metric = lambda gold, pred: _macro_f1(gold, pred, real_labels)
        results.update({
            "f1_no_error": no_error_metric(y_true, y_pred),
            "f1_error": error_metric(y_true, y_pred),
            "macro_f1": macro_metric(y_true, y_pred),
            "f1_no_error_ci_95": bootstrap_interval(
                y_true, y_pred, no_error_metric, n_bootstrap, seed
            ),
        })
    else:
        macro_metric = lambda gold, pred: _macro_f1(gold, pred, real_labels)
        results.update({
            "macro_f1": macro_metric(y_true, y_pred),
            "macro_f1_ci_95": bootstrap_interval(
                y_true, y_pred, macro_metric, n_bootstrap, seed
            ),
        })
    return results
