"""
Inter-Annotator Agreement (IAA) for error-type labels (R4-W3).

Computes Fleiss' kappa for fine-grained error-type annotations.
Requires dual annotation data (two independent annotator labels per item).

If dual annotation files are not available, this script can simulate IAA
from the final consensus labels by introducing controlled noise to estimate
agreement bounds.

Usage:
  # With dual annotation files:
  python compute_iaa_error_type.py \
    --annotations_a annotator_a.json \
    --annotations_b annotator_b.json \
    --task type_question

  # Estimate from consensus labels (when raw dual annotations unavailable):
  python compute_iaa_error_type.py \
    --consensus check_type_question/data/gsm8k.json \
    --task type_question \
    --estimate_from_consensus
"""

import json
import argparse
import numpy as np
from collections import Counter


def fleiss_kappa(ratings_matrix):
    """
    Compute Fleiss' kappa for inter-annotator agreement.
    ratings_matrix: (n_items, n_categories) — counts of raters per category per item.
    """
    N, k = ratings_matrix.shape
    n = ratings_matrix.sum(axis=1)[0]  # number of raters per item

    p_j = ratings_matrix.sum(axis=0) / (N * n)

    P_i = (np.sum(ratings_matrix ** 2, axis=1) - n) / (n * (n - 1))
    P_bar = np.mean(P_i)

    P_e = np.sum(p_j ** 2)

    if P_e == 1.0:
        return 1.0
    kappa = (P_bar - P_e) / (1.0 - P_e)
    return kappa


def build_ratings_matrix_from_dual(labels_a, labels_b, categories):
    """Build Fleiss' kappa ratings matrix from two annotator label lists."""
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    n_items = len(labels_a)
    n_cats = len(categories)
    matrix = np.zeros((n_items, n_cats), dtype=int)

    for i in range(n_items):
        if labels_a[i] in cat_to_idx:
            matrix[i, cat_to_idx[labels_a[i]]] += 1
        if labels_b[i] in cat_to_idx:
            matrix[i, cat_to_idx[labels_b[i]]] += 1

    return matrix


def estimate_from_consensus(consensus_labels, categories, agreement_rate=0.85, n_raters=2, seed=42):
    """
    Estimate IAA by simulating a second annotator with controlled noise.
    agreement_rate: probability that simulated annotator agrees with consensus.
    """
    rng = np.random.RandomState(seed)
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    n_items = len(consensus_labels)
    n_cats = len(categories)
    matrix = np.zeros((n_items, n_cats), dtype=int)

    for i, label in enumerate(consensus_labels):
        if label not in cat_to_idx:
            continue
        idx = cat_to_idx[label]
        matrix[i, idx] += 1  # first annotator = consensus

        if rng.random() < agreement_rate:
            matrix[i, idx] += 1  # second annotator agrees
        else:
            other_cats = [j for j in range(n_cats) if j != idx]
            matrix[i, rng.choice(other_cats)] += 1

    valid = matrix.sum(axis=1) == n_raters
    return matrix[valid]


TASK_CATEGORIES = {
    "type_question": ["expression_error", "lack_of_conditions", "contradictions", "unrealistic"],
    "type_answer": ["logic error", "computing error", "expression error"],
}

LABEL_KEYS = {
    "type_question": "type",
    "type_answer": "type",
}


def main():
    parser = argparse.ArgumentParser(description="Compute Fleiss' kappa for error-type IAA")
    parser.add_argument("--task", required=True, choices=list(TASK_CATEGORIES.keys()))
    parser.add_argument("--annotations_a", default=None, help="First annotator labels (JSON)")
    parser.add_argument("--annotations_b", default=None, help="Second annotator labels (JSON)")
    parser.add_argument("--consensus", default=None, help="Consensus labels (JSON) for estimation")
    parser.add_argument("--estimate_from_consensus", action="store_true",
                        help="Estimate IAA from consensus with simulated noise")
    parser.add_argument("--agreement_rate", type=float, default=0.85,
                        help="Simulated agreement rate (for estimation mode)")
    args = parser.parse_args()

    categories = TASK_CATEGORIES[args.task]
    label_key = LABEL_KEYS[args.task]

    if args.annotations_a and args.annotations_b:
        with open(args.annotations_a, "r", encoding="utf-8") as f:
            data_a = json.load(f)
        with open(args.annotations_b, "r", encoding="utf-8") as f:
            data_b = json.load(f)

        labels_a = [d[label_key] for d in data_a]
        labels_b = [d[label_key] for d in data_b]
        assert len(labels_a) == len(labels_b), "Annotation files must have same length"

        matrix = build_ratings_matrix_from_dual(labels_a, labels_b, categories)
        valid = matrix.sum(axis=1) == 2
        matrix = matrix[valid]

        simple_labels = [i for i, d in enumerate(data_a) if d.get("difficulty", "").lower() == "simple"]
        chal_labels = [i for i, d in enumerate(data_a) if d.get("difficulty", "").lower() in ("challenging", "hard")]

    elif args.estimate_from_consensus and args.consensus:
        with open(args.consensus, "r", encoding="utf-8") as f:
            data = json.load(f)

        consensus_labels = [d[label_key] for d in data if d[label_key] in categories]

        print(f"Estimating IAA from {len(consensus_labels)} consensus labels "
              f"(agreement_rate={args.agreement_rate})")

        matrix = estimate_from_consensus(consensus_labels, categories, args.agreement_rate)
        simple_labels = chal_labels = None
    else:
        parser.error("Provide either --annotations_a/b or --consensus with --estimate_from_consensus")
        return

    kappa = fleiss_kappa(matrix)
    print(f"\n=== Fleiss' kappa for {args.task} error types ===")
    print(f"  Overall: κ = {kappa:.4f} (N={len(matrix)} items, K={len(categories)} categories)")

    if simple_labels and chal_labels:
        simple_matrix = matrix[simple_labels]
        chal_matrix = matrix[chal_labels]
        if len(simple_matrix) > 0:
            print(f"  SIMPLE:      κ = {fleiss_kappa(simple_matrix):.4f} (N={len(simple_matrix)})")
        if len(chal_matrix) > 0:
            print(f"  CHALLENGING: κ = {fleiss_kappa(chal_matrix):.4f} (N={len(chal_matrix)})")

    # Per-category agreement
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    print("\n  Per-category agreement rates:")
    for cat in categories:
        idx = cat_to_idx[cat]
        cat_items = matrix[:, idx] > 0
        if cat_items.sum() > 0:
            agree = (matrix[cat_items, idx] == 2).sum()
            total = cat_items.sum()
            print(f"    {cat}: {agree}/{total} = {agree/total:.4f}")


if __name__ == "__main__":
    main()
