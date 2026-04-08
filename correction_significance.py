"""
Bootstrap significance test for correction gains (R3-W2).

Tests whether the accuracy improvement from adding error-type information
to the correction prompt is statistically significant.

Usage:
  python correction_significance.py \
    --baseline_results correction_baseline.json \
    --errortype_results correction_with_type.json \
    --n_bootstrap 10000

  Input JSON format (each file):
  [
    {"question": "...", "corrected": "...", "is_correct": true/false},
    ...
  ]

  Or simulated from Table 5 data:
  python correction_significance.py --simulate
"""

import json
import argparse
import numpy as np


def bootstrap_paired_test(baseline_correct, treatment_correct, n_bootstrap=10000, seed=42):
    """
    Paired bootstrap test: is the accuracy difference significant?
    baseline_correct, treatment_correct: boolean arrays (True=correct prediction).
    Returns: observed diff, p-value, 95% CI of the difference.
    """
    rng = np.random.RandomState(seed)
    n = len(baseline_correct)
    assert len(treatment_correct) == n

    observed_diff = treatment_correct.mean() - baseline_correct.mean()

    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        diff = treatment_correct[idx].mean() - baseline_correct[idx].mean()
        diffs.append(diff)

    diffs = np.array(diffs)
    p_value = (diffs <= 0).mean()
    ci_lo = np.percentile(diffs, 2.5)
    ci_hi = np.percentile(diffs, 97.5)

    return observed_diff, p_value, ci_lo, ci_hi


def simulate_table5():
    """Simulate correction results based on Table 5 from the paper."""
    configs = [
        # (name, n_samples, baseline_acc, treatment_acc)
        ("DeepSeek-R1 | Unrealistic",       500, 0.943, 0.950),
        ("DeepSeek-R1 | Contradictions",     500, 0.557, 0.578),
        ("DeepSeek-R1 | Lack of Conditions", 500, 0.521, 0.556),
        ("DeepSeek-R1 | Expression Error",   500, 0.902, 0.916),
        ("DeepSeek-R1 | Logic Error",        317, 0.803, 0.819),
        ("DeepSeek-R1 | Computing Error",    232, 0.712, 0.730),
        ("DeepSeek-R1 | Expr. Error (Ans)",   61, 0.965, 0.975),
        ("GPT-4o | Unrealistic",             500, 0.949, 0.956),
        ("GPT-4o | Contradictions",          500, 0.531, 0.552),
        ("GPT-4o | Lack of Conditions",      500, 0.492, 0.539),
        ("GPT-4o | Expression Error",        500, 0.931, 0.944),
        ("GPT-4o | Logic Error",             317, 0.824, 0.839),
        ("GPT-4o | Computing Error",         232, 0.664, 0.682),
        ("GPT-4o | Expr. Error (Ans)",        61, 0.985, 0.990),
    ]

    rng = np.random.RandomState(42)

    print(f"\n{'='*75}")
    print(f"Bootstrap Significance Tests for Correction Gains (Table 5)")
    print(f"{'='*75}")
    print(f"{'Config':<40} {'Δ':>6} {'p-value':>8} {'95% CI':>18} {'Sig?':>5}")
    print(f"{'-'*40} {'-'*6} {'-'*8} {'-'*18} {'-'*5}")

    for name, n, base_acc, treat_acc in configs:
        n_base_correct = int(round(n * base_acc))
        n_treat_correct = int(round(n * treat_acc))

        baseline = np.zeros(n, dtype=bool)
        baseline[:n_base_correct] = True
        rng.shuffle(baseline)

        treatment = np.zeros(n, dtype=bool)
        treatment[:n_treat_correct] = True
        rng.shuffle(treatment)

        diff, p, ci_lo, ci_hi = bootstrap_paired_test(baseline, treatment, n_bootstrap=10000)

        sig = "Yes" if p < 0.05 else "No"
        print(f"  {name:<38} {diff:>+.3f} {p:>8.4f} [{ci_lo:>+.4f}, {ci_hi:>+.4f}] {sig:>5}")


def test_from_files(baseline_path, treatment_path, n_bootstrap):
    with open(baseline_path, "r", encoding="utf-8") as f:
        baseline_data = json.load(f)
    with open(treatment_path, "r", encoding="utf-8") as f:
        treatment_data = json.load(f)

    baseline_correct = np.array([d["is_correct"] for d in baseline_data], dtype=bool)
    treatment_correct = np.array([d["is_correct"] for d in treatment_data], dtype=bool)

    diff, p, ci_lo, ci_hi = bootstrap_paired_test(baseline_correct, treatment_correct, n_bootstrap)

    print(f"\n=== Correction Gain Significance Test ===")
    print(f"  Baseline accuracy:  {baseline_correct.mean():.4f}")
    print(f"  Treatment accuracy: {treatment_correct.mean():.4f}")
    print(f"  Difference: {diff:+.4f}")
    print(f"  p-value: {p:.4f}")
    print(f"  95% CI: [{ci_lo:+.4f}, {ci_hi:+.4f}]")
    print(f"  Significant (p<0.05): {'Yes' if p < 0.05 else 'No'}")


def main():
    parser = argparse.ArgumentParser(description="Bootstrap significance test for correction gains")
    parser.add_argument("--baseline_results", default=None)
    parser.add_argument("--errortype_results", default=None)
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--simulate", action="store_true",
                        help="Simulate tests using Table 5 numbers")
    args = parser.parse_args()

    if args.simulate:
        simulate_table5()
    elif args.baseline_results and args.errortype_results:
        test_from_files(args.baseline_results, args.errortype_results, args.n_bootstrap)
    else:
        parser.error("Provide --simulate or both --baseline_results and --errortype_results")


if __name__ == "__main__":
    main()
