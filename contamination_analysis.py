"""
Contamination analysis for MathDebugger benchmark.

Measures n-gram overlap between MathDebugger items and original seed datasets
(GSM8K / MATH) to verify that rewritten questions are sufficiently different
from original seed problems.

Usage:
  python contamination_analysis.py \
    --benchmark_dir check_correct_question/data \
    --seed_gsm8k <path_to_original_gsm8k.jsonl> \
    --seed_math <path_to_original_math.jsonl> \
    --ngram_sizes 5 8 13
"""

import json
import argparse
import re
from collections import Counter
from pathlib import Path


def normalize(text):
    """Lowercase, remove extra whitespace and punctuation for n-gram comparison."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_ngrams(text, n):
    tokens = normalize(text).split()
    if len(tokens) < n:
        return set()
    return set(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def ngram_overlap(text_a, text_b, n):
    """Jaccard similarity of n-gram sets between two texts."""
    ngrams_a = get_ngrams(text_a, n)
    ngrams_b = get_ngrams(text_b, n)
    if not ngrams_a or not ngrams_b:
        return 0.0
    intersection = ngrams_a & ngrams_b
    union = ngrams_a | ngrams_b
    return len(intersection) / len(union)


def containment(text_a, text_b, n):
    """Fraction of n-grams in text_a that also appear in text_b."""
    ngrams_a = get_ngrams(text_a, n)
    ngrams_b = get_ngrams(text_b, n)
    if not ngrams_a:
        return 0.0
    return len(ngrams_a & ngrams_b) / len(ngrams_a)


def load_benchmark_questions(data_dir):
    """Load all benchmark questions from gsm8k.json and math.json."""
    questions = []
    for fname in ["gsm8k.json", "math.json"]:
        fpath = Path(data_dir) / fname
        if fpath.exists():
            data = json.load(open(fpath, "r", encoding="utf-8"))
            for item in data:
                q = item.get("output") or item.get("question") or ""
                if q:
                    questions.append({"text": q, "source": fname})
    return questions


def load_seed_data(path, key="question"):
    """Load seed dataset (GSM8K or MATH) in JSONL or JSON format."""
    texts = []
    p = Path(path)
    if not p.exists():
        return texts

    if p.suffix == ".jsonl":
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    t = item.get(key) or item.get("problem") or item.get("question") or ""
                    if t:
                        texts.append(t)
    else:
        data = json.load(open(p, "r", encoding="utf-8"))
        if isinstance(data, list):
            for item in data:
                t = item.get(key) or item.get("problem") or item.get("question") or ""
                if t:
                    texts.append(t)
    return texts


def analyze_contamination(benchmark_qs, seed_texts, ngram_sizes):
    """Compute max n-gram overlap between each benchmark question and seed corpus."""
    results = {n: [] for n in ngram_sizes}

    for bq in benchmark_qs:
        for n in ngram_sizes:
            max_overlap = 0.0
            max_contain = 0.0
            for st in seed_texts:
                ov = ngram_overlap(bq["text"], st, n)
                ct = containment(bq["text"], st, n)
                max_overlap = max(max_overlap, ov)
                max_contain = max(max_contain, ct)
            results[n].append({
                "max_jaccard": max_overlap,
                "max_containment": max_contain,
            })

    return results


def print_summary(results, ngram_sizes, n_total):
    print(f"\n{'='*60}")
    print(f"Contamination Analysis Summary (N={n_total} benchmark questions)")
    print(f"{'='*60}")

    for n in ngram_sizes:
        jaccards = [r["max_jaccard"] for r in results[n]]
        contains = [r["max_containment"] for r in results[n]]

        print(f"\n--- {n}-gram ---")
        print(f"  Max Jaccard:      mean={sum(jaccards)/len(jaccards):.4f}, "
              f"max={max(jaccards):.4f}, "
              f"median={sorted(jaccards)[len(jaccards)//2]:.4f}")
        print(f"  Max Containment:  mean={sum(contains)/len(contains):.4f}, "
              f"max={max(contains):.4f}, "
              f"median={sorted(contains)[len(contains)//2]:.4f}")

        thresholds = [0.3, 0.5, 0.7]
        for t in thresholds:
            cnt = sum(1 for c in contains if c >= t)
            print(f"  Containment >= {t}: {cnt}/{len(contains)} ({100*cnt/len(contains):.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="MathDebugger Contamination Analysis")
    parser.add_argument("--benchmark_dir", required=True,
                        help="Directory containing benchmark gsm8k.json and math.json")
    parser.add_argument("--seed_gsm8k", default=None,
                        help="Path to original GSM8K dataset (jsonl or json)")
    parser.add_argument("--seed_math", default=None,
                        help="Path to original MATH dataset (jsonl or json)")
    parser.add_argument("--ngram_sizes", nargs="+", type=int, default=[5, 8, 13])
    args = parser.parse_args()

    benchmark_qs = load_benchmark_questions(args.benchmark_dir)
    print(f"Loaded {len(benchmark_qs)} benchmark questions")

    seed_texts = []
    if args.seed_gsm8k:
        gsm = load_seed_data(args.seed_gsm8k)
        print(f"Loaded {len(gsm)} GSM8K seed questions")
        seed_texts.extend(gsm)
    if args.seed_math:
        math_qs = load_seed_data(args.seed_math)
        print(f"Loaded {len(math_qs)} MATH seed questions")
        seed_texts.extend(math_qs)

    if not seed_texts:
        print("No seed data provided. Performing self-overlap analysis within benchmark...")
        seed_texts = [q["text"] for q in benchmark_qs]

    print(f"\nRunning contamination analysis with n-gram sizes: {args.ngram_sizes}")
    print("This may take a few minutes for large datasets...")

    results = analyze_contamination(benchmark_qs, seed_texts, args.ngram_sizes)
    print_summary(results, args.ngram_sizes, len(benchmark_qs))


if __name__ == "__main__":
    main()
