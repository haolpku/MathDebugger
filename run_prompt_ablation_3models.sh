#!/usr/bin/env bash
#
# Plan-B experiment: prompt-format ablation on 3 representative models.
# Runs GPT-4o (closed), Claude-3.5-Sonnet (closed), Qwen2.5-72B-Instruct (open)
# × {zero_shot, few_shot, rephrased} × challenging question detection.
#
# Cost estimate (May 2026 prices):
#   GPT-4o        : ~1200 calls  × avg $0.002  ≈ $2.5
#   Claude-3.5    : ~1200 calls  × avg $0.003  ≈ $3.5
#   Qwen2.5-72B   : local or hosted via vLLM (negligible)
# Total ≈ $6-$10.
#
# REQUIRES: environment variables
#   OPENAI_API_KEY         (for gpt-4o, direct API)
#   ANTHROPIC_API_KEY      (if using Anthropic directly) OR
#   <router-base-url>      (if you route all three through one OpenAI-compatible endpoint)
#
# Usage:
#   export OPENAI_API_KEY=sk-...
#   export OPENAI_BASE_URL=https://api.openai.com/v1   # or your router
#   bash run_prompt_ablation_3models.sh

set -euo pipefail

cd "$(dirname "$0")"

# ── Configure the 3 models and the evaluation slice ─────────────────────
# If you route everything through one OpenAI-compatible router (e.g. litellm,
# openrouter, or an internal proxy), just change MODELS below and keep one
# OPENAI_BASE_URL. Otherwise the script will reuse the router for all three.
MODELS=(
  "gpt-4o-2024-11-20"
  "claude-3-5-sonnet-20241022"
  "Qwen/Qwen2.5-72B-Instruct"
)

TASK="correct_question"       # focus on what the paper reports
DATASET="math"                # CHALLENGING subset (matches rebuttal numbers)
OUT_DIR="results/prompt_ablation_3models"
mkdir -p "$OUT_DIR"

# ── Run each (model, variant) combination ───────────────────────────────
for model in "${MODELS[@]}"; do
  model_tag=$(echo "$model" | tr '/' '_')
  log="$OUT_DIR/${model_tag}.log"
  echo "=============================================================="
  echo "Model: $model"
  echo "Task:  $TASK  ($DATASET)"
  echo "Log:   $log"
  echo "=============================================================="

  python prompt_ablation.py \
    --task "$TASK" \
    --model "$model" \
    --dataset "$DATASET" \
    2>&1 | tee "$log"
done

# ── Aggregate results into a single CSV for the paper table ──────────
python - <<'PY'
import re, glob, csv, os
out_dir = "results/prompt_ablation_3models"
rows = []
for log in sorted(glob.glob(f"{out_dir}/*.log")):
    model = os.path.basename(log).replace(".log", "").replace("_", "/")
    variant = None
    for line in open(log):
        m = re.match(r"--- Variant: (\S+) ---", line)
        if m:
            variant = m.group(1); continue
        a = re.search(r"Accuracy: ([0-9.]+), F1: ([0-9.]+)", line)
        if a and variant:
            rows.append({"model": model, "variant": variant,
                         "accuracy": float(a.group(1)),
                         "f1": float(a.group(2))})
            variant = None
with open(f"{out_dir}/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["model", "variant", "accuracy", "f1"])
    w.writeheader(); w.writerows(rows)

# Print pretty table
print("\n== FINAL SUMMARY ==")
print(f"{'model':<36} {'variant':<12} {'Acc':>7}  {'F1':>7}")
for r in rows:
    print(f"{r['model']:<36} {r['variant']:<12} {r['accuracy']*100:>7.2f}  {r['f1']*100:>7.2f}")
PY

echo "Done. Summary written to $OUT_DIR/summary.csv"
