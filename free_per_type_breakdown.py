#!/usr/bin/env python3
"""
Free analysis: per-error-type detection breakdown from Plan B predictions.

Reads Plan B results/abl/<model>__<variant>.json and shows how each of the
3 models' detection accuracy breaks down by the TRUE error type.
This is useful for reviewers who want: "does GPT-4o miss contradictions
more than unrealistic errors?" — we already have the data.
"""
import json, random
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path("/Users/lianghao/Desktop/MathClean/MathDebugger")
PLAN_B = ROOT / "results/abl"
DATA_PATH = ROOT / "check_correct_question/data/math.json"

def stratified_sample(data, seed=42):
    rng = random.Random(seed)
    buckets = {}
    for d in data:
        buckets.setdefault(d["type"], []).append(d)
    out = rng.sample(buckets["correct"], 100)
    for k in ("expression_error","lack_of_conditions","contradictions","unrealistic"):
        out.extend(rng.sample(buckets[k], 25))
    rng.shuffle(out)
    return out

# ---- rebuild the exact subset Plan B used
items = stratified_sample(json.load(open(DATA_PATH)))
true_types = [it["type"] for it in items]

# ---- read Plan B outputs
results = defaultdict(dict)   # model -> variant -> preds
for f in PLAN_B.glob("*.json"):
    name = f.stem                        # e.g. "gpt-4o-2024-11-20__zero_shot"
    model_raw, variant = name.split("__")
    mmap = {"gpt-4o-2024-11-20":"GPT-4o",
            "claude-sonnet-4-6":"Claude-Sonnet",
            "qwen2.5-72b-instruct":"Qwen2.5-72B"}
    model = mmap[model_raw]
    payload = json.load(open(f))
    results[model][variant] = payload["preds"]

# ---- per-true-type breakdown: among items of type T,
# what fraction did the model correctly flag as incorrect?
# (For "correct" items, "correct detection" = predicted correct = 1.)
print("="*94)
print("PER-ERROR-TYPE DETECTION BREAKDOWN (CHALLENGING, n=200 stratified, Plan B zero-shot)")
print("="*94)
header = f"{'Model':<18}{'Correct':>10}{'Expr-Err':>12}{'Lack-Cond':>12}{'Contrad.':>12}{'Unreal.':>12}"
print(header)
print("-"*len(header))

fragments = []
for model in ["GPT-4o","Claude-Sonnet","Qwen2.5-72B"]:
    for variant in ["zero_shot"]:   # focus on default prompt
        preds = results[model][variant]
        buckets = defaultdict(lambda: [0,0])
        for t, p in zip(true_types, preds):
            # correct-detection accuracy
            if t == "correct":
                buckets[t][1] += 1; buckets[t][0] += (1 if p==1 else 0)
            else:
                buckets[t][1] += 1; buckets[t][0] += (1 if p==0 else 0)
        row = [model]
        for k in ("correct","expression_error","lack_of_conditions","contradictions","unrealistic"):
            c, n = buckets[k]
            row.append(f"{100*c/n:.1f}%" if n else "--")
        line = f"{row[0]:<18}" + "".join(f"{r:>12}" for r in row[1:])
        print(line); fragments.append((model, variant, row))

# ---- LaTeX snippet for paper appendix
tex = [
"\\begin{table}[h]","\\centering\\small",
"\\caption{Per-error-type detection breakdown on CHALLENGING, from the Plan B "
"prompt-ablation (zero-shot, $n{=}200$ stratified: 100 correct + 25 per error "
"type). Values are the fraction of items in each true class that the model "
"correctly flagged as \\emph{correct}/\\emph{incorrect}. All three models "
"over-accept \\emph{Expression-Error} items, explaining why expression-type "
"scores dominate in main Table~\\ref{tab:check_correct_questions}.}",
"\\begin{tabular}{lccccc}","\\toprule",
"\\textbf{Model} & Correct & Expr-Err & Lack-Cond & Contrad. & Unreal. \\\\",
"\\midrule"]
for model,_,row in fragments:
    cells = row[1:]
    tex.append(f"{model} & " + " & ".join(cells) + " \\\\")
tex += ["\\bottomrule","\\end{tabular}",
        "\\label{tab:per_type_detection_planb}","\\end{table}"]
out = PLAN_B / "per_type_breakdown.tex"
out.write_text("\n".join(tex))
print(f"\nLaTeX fragment written to {out}")
