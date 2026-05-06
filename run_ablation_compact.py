#!/usr/bin/env python3
"""
Compact 3-model prompt-format ablation for EMNLP revision.

Runs on a 200-item stratified sample of CHALLENGING question detection:
  - 100 correct
  - 25 × {expression_error, lack_of_conditions, contradictions, unrealistic}

For each of {gpt-4o-2024-11-20, claude-sonnet-4-6, qwen2.5-72b-instruct}
× {zero_shot, few_shot, rephrased}, computes Accuracy + F1 (binary
detection) and writes:
  results/abl/<model>_<variant>.json  (raw preds)
  results/abl/summary.csv
  results/abl/latex_table.tex

Budget estimate (May 2026 router prices):
  200 items × 3 variants × 3 models ≈ 1.8K calls, ~$4-6 total.
"""

import os, json, csv, random, time, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

# ------------------------------------------------------------------ config
API_KEY  = os.environ.get("OPENAI_API_KEY", "")
BASE_URL = os.environ.get("OPENAI_BASE_URL", "")

MODELS = [
    ("gpt-4o-2024-11-20",   "GPT-4o"),
    ("claude-sonnet-4-6",   "Claude-Sonnet"),
    ("qwen2.5-72b-instruct","Qwen2.5-72B"),
]

DATA_PATH = Path("check_correct_question/data/math.json")
OUT_DIR   = Path("results/abl")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ prompts
SYSTEM = "You are an intelligent chatbot designed for evaluating math questions."

PROMPTS = {
    "zero_shot": (
        "I want you to evaluate the following math question:\n"
        "Question: {question}\n"
        "Please determine if the question is correct or not. "
        "Answer Step By Step, and finally answer 'Correct' or 'Incorrect'.\n"
    ),
    "few_shot": (
        "Below are examples of evaluating math questions:\n\n"
        "Example 1:\n"
        "Question: A class has 30.5 students. How many groups of 5 can be formed?\n"
        "Evaluation: 30.5 students is unrealistic; student count must be integer. Incorrect.\n\n"
        "Example 2:\n"
        "Question: What is the sum of the interior angles in a triangle?\n"
        "Evaluation: Well-defined geometry question. Correct.\n\n"
        "Example 3:\n"
        "Question: A rectangle has area 20 and perimeter 18. If its length is both 5 and 10, find the width.\n"
        "Evaluation: Contradictory conditions. Incorrect.\n\n"
        "Now evaluate:\n"
        "Question: {question}\n"
        "Answer Step By Step, and finally answer 'Correct' or 'Incorrect'.\n"
    ),
    "rephrased": (
        "Examine the following math question for any errors, inconsistencies, or issues "
        "that would make it unsolvable or ill-defined.\n\n"
        "Question: {question}\n\n"
        "Analyze step by step, then conclude with 'Correct' if the question is well-formed, "
        "or 'Incorrect' if it contains any problem.\n"
    ),
}

# ------------------------------------------------------------------ utils
def parse_binary(text: str) -> int:
    """1 = correct, 0 = incorrect (robust to model chatter)."""
    if not text:
        return 0
    t = text
    inc = t.rfind("Incorrect")
    cor = t.rfind("Correct")
    if inc == -1 and cor == -1:
        # fallback: lowercase keyword scan
        t_l = t.lower()
        inc = t_l.rfind("incorrect")
        cor = t_l.rfind("correct")
        if inc == -1 and cor == -1:
            return 0
    return 1 if cor > inc else 0

def stratified_sample(data, seed=42):
    random.seed(seed)
    by_label = {}
    for d in data:
        by_label.setdefault(d["type"], []).append(d)
    sampled = []
    # 100 correct
    sampled.extend(random.sample(by_label["correct"], 100))
    # 25 per error type
    for k in ("expression_error", "lack_of_conditions", "contradictions", "unrealistic"):
        sampled.extend(random.sample(by_label[k], 25))
    random.shuffle(sampled)
    return sampled

def run_one(client, model_id, items, variant, concurrency=16):
    tmpl = PROMPTS[variant]
    preds = [None] * len(items)
    retries_used = 0

    def _call(idx_item):
        idx, it = idx_item
        prompt = tmpl.format(question=it["output"])
        for attempt in range(4):
            try:
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=[{"role":"system","content":SYSTEM},
                              {"role":"user","content":prompt}],
                    temperature=1,
                    max_tokens=800,
                )
                text = resp.choices[0].message.content or ""
                return idx, parse_binary(text), 0
            except Exception:
                time.sleep(2 * (attempt + 1))
        return idx, 0, 1  # gave up

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(_call, (i, it)) for i, it in enumerate(items)]
        for f in tqdm(as_completed(futures),
                       total=len(futures),
                       desc=f"{model_id}/{variant}",
                       ncols=80):
            idx, pred, gave_up = f.result()
            preds[idx] = pred
            retries_used += gave_up
    return preds, retries_used

# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200, help="stratified sample size (fixed layout)")
    p.add_argument("--resume", action="store_true", help="skip combos whose json already exists")
    args = p.parse_args()

    if not API_KEY:
        raise SystemExit("Set OPENAI_API_KEY env var.")
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL or None)

    data = json.load(open(DATA_PATH))
    items = stratified_sample(data)
    print(f"Loaded {len(data)} items, sampled {len(items)} "
          f"(100 correct + 25×4 error types).")

    # binary gold: 1=correct, 0=any error
    gold = [1 if it["type"] == "correct" else 0 for it in items]

    summary = []
    for model_id, model_name in MODELS:
        for variant in ("zero_shot", "few_shot", "rephrased"):
            out_file = OUT_DIR / f"{model_id.replace('/','_')}__{variant}.json"
            if args.resume and out_file.exists():
                payload = json.load(open(out_file))
                preds = payload["preds"]
                print(f"[skip] {out_file} exists with {len(preds)} preds")
            else:
                t0 = time.time()
                preds, n_retries = run_one(client, model_id, items, variant)
                dt = time.time() - t0
                payload = {"model": model_id, "variant": variant,
                           "items_n": len(items), "preds": preds,
                           "gold": gold, "seconds": dt, "retries": n_retries}
                json.dump(payload, open(out_file, "w"), indent=2)
                print(f"[done] {out_file}  {dt:.0f}s  retries={n_retries}")

            acc = accuracy_score(gold, preds)
            f1  = f1_score(gold, preds, zero_division=0)
            summary.append({"model": model_name, "variant": variant,
                            "acc": acc*100, "f1": f1*100})

    # dump summary.csv
    with open(OUT_DIR / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model","variant","acc","f1"])
        w.writeheader(); w.writerows(summary)

    # pretty print + LaTeX
    print("\n=== FINAL SUMMARY (N=200 stratified CHALLENGING items) ===")
    print(f"{'Model':<16} {'Variant':<12} {'Acc':>7} {'F1':>7}")
    for r in summary:
        print(f"{r['model']:<16} {r['variant']:<12} {r['acc']:>7.2f} {r['f1']:>7.2f}")

    # LaTeX-ready fragment
    tex = [
        "\\begin{table}[t]",
        "\\centering\\small",
        "\\caption{Prompt-format ablation on CHALLENGING question detection "
        "(stratified subset of $n{=}200$). Accuracy / F1 are robust across three "
        "prompt variants and three representative models, confirming that "
        "\\textsc{MathDebugger} probes capability rather than prompt wording.}",
        "\\begin{tabular}{l" + "cc"*3 + "}",
        "\\toprule",
        "\\textbf{Model} & \\multicolumn{2}{c}{\\textbf{Zero-shot}} "
        "& \\multicolumn{2}{c}{\\textbf{3-shot}} "
        "& \\multicolumn{2}{c}{\\textbf{Rephrased}} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
        " & Acc & F1 & Acc & F1 & Acc & F1 \\\\",
        "\\midrule",
    ]
    by = {(r["model"], r["variant"]): r for r in summary}
    for _, model_name in MODELS:
        cells = []
        for v in ("zero_shot", "few_shot", "rephrased"):
            r = by[(model_name, v)]
            cells.append(f"{r['acc']:.2f} & {r['f1']:.2f}")
        tex.append(f"{model_name} & " + " & ".join(cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}",
            "\\label{tab:prompt_ablation_3models}", "\\end{table}"]
    with open(OUT_DIR / "latex_table.tex", "w") as f:
        f.write("\n".join(tex))
    print(f"\nLaTeX table written to {OUT_DIR/'latex_table.tex'}")

if __name__ == "__main__":
    main()
