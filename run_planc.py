#!/usr/bin/env python3
"""
Plan C: Full multi-seed variance + all-task + all-model-rep study.

Produces the following drop-ins for the EMNLP revision:

  1. Main-table std dev (multi-seed) for 3 representative models on 4 tasks.
  2. Bootstrap 95% CIs (n=1000) per (model, task, subset).
  3. All-model confusion matrices on type-detection tasks.
  4. results/planc/summary.csv + latex_table_*.tex for direct paste.

Stratified sample per (task, split):
  - correct_question  : 100 correct + 25×4 errors       = 200
  - correct_answer    : 160 no-error + 40 error         = 200
  - type_question     : 50 per error type               = 200
  - type_answer       : all (≤200 per split)            = 163 or 200

  Models:   gpt-4o-2024-11-20, claude-sonnet-4-6, qwen2.5-72b-instruct
  Seeds:    3 (temperature=1, different RNG seeds for shuffling and API)
  Splits:   gsm8k (SIMPLE), math (CHALLENGING)

  Concurrency: 32 threads.

  Total calls ≈ 4 tasks × 2 splits × 200 items × 3 models × 3 seeds ≈ 14.4K
  Budget estimate ≈ $20-30, wall clock ≈ 25-40 min.
"""
import os, json, csv, random, time, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter

import numpy as np
from openai import OpenAI
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from tqdm import tqdm

# ---------------------------------------------------------------- config
API_KEY  = os.environ.get("OPENAI_API_KEY", "")
BASE_URL = os.environ.get("OPENAI_BASE_URL", "")

MODELS = [
    ("gpt-4o-2024-11-20",    "GPT-4o"),
    ("claude-sonnet-4-6",    "Claude-Sonnet"),
    ("qwen2.5-72b-instruct", "Qwen2.5-72B"),
]
SEEDS         = [7, 13, 42]
CONCURRENCY   = 32
ROOT          = Path("/Users/lianghao/Desktop/MathClean/MathDebugger")
OUT_DIR       = ROOT / "results" / "planc"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TASKS = {
    "correct_question": {
        "dirname": "check_correct_question",
        "system": "You are an intelligent chatbot designed for evaluating math questions.",
        "question_key": "output",
        "has_answer": False,
        "target": "binary",
        "labels": ["incorrect", "correct"],
        "gold_fn": lambda e: 1 if e["type"] == "correct" else 0,
        "prompt": (
            "I want you to evaluate the following math question:\n"
            "Question: {question}\n"
            "Please determine if the question is correct or not. "
            "Answer Step By Step, and finally answer 'Correct' or 'Incorrect'.\n"
        ),
    },
    "correct_answer": {
        "dirname": "check_correct_answer",
        "system": "You are an intelligent chatbot designed for evaluating math questions and answers.",
        "question_key": "question",
        "has_answer": True,
        "target": "binary",
        "labels": ["incorrect", "correct"],
        "gold_fn": lambda e: 1 if e["extent"] == "no error" else 0,
        "prompt": (
            "I want you to evaluate the following math question and answer:\n"
            "Question: {question}\nAnswer: {answer}\n"
            "Please determine if the answer is correct or not. "
            "Answer Step By Step, and finally answer 'Correct' or 'Incorrect'.\n"
        ),
    },
    "type_question": {
        "dirname": "check_type_question",
        "system": "You are an intelligent chatbot designed for evaluating math questions.",
        "question_key": "output",
        "has_answer": False,
        "target": "type_q",
        "labels": ["expression_error", "lack_of_conditions", "contradictions", "unrealistic"],
        "gold_fn": lambda e: e["type"],
        "prompt": (
            "I want you to evaluate the following math question:\n"
            "Question: {question}\n"
            "The question is incorrect. Classify the type of error.\n\n"
            "Return one of: \"expression_error\", \"lack_of_conditions\", "
            "\"contradictions\", \"unrealistic\".\n"
            "Answer Step By Step, and finally return only one error type.\n"
        ),
    },
    "type_answer": {
        "dirname": "check_type_answer",
        "system": "You are an intelligent chatbot designed for evaluating math questions and answers.",
        "question_key": "question",
        "has_answer": True,
        "target": "type_a",
        "labels": ["logic error", "computing error", "expression error"],
        "gold_fn": lambda e: e["type"],
        "prompt": (
            "I want you to evaluate the following math question and answer:\n"
            "Question: {question}\nAnswer: {answer}\n"
            "The answer is incorrect. Classify the type of error.\n\n"
            "Return one of: \"logic error\", \"computing error\", \"expression error\".\n"
            "Answer Step By Step, and finally return only one error type.\n"
        ),
    },
}

# --------------------------------------------------------------- parsers
def parse_binary(text):
    if not text:
        return 0
    t = text
    inc = t.rfind("Incorrect"); cor = t.rfind("Correct")
    if inc == -1 and cor == -1:
        tl = t.lower()
        inc = tl.rfind("incorrect"); cor = tl.rfind("correct")
    return 1 if cor > inc else 0

def parse_type_q(text):
    if not text:
        return None
    keys = ["expression_error", "lack_of_conditions", "contradictions", "unrealistic"]
    positions = {k: text.rfind(k) for k in keys}
    valid = {k: v for k, v in positions.items() if v != -1}
    return max(valid, key=valid.get) if valid else None

def parse_type_a(text):
    if not text:
        return None
    keys = ["logic error", "computing error", "expression error"]
    positions = {k: text.rfind(k) for k in keys}
    valid = {k: v for k, v in positions.items() if v != -1}
    return max(valid, key=valid.get) if valid else None

PARSERS = {
    "binary": parse_binary,
    "type_q": parse_type_q,
    "type_a": parse_type_a,
}

# --------------------------------------------------------------- sampling
def stratified_sample_correct_question(data, seed, n_correct=100, n_err_each=25):
    rng = random.Random(seed)
    buckets = {}
    for e in data:
        buckets.setdefault(e["type"], []).append(e)
    out = rng.sample(buckets["correct"], min(n_correct, len(buckets["correct"])))
    for k in ("expression_error", "lack_of_conditions", "contradictions", "unrealistic"):
        out.extend(rng.sample(buckets[k], min(n_err_each, len(buckets[k]))))
    rng.shuffle(out)
    return out

def stratified_sample_correct_answer(data, seed, n_no=160, n_err=40):
    rng = random.Random(seed)
    buckets = {"no error": [], "error": []}
    for e in data:
        buckets["no error" if e["extent"] == "no error" else "error"].append(e)
    out = rng.sample(buckets["no error"], min(n_no, len(buckets["no error"])))
    out += rng.sample(buckets["error"], min(n_err, len(buckets["error"])))
    rng.shuffle(out)
    return out

def stratified_sample_type_question(data, seed, n_each=50):
    rng = random.Random(seed)
    buckets = {}
    for e in data:
        buckets.setdefault(e["type"], []).append(e)
    out = []
    for k in ("expression_error", "lack_of_conditions", "contradictions", "unrealistic"):
        out.extend(rng.sample(buckets[k], min(n_each, len(buckets[k]))))
    rng.shuffle(out)
    return out

def stratified_sample_type_answer(data, seed, cap=200):
    # type_answer sizes are small (163 or 447); take up to cap preserving stratification
    rng = random.Random(seed)
    buckets = {}
    for e in data:
        buckets.setdefault(e["type"], []).append(e)
    n_each = max(1, cap // len(buckets))
    out = []
    for k, items in buckets.items():
        out.extend(rng.sample(items, min(n_each, len(items))))
    rng.shuffle(out)
    return out[:cap]

SAMPLERS = {
    "correct_question": stratified_sample_correct_question,
    "correct_answer":   stratified_sample_correct_answer,
    "type_question":    stratified_sample_type_question,
    "type_answer":      stratified_sample_type_answer,
}

# --------------------------------------------------------------- runner
def run_combo(client, model_id, task, items, seed):
    cfg = TASKS[task]
    tmpl = cfg["prompt"]
    parse = PARSERS[cfg["target"]]
    preds = [None] * len(items)

    def _call(idx_it):
        idx, it = idx_it
        q = it.get(cfg["question_key"], "")
        a = it.get("answer", "") if cfg["has_answer"] else ""
        prompt = tmpl.format(question=q, answer=a) if cfg["has_answer"] else tmpl.format(question=q)
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=[{"role":"system","content":cfg["system"]},
                              {"role":"user","content":prompt}],
                    temperature=1.0,
                    seed=seed,
                    max_tokens=700,
                )
                return idx, parse(resp.choices[0].message.content or "")
            except Exception:
                time.sleep(2 * (attempt + 1))
        return idx, None

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
        futures = [ex.submit(_call, (i, it)) for i, it in enumerate(items)]
        for f in tqdm(as_completed(futures), total=len(futures),
                       desc=f"{model_id[:20]:<20}/{task:<16}/s{seed}", ncols=100):
            idx, pred = f.result()
            preds[idx] = pred
    return preds

# ------------------------------------------------------------ statistics
def bootstrap_ci(y_true, y_pred, metric_fn, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    arr_t, arr_p = np.array(y_true), np.array(y_pred)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            scores.append(metric_fn(arr_t[idx], arr_p[idx]))
        except Exception:
            continue
    if not scores: return (0.0, 0.0)
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))

def compute_metrics(task, gold, preds):
    tgt = TASKS[task]["target"]
    labels = TASKS[task]["labels"]
    # Filter Nones to "wrong" class
    if tgt == "binary":
        y = gold
        p = [x if x is not None else 0 for x in preds]
        acc = accuracy_score(y, p)
        f1  = f1_score(y, p, zero_division=0)
        acc_lo, acc_hi = bootstrap_ci(y, p, accuracy_score)
        f1_lo, f1_hi   = bootstrap_ci(y, p, lambda a,b: f1_score(a,b,zero_division=0))
        return {"acc": acc*100, "f1": f1*100,
                "acc_ci": [acc_lo*100, acc_hi*100],
                "f1_ci":  [f1_lo*100, f1_hi*100]}
    else:
        # type_q or type_a: multi-class; None predictions become "Other"
        label2idx = {l: i for i, l in enumerate(labels)}
        y = [label2idx[g] for g in gold]
        # For predictions that don't match any label, assign a dedicated "other"
        # index so they count as errors but don't contaminate real classes.
        other_idx = len(labels)
        p = [label2idx[x] if x in label2idx else other_idx for x in preds]
        acc = accuracy_score(y, p)
        mf1 = f1_score(y, p, labels=list(range(len(labels))), average="macro", zero_division=0)
        acc_lo, acc_hi = bootstrap_ci(y, p, accuracy_score)
        mf1_lo, mf1_hi = bootstrap_ci(y, p,
            lambda a,b: f1_score(a,b,labels=list(range(len(labels))),
                                 average="macro", zero_division=0))
        # Confusion matrix over real labels only (ignore Other/unparseable for CM)
        y_kept = [yy for yy,pp in zip(y,p) if pp != other_idx]
        p_kept = [pp for pp in p if pp != other_idx]
        cm = confusion_matrix(y_kept, p_kept, labels=list(range(len(labels)))).tolist() if y_kept else []
        unparseable = sum(1 for pp in p if pp == other_idx)
        return {"acc": acc*100, "f1": mf1*100,
                "acc_ci": [acc_lo*100, acc_hi*100],
                "f1_ci":  [mf1_lo*100, mf1_hi*100],
                "confusion": cm, "unparseable": unparseable}

# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=list(TASKS),
                    help="subset of tasks to run")
    ap.add_argument("--splits", nargs="*", default=["gsm8k","math"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only_model", default=None, help="run only this model")
    args = ap.parse_args()

    if not API_KEY:
        raise SystemExit("set OPENAI_API_KEY")
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL or None)

    summary_rows = []
    for task in args.tasks:
        cfg = TASKS[task]
        for split in args.splits:
            data_path = ROOT / cfg["dirname"] / "data" / f"{split}.json"
            raw = json.load(open(data_path))
            for seed in SEEDS:
                items = SAMPLERS[task](raw, seed)
                gold  = [cfg["gold_fn"](e) for e in items]
                for model_id, model_name in MODELS:
                    if args.only_model and args.only_model != model_id:
                        continue
                    out_json = OUT_DIR / f"{task}__{split}__{model_id.replace('/','_')}__s{seed}.json"
                    if args.resume and out_json.exists():
                        payload = json.load(open(out_json))
                        preds = payload["preds"]
                        print(f"[skip] {out_json.name}  n={len(preds)}")
                    else:
                        t0 = time.time()
                        preds = run_combo(client, model_id, task, items, seed)
                        dt = time.time() - t0
                        payload = {"task":task,"split":split,"model":model_id,
                                    "seed":seed,"items_n":len(items),
                                    "preds":preds,"gold":gold,"seconds":dt}
                        json.dump(payload, open(out_json,"w"), indent=2)
                        print(f"[done] {out_json.name}  {dt:.0f}s")

                    stats = compute_metrics(task, gold, preds)
                    row = {"task":task,"split":split,"model":model_name,
                           "seed":seed,"n":len(gold),**stats}
                    summary_rows.append(row)

    # Aggregate across seeds
    aggregated = {}
    for r in summary_rows:
        key = (r["task"], r["split"], r["model"])
        aggregated.setdefault(key, []).append(r)

    agg_rows = []
    for (task,split,model), rows in aggregated.items():
        accs = [r["acc"] for r in rows]
        f1s  = [r["f1"]  for r in rows]
        row = {"task":task,"split":split,"model":model,
               "n_seeds":len(rows),"n":rows[0]["n"],
               "acc_mean":float(np.mean(accs)),"acc_std":float(np.std(accs, ddof=1) if len(accs)>1 else 0.0),
               "f1_mean":float(np.mean(f1s)),"f1_std":float(np.std(f1s, ddof=1) if len(f1s)>1 else 0.0),
               "acc_ci_lo":float(np.mean([r["acc_ci"][0] for r in rows])),
               "acc_ci_hi":float(np.mean([r["acc_ci"][1] for r in rows])),
               "f1_ci_lo":float(np.mean([r["f1_ci"][0] for r in rows])),
               "f1_ci_hi":float(np.mean([r["f1_ci"][1] for r in rows]))}
        agg_rows.append(row)

    # Save
    with open(OUT_DIR/"per_seed.csv","w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task","split","model","seed","n","acc","f1",
                                           "acc_ci","f1_ci"])
        w.writeheader()
        for r in summary_rows:
            w.writerow({k:r.get(k,"") for k in w.fieldnames})

    with open(OUT_DIR/"aggregated.csv","w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader(); w.writerows(agg_rows)

    # Build pretty report
    print("\n" + "="*90)
    print("AGGREGATED RESULTS (mean ± std across 3 seeds)")
    print("="*90)
    print(f"{'task':<18}{'split':<8}{'model':<16}{'Acc (mean±std)':<20}{'F1 (mean±std)':<20}{'95% CI (acc)':<20}")
    for r in sorted(agg_rows, key=lambda x:(x['task'],x['split'],x['model'])):
        ci_txt = f"[{r['acc_ci_lo']:.1f},{r['acc_ci_hi']:.1f}]"
        print(f"{r['task']:<18}{r['split']:<8}{r['model']:<16}"
              f"{r['acc_mean']:.2f}±{r['acc_std']:.2f}        "
              f"{r['f1_mean']:.2f}±{r['f1_std']:.2f}        {ci_txt}")

    print(f"\nResults written to {OUT_DIR}/aggregated.csv + per_seed.csv")

if __name__ == "__main__":
    main()
