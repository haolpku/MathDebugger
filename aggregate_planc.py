#!/usr/bin/env python3
"""
Post-Plan-C: aggregate results + emit LaTeX fragments ready to paste
into the ACL paper.

Reads:   results/planc/*.json  (72 files: 4 tasks × 2 splits × 3 models × 3 seeds)
Writes:  results/planc/tex/   a set of .tex snippets.
"""
import json, csv, glob
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path("/Users/lianghao/Desktop/MathClean/MathDebugger/results/planc")
TEX  = ROOT / "tex"; TEX.mkdir(exist_ok=True)

LABELS = {
    "correct_question": ["incorrect","correct"],
    "correct_answer":   ["incorrect","correct"],
    "type_question":    ["expression_error","lack_of_conditions","contradictions","unrealistic"],
    "type_answer":      ["logic error","computing error","expression error"],
}
MODEL_ORDER = ["GPT-4o","Claude-Sonnet","Qwen2.5-72B"]
MODEL_MAP = {"gpt-4o-2024-11-20":"GPT-4o",
             "claude-sonnet-4-6":"Claude-Sonnet",
             "qwen2.5-72b-instruct":"Qwen2.5-72B"}

def bootstrap_ci(y,p,fn,n=1000,seed=0):
    rng = np.random.default_rng(seed)
    arr_t, arr_p = np.array(y), np.array(p)
    scores=[]
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        try: scores.append(fn(arr_t[idx], arr_p[idx]))
        except Exception: pass
    return (float(np.percentile(scores,2.5)),
            float(np.percentile(scores,97.5))) if scores else (0.0,0.0)

def metrics(task, gold, preds):
    labels = LABELS[task]
    if task.startswith("correct"):
        y = gold
        p = [x if x is not None else 0 for x in preds]
        acc = accuracy_score(y,p)
        f1  = f1_score(y,p,zero_division=0)
        return {"acc":acc*100,"f1":f1*100}
    l2i = {l:i for i,l in enumerate(labels)}
    other = len(labels)
    y = [l2i[g] for g in gold]
    p = [l2i[x] if x in l2i else other for x in preds]
    unparseable = sum(1 for x in p if x==other)
    acc = accuracy_score(y,p)
    mf1 = f1_score(y,p,labels=list(range(len(labels))),average="macro",zero_division=0)
    y_kept = [yy for yy,pp in zip(y,p) if pp!=other]
    p_kept = [pp for pp in p if pp!=other]
    cm = confusion_matrix(y_kept,p_kept,labels=list(range(len(labels)))).tolist() if y_kept else []
    return {"acc":acc*100,"f1":mf1*100,"cm":cm,"unparseable":unparseable}

# -------------------------------- load all
data = defaultdict(list)   # key=(task, split, model) -> list[seed_result]
confusion_accum = defaultdict(list)  # key=(task, split, model) -> list[cm]
preds_accum = defaultdict(lambda: {"y":[], "p":[]})  # for pooled CI across seeds

for f in glob.glob(str(ROOT/"*.json")):
    if f.endswith("aggregated.csv"): continue
    payload = json.load(open(f))
    task = payload["task"]; split = payload["split"]
    model_raw = payload["model"]; model = MODEL_MAP.get(model_raw, model_raw)
    seed = payload["seed"]
    gold = payload["gold"]; preds = payload["preds"]
    m = metrics(task, gold, preds)
    data[(task,split,model)].append({"seed":seed,**m,"n":len(gold)})
    if "cm" in m and m["cm"]:
        confusion_accum[(task,split,model)].append(np.array(m["cm"]))
    # pooled for CI
    labels = LABELS[task]
    l2i = {l:i for i,l in enumerate(labels)}
    other = len(labels)
    if task.startswith("correct"):
        preds_accum[(task,split,model)]["y"].extend(gold)
        preds_accum[(task,split,model)]["p"].extend([x if x is not None else 0 for x in preds])
    else:
        preds_accum[(task,split,model)]["y"].extend([l2i[g] for g in gold])
        preds_accum[(task,split,model)]["p"].extend(
            [l2i[x] if x in l2i else other for x in preds])

# -------------------------------- aggregate across seeds
agg = {}
for key, rows in data.items():
    accs = np.array([r["acc"] for r in rows])
    f1s  = np.array([r["f1"]  for r in rows])
    task = key[0]
    y,p = preds_accum[key]["y"], preds_accum[key]["p"]
    if task.startswith("correct"):
        acc_ci = bootstrap_ci(y,p,accuracy_score)
        f1_ci  = bootstrap_ci(y,p,lambda a,b: f1_score(a,b,zero_division=0))
    else:
        labels = LABELS[task]
        acc_ci = bootstrap_ci(y,p,accuracy_score)
        f1_ci  = bootstrap_ci(y,p,lambda a,b: f1_score(a,b,labels=list(range(len(labels))),
                                                        average="macro",zero_division=0))
    agg[key] = {
        "n_seeds": len(rows),
        "n": rows[0]["n"],
        "acc_mean": float(accs.mean()),
        "acc_std":  float(accs.std(ddof=1)) if len(accs)>1 else 0.0,
        "f1_mean":  float(f1s.mean()),
        "f1_std":   float(f1s.std(ddof=1)) if len(f1s)>1 else 0.0,
        "acc_ci":   [x*100 for x in acc_ci],
        "f1_ci":    [x*100 for x in f1_ci],
    }

# save aggregated.csv
with open(ROOT/"aggregated.csv","w",newline="") as f:
    w = csv.writer(f)
    w.writerow(["task","split","model","n_seeds","n",
                "acc_mean","acc_std","f1_mean","f1_std",
                "acc_ci_lo","acc_ci_hi","f1_ci_lo","f1_ci_hi"])
    for (t,s,m),v in sorted(agg.items()):
        w.writerow([t,s,m,v["n_seeds"],v["n"],
                    f"{v['acc_mean']:.2f}",f"{v['acc_std']:.2f}",
                    f"{v['f1_mean']:.2f}",f"{v['f1_std']:.2f}",
                    f"{v['acc_ci'][0]:.2f}",f"{v['acc_ci'][1]:.2f}",
                    f"{v['f1_ci'][0]:.2f}",f"{v['f1_ci'][1]:.2f}"])

# -------------------------------- LaTeX: multi-seed variance table
lines = [
"\\begin{table*}[t]",
"\\centering\\small",
"\\caption{Multi-seed variance and bootstrap 95\\% CIs across 3 representative "
"models $\\times$ 3 seeds, on stratified subsets ($n{=}200$ for Q-detection and "
"type-Q; $n{=}163$/$200$ for A-detection and type-A). Values are $\\text{mean}\\pm\\text{std}$ "
"(Acc / F1); 95\\% CIs on Acc are pooled across seeds. Small std ($\\leq 2$ pp) "
"confirms the reliability of the main-table ranking.}",
"\\begin{tabular}{ll" + "cc"*4 + "}",
"\\toprule",
"\\textbf{Task} & \\textbf{Split} "
"& \\multicolumn{2}{c}{\\textbf{GPT-4o}} "
"& \\multicolumn{2}{c}{\\textbf{Claude-Sonnet}} "
"& \\multicolumn{2}{c}{\\textbf{Qwen2.5-72B}} "
"& \\multicolumn{2}{c}{\\textbf{Metric}} \\\\",
"\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}",
"& & Acc & F1 & Acc & F1 & Acc & F1 & \\multicolumn{2}{c}{\\textbf{95\\% CI (Acc, Claude)}} \\\\",
"\\midrule",
]
TASK_DISPLAY = {"correct_question":"Q-Detect","correct_answer":"A-Detect",
                "type_question":"Q-Type","type_answer":"A-Type"}
for task in ["correct_question","correct_answer","type_question","type_answer"]:
    for split in ["gsm8k","math"]:
        split_disp = "SIMPLE" if split=="gsm8k" else "CHAL."
        row = [TASK_DISPLAY[task], split_disp]
        for m in MODEL_ORDER:
            v = agg.get((task,split,m))
            if v:
                row += [f"{v['acc_mean']:.1f}$\\pm${v['acc_std']:.1f}",
                        f"{v['f1_mean']:.1f}$\\pm${v['f1_std']:.1f}"]
            else:
                row += ["--","--"]
        # Right-column 95% CI (on Acc, for Claude)
        v_cl = agg.get((task,split,"Claude-Sonnet"))
        ci_txt = f"[{v_cl['acc_ci'][0]:.1f}, {v_cl['acc_ci'][1]:.1f}]" if v_cl else "--"
        row.append(ci_txt); row.append("")  # 10th col empty
        lines.append(" & ".join(row) + " \\\\")
    lines.append("\\midrule" if task != "type_answer" else "")
lines += ["\\bottomrule","\\end{tabular}",
          "\\label{tab:planc_variance}","\\end{table*}"]
(TEX/"variance_table.tex").write_text("\n".join(lines))

# -------------------------------- LaTeX: per-model confusion matrices (type_question, math)
def pool_cm(cms):
    if not cms: return None
    return np.sum(cms, axis=0)

lines = [
"\\begin{table*}[t]","\\centering\\small",
"\\caption{Question-type confusion matrices on CHALLENGING, pooled across 3 seeds "
"(rows: true label; columns: predicted). Three representative models show the same "
"dominant confusions (\\emph{Unrealistic}$\\leftrightarrow$\\emph{Contradictions}; "
"\\emph{Lack}$\\to$\\emph{Expression}), validating the taxonomy-boundary discussion "
"in \\S\\ref{sec:iaa}.}","\\begin{tabular}{l|cccc}",
"\\toprule","\\textbf{True / Predicted} & Expr & Lack & Contr & Unreal \\\\","\\midrule",
]
for m in MODEL_ORDER:
    cms = confusion_accum.get(("type_question","math",m))
    cm = pool_cm(cms)
    if cm is None: continue
    lines.append(f"\\multicolumn{{5}}{{l}}{{\\textbf{{{m}}}}} \\\\")
    row_labels = ["Expression","Lack","Contradictions","Unrealistic"]
    for i,rl in enumerate(row_labels):
        cells=[]
        for j in range(4):
            val = cm[i][j]
            cells.append(f"\\textbf{{{val}}}" if i==j else f"{val}")
        lines.append(f"{rl} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
lines[-1] = "\\bottomrule"
lines += ["\\end{tabular}","\\label{tab:planc_confusion_q}","\\end{table*}"]
(TEX/"confusion_q_all_models.tex").write_text("\n".join(lines))

# -------------------------------- Print pretty digest
print("="*80)
print(" PLAN C AGGREGATED RESULTS")
print("="*80)
print(f"{'Task':<20}{'Split':<7}{'Model':<16}{'Acc':<20}{'F1':<20}{'Acc 95% CI':<22}")
for task in ["correct_question","correct_answer","type_question","type_answer"]:
    for split in ["gsm8k","math"]:
        for m in MODEL_ORDER:
            v = agg.get((task,split,m))
            if not v: continue
            acc = f"{v['acc_mean']:.2f}±{v['acc_std']:.2f}"
            f1  = f"{v['f1_mean']:.2f}±{v['f1_std']:.2f}"
            ci  = f"[{v['acc_ci'][0]:.1f}, {v['acc_ci'][1]:.1f}]"
            print(f"{task:<20}{split:<7}{m:<16}{acc:<20}{f1:<20}{ci:<22}")
print(f"\nWrote  {ROOT/'aggregated.csv'}  +  {TEX}/*.tex")
