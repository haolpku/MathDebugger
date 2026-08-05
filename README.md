# MathDebugger

### Can a model verify the math data it learns from?

<p align="center">
  <a href="https://haolpku.github.io/MathDebugger/"><b>Project Website</b></a> ·
  <a href="https://arxiv.org/abs/2502.19058"><b>Paper</b></a> ·
  <a href="#quick-start"><b>Quick Start</b></a> ·
  <a href="#evaluation"><b>Evaluation</b></a>
</p>

<p align="center">
  <img src="fig/cover/cover_page.jpg" width="920" alt="Overview of MathDebugger">
</p>

**MathDebugger** is a type-aware benchmark for detecting and classifying errors in synthetic mathematical questions and answers. It is designed for evaluating LLMs, reward models, and data-cleaning systems before noisy synthetic data enters a training pipeline.

> **The key message:** being good at solving math does not guarantee being good at verifying it. MathDebugger turns this gap into a measurable benchmark.

## Why MathDebugger?

Synthetic math data is scalable, but a plausible-looking question or solution can still contain missing conditions, contradictions, faulty reasoning, or subtle computation errors. MathDebugger helps answer three practical questions:

- **Is this question or answer correct?**
- **If it is wrong, what kind of error is it?**
- **Can an explicit error type help a model repair it?**

Our experiments show that strong reasoning models remain far from saturation on fine-grained verification, while error-type supervision consistently improves correction accuracy.

## At a Glance

| | MathDebugger |
|---|---:|
| Questions | **4,000** (2,000 correct + 2,000 erroneous) |
| Annotated answers | **2,000** (610 erroneous) |
| Question error types | **4** |
| Answer error types | **3** |
| Evaluation tasks | **4** |
| Evaluated systems | **14 LLMs + 3 PRMs** |
| Difficulty levels | **SIMPLE** (GSM8K-based) + **CHALLENGING** (MATH-based) |

The benchmark covers four tasks:

| Task | Input | Output |
|---|---|---|
| Question error detection | Question | correct / incorrect |
| Question error-type classification | Incorrect question | expression, missing conditions, contradiction, or unrealistic |
| Answer error detection | Question + answer | correct / incorrect |
| Answer error-type classification | Question + incorrect answer | logic, computing, or expression |

## Quick Start

```bash
git clone https://github.com/haolpku/MathDebugger.git
cd MathDebugger
pip install -r requirements.txt
```

The benchmark data are already included:

```text
check_correct_question/data/   # question correctness
check_type_question/data/      # question error types
check_correct_answer/data/     # answer correctness
check_type_answer/data/        # answer error types
```

Run the protocol tests:

```bash
python -m unittest discover -s tests -v
```

## Evaluation

`evaluate.py` is the official evaluator for all four tasks. It reports Accuracy, F1/Macro-F1, per-class results, confusion matrices, deterministic baselines, and bootstrap confidence intervals.

```bash
# Question error detection
python evaluate.py \
  --task correct_question \
  --dataset math \
  --predictions check_correct_question/output/cot_math_GPT_gpt-4o.json

# Answer error-type classification
python evaluate.py \
  --task type_answer \
  --dataset gsm8k \
  --predictions check_type_answer/output/cot_gsm8k_GPT_gpt-4o.json \
  --n-bootstrap 5000 \
  --output-json results/type_answer_gpt4o.json
```

Evaluation follows the paper exactly:

- `correct` / `no error` is the positive class for binary F1;
- unparseable outputs become `Other` and always count as incorrect;
- type classification uses Macro-F1 over the benchmark error classes;
- prediction IDs are validated before scoring.

## Model Inference

### API models

```bash
cd check_correct_answer  # or another task directory
python cot_GPT.py --model gpt-4o --dataset gsm8k
python cot_GPT.py --model gpt-4o --dataset math
```

### Local models

```bash
cd check_correct_answer  # or another task directory
CUDA_VISIBLE_DEVICES=0,1 python cot.py \
  --model Llama-3.1-8B-Instruct \
  --dataset math
```

### Process reward models

```bash
cd check_correct_answer
CUDA_VISIBLE_DEVICES=0 python cot_shepherd_prm.py \
  --model math-shepherd-mistral-7b-prm \
  --dataset math

CUDA_VISIBLE_DEVICES=0 python cot_qwen_prm.py \
  --model Qwen2.5-Math-PRM-7B \
  --dataset math
```

<details>
<summary><b>Dataset format and examples</b></summary>

### Answer-side data

```json
{
  "question": "The question text",
  "answer": "The proposed solution",
  "extent": "obvious error | not obvious error | no error",
  "type": "logic error | expression error | computing error | null"
}
```

### Question-side data

```json
{
  "output": "The question text",
  "type": "contradictions | expression_error | lack_of_conditions | unrealistic | correct"
}
```

`gsm8k.json` contains the SIMPLE split and `math.json` contains the CHALLENGING split.

</details>

<details>
<summary><b>Reproducibility and analysis tools</b></summary>

| Script | Purpose |
|---|---|
| `contamination_analysis.py` | N-gram overlap with seed datasets |
| `run_multi_seed.py` | Multi-run mean and standard deviation |
| `prompt_ablation.py` | Zero-shot, 3-shot, and rephrased prompts |
| `compute_iaa_error_type.py` | Fleiss' kappa for error-type labels |
| `analysis_error_type_difficulty.py` | Error type × difficulty breakdown |
| `correction_significance.py` | Paired bootstrap tests for correction gains |
| `analysis_model_error_breakdown.py` | Per-model confusion and failure patterns |

Examples:

```bash
# Contamination analysis
python contamination_analysis.py \
  --benchmark_dir check_correct_question/data

# Multi-seed evaluation
python run_multi_seed.py \
  --task correct_answer \
  --model gpt-4o \
  --dataset math \
  --n_runs 3 \
  --api_key $OPENAI_API_KEY \
  --base_url $OPENAI_BASE_URL

# Prompt ablation
python prompt_ablation.py \
  --task correct_answer \
  --model gpt-4o \
  --dataset math \
  --api_key $OPENAI_API_KEY \
  --base_url $OPENAI_BASE_URL

# Correction significance test
python correction_significance.py --simulate
```

</details>

## Project Website

Explore the benchmark, tasks, dataset composition, and key findings at:

**https://haolpku.github.io/MathDebugger/**

## Citation

If MathDebugger is useful for your research, please cite:

```bibtex
@article{liang2025mathdebugger,
  title   = {MathDebugger: A Benchmark for Type-Aware Error Detection in Synthetic Math Data},
  author  = {Liang, Hao and Qiang, Meiyi and Li, Yuying and He, Zefeng and Ma, Xiaochen and An, Ruichuan and Guo, Yongzhen and Zhu, Zhengzhou and Cui, Bin and Zhang, Wentao},
  journal = {arXiv preprint arXiv:2502.19058},
  year    = {2025}
}
```

## Contact

Questions and collaborations are welcome. Please open an issue or contact **Wentao Zhang** at `wentao.zhang@pku.edu.cn`.

---

<p align="center">
  <b>Clean math data starts with knowing exactly what went wrong.</b>
</p>
