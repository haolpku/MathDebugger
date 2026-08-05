## Outlines
- [News](#News)
- [MathDebugger](#MathDebugger)
- [Data Format and Examples](#Data_Format_and_Examples)
  - [Data Format](#Data_Format)
  - [Example](#Example)
- [Usage](#Usage)
  - [Environment](#Environment)
  - [Model Inference](#Model_Inference)
  - [Evaluation](#Evaluation)
  - [Contamination Analysis](#Contamination_Analysis)
  - [Multi-Run Stochasticity Analysis](#Multi-Run_Stochasticity_Analysis)
  - [Prompt Ablation](#Prompt_Ablation)
  - [Error-Type IAA](#Error-Type_IAA)
  - [Error Type × Difficulty Analysis](#Error_Type_×_Difficulty_Analysis)
  - [Correction Gain Significance Test](#Correction_Gain_Significance_Test)
  - [Systematic Error-Type Breakdown by Model](#Systematic_Error-Type_Breakdown_by_Model)

## News

## MathDebugger

<p align="center">
    <img src="fig/cover/cover_page.jpg"> <br>
  Overview of <b>MathDebugger</b>.
</p>


MathDebugger benchmark is designed to evaluate the effectiveness of mathematical data cleaning models. It was proposed to address the issue of quality contamination caused by incorrect mathematical synthetic data.

<div align="center">

<table>
  <tr>
    <td align="center">
      <img src="fig/answer_dataset/answer_dataset.jpg" width="300"><br>
      <b>Distribution of answer_dataset</b>
    </td>
    <td align="center">
      <img src="fig/question_dataset/question_dataset.jpg" width="300"><br>
      <b>Distribution of question_dataset</b>
    </td>
  </tr>
</table>

</div>

The MathDebugger benchmark consists of 2,000 correct questions and 2,000 erroneous questions with additional 2,000 correct and erroneous answers sourced from augmented data based on GSM8K and MATH. Moreover, we also annotate error types for each question or answer, since it can assess whether models can correctly identify the error categories for future improvements.

## Data Format and Examples

MathDebugger is divided into 4 categories: Answer Error Detection, Answer Error Type Detection, Question Error Detection, and Question Error Type Detection.

The four types data of benchmark are placed under the `check_correct_answer/data`, `check_type_answer/data`, `check_correct_question/data` and `check_type_question/data` directory.

### Data Format
#### check_correct_answer and check_type_answer
```json
{
    "question": "[string] The question text",
    "answer": "[string] The answer for the problem",
    "extent": "[string] 'obvious error' | 'not obvious error' | 'no error'",
    "type": "[string|null] 'logic error' | 'expression error' | 'computing error' | null"
}
```
#### check_correct_question and check_type_question
```json
{
    "output": "[string] The question text",
    "type": "[string] 'contradictions' | 'expression_error' | 'lack_of_conditions' | 'unrealistic' | 'correct'"
}
```

### Example
#### check_correct_answer and check_type_answer
```json
{
    "question": "Consider a scenario where a rectangular box has dimensions of 3 by 4 by 5 units...",
    "answer": "Let's break down the problem step by step...",
    "extent": "obvious error",
    "type": "logic error"
}
```
#### check_correct_question and check_type_question
```json
{
    "output": "A circle has a radius of 3 inches. The product of this radius and the circumference of the circle is equal to the circle's area. What is the length of the circumference of the circle, in inches?",
    "type": "contradictions"
}
```

## Usage

### Environment

```bash
pip install -r requirements.txt
```

The evaluator itself uses only the Python standard library, so no package installation is required for evaluation-only use.

### Model Inference

We support three types of model inference: API, local model inference, and PRMs inference.

#### API

```bash
cd check_correct_answer  # or check_type_answer, check_correct_question, check_type_question

python cot_GPT.py --model gpt-4o --dataset math
python cot_GPT.py --model gpt-4o --dataset gsm8k
```

Output format:
```json
{
    "id": 1,
    "generated_text": "[string] The result of model inference",
    "result": "[string] 'correct' or 'incorrect'"
}
```

The result is saved in `output/cot_{dataset}_GPT_{model}.json`.

#### Local Model

```bash
cd check_correct_answer  # or check_type_answer, check_correct_question, check_type_question

CUDA_VISIBLE_DEVICES=0,1 python cot.py --model Llama-3.1-8B-Instruct --dataset gsm8k
CUDA_VISIBLE_DEVICES=0,1 python cot.py --model Llama-3.1-8B-Instruct --dataset math
```

The result is saved in `output/cot_{model}_{dataset}.json`.

#### PRM

```bash
cd check_correct_answer

# Math-Shepherd PRM
CUDA_VISIBLE_DEVICES=0 python cot_shepherd_prm.py --model math-shepherd-mistral-7b-prm --dataset math
CUDA_VISIBLE_DEVICES=0 python cot_shepherd_prm.py --model math-shepherd-mistral-7b-prm --dataset gsm8k

# Qwen PRM
CUDA_VISIBLE_DEVICES=0 python cot_qwen_prm.py --model Qwen2.5-Math-PRM-7B --dataset math
CUDA_VISIBLE_DEVICES=0 python cot_qwen_prm.py --model Qwen2.5-Math-PRM-7B --dataset gsm8k
```

PRM output format (scores):
```json
{
    "id": 1,
    "answer": "[string] The answer for the problem",
    "score": "[float] The score of the answer"
}
```

The preliminary result is saved in `output/cot_prm_{model}_{dataset}.json`.

Then convert scores to binary results:

```bash
python score2result.py --input output/cot_prm_Skywork-PRM-7B_math.json \
                       --output output/cot_prm_Skywork-PRM-7B_math_result.json \
                       --threshold 0.5
```

### Evaluation

`evaluate.py` is the single official evaluator for all four tasks. It implements the protocol reported in the paper:

- binary F1 treats `correct` / `no error` as the positive class;
- unparseable predictions are assigned to an `Other` column and always count as incorrect;
- type Macro-F1 is averaged over the benchmark error classes;
- prediction IDs are validated and used to restore dataset order;
- per-class counts, an `Other`-aware confusion matrix, deterministic baselines, and bootstrap 95% confidence intervals are reported.

```bash
# Question error detection
python evaluate.py \
    --task correct_question \
    --dataset math \
    --predictions check_correct_question/output/cot_math_GPT_gpt-4o.json

# Answer error detection
python evaluate.py \
    --task correct_answer \
    --dataset gsm8k \
    --predictions check_correct_answer/output/cot_gsm8k_GPT_gpt-4o.json

# Question error-type classification
python evaluate.py \
    --task type_question \
    --dataset math \
    --predictions check_type_question/output/cot_math_GPT_gpt-4o.json

# Answer error-type classification; also save machine-readable metrics
python evaluate.py \
    --task type_answer \
    --dataset gsm8k \
    --predictions check_type_answer/output/cot_gsm8k_GPT_gpt-4o.json \
    --n-bootstrap 5000 \
    --output-json results/type_answer_gpt4o.json
```

Use `--labels PATH` instead of `--dataset` for a custom label file. The older task-specific `evaluation.py` commands and `evaluation_enhanced.py` remain as compatibility wrappers, but they call this same implementation.

Run the protocol tests with:

```bash
python -m unittest discover -s tests -v
```

### Contamination Analysis

`contamination_analysis.py` measures n-gram overlap between MathDebugger and the original seed datasets (GSM8K / MATH) to verify data originality.

```bash
# Compare benchmark questions against original seed data
python contamination_analysis.py \
    --benchmark_dir check_correct_question/data \
    --seed_gsm8k /path/to/original/gsm8k.jsonl \
    --seed_math /path/to/original/math.jsonl \
    --ngram_sizes 5 8 13

# Self-overlap analysis (no seed data needed)
python contamination_analysis.py \
    --benchmark_dir check_correct_question/data
```

The script reports Jaccard similarity, containment scores, and threshold-based contamination counts for each n-gram size.

### Multi-Run Stochasticity Analysis

`run_multi_seed.py` runs inference N times on the same data and reports mean ± std to quantify result variance.

```bash
python run_multi_seed.py \
    --task correct_answer \
    --model gpt-4o \
    --dataset math \
    --n_runs 3 \
    --api_key $OPENAI_API_KEY \
    --base_url $OPENAI_BASE_URL
```

### Prompt Ablation

`prompt_ablation.py` tests 3 prompt variants (zero-shot, 3-shot, rephrased) on a representative model to assess prompt sensitivity.

```bash
python prompt_ablation.py \
    --task correct_answer \
    --model gpt-4o \
    --dataset math \
    --api_key $OPENAI_API_KEY \
    --base_url $OPENAI_BASE_URL
```

### Error-Type IAA (Inter-Annotator Agreement)

`compute_iaa_error_type.py` computes Fleiss' kappa for fine-grained error-type annotations.

```bash
# With dual annotation files:
python compute_iaa_error_type.py \
    --task type_question \
    --annotations_a annotator_a.json \
    --annotations_b annotator_b.json

# Estimate from consensus labels:
python compute_iaa_error_type.py \
    --task type_question \
    --consensus check_type_question/data/gsm8k.json \
    --estimate_from_consensus \
    --agreement_rate 0.85
```

### Error Type × Difficulty Analysis

`analysis_error_type_difficulty.py` cross-tabulates detection performance by error type and difficulty level.

```bash
python analysis_error_type_difficulty.py \
    --task type_question \
    --predictions_gsm8k check_type_question/output/cot_gsm8k_GPT_gpt-4o.json \
    --predictions_math check_type_question/output/cot_math_GPT_gpt-4o.json \
    --model_name GPT-4o
```

### Correction Gain Significance Test

`correction_significance.py` runs bootstrap paired tests for the correction experiments (Table 5).

```bash
# Simulate from paper's Table 5 numbers:
python correction_significance.py --simulate

# With actual correction result files:
python correction_significance.py \
    --baseline_results correction_baseline.json \
    --errortype_results correction_with_type.json
```

### Systematic Error-Type Breakdown by Model

`analysis_model_error_breakdown.py` computes per-model confusion matrices, top misclassification patterns, and a summary ranking table.

```bash
python analysis_model_error_breakdown.py \
    --task type_question \
    --dataset math \
    --predictions_dir check_type_question/output \
    --labels check_type_question/data/math.json
```
