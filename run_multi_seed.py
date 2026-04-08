"""
Multi-run inference wrapper for stochasticity analysis (R3-W1).

Runs the same API inference N times with different random seeds (temperatures)
and aggregates results to report mean ± std across runs.

Usage:
  python run_multi_seed.py \
    --task correct_answer \
    --model gpt-4o \
    --dataset math \
    --n_runs 3 \
    --api_key <key> \
    --base_url <url>
"""

import json
import argparse
import os
import numpy as np
from openai import OpenAI
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score


TASK_CONFIG = {
    "correct_question": {
        "data_dir": "check_correct_question/data",
        "output_dir": "check_correct_question/output",
        "question_key": "output",
        "has_answer": False,
        "system_prompt": "You are an intelligent chatbot designed for evaluating math questions.",
        "prompt_template": (
            "I want you to evaluate the following math question:\n"
            "Question: {question}\n"
            "Please determine if the question is correct or not. "
            "Answer Step By Step, and finally answer 'Correct' or 'Incorrect'.\n"
        ),
        "parse_fn": "binary",
    },
    "correct_answer": {
        "data_dir": "check_correct_answer/data",
        "output_dir": "check_correct_answer/output",
        "question_key": "question",
        "has_answer": True,
        "system_prompt": "You are an intelligent chatbot designed for evaluating math questions and answers.",
        "prompt_template": (
            "I want you to evaluate the following math question and answer:\n"
            "Question: {question}\n"
            "Answer: {answer}\n"
            "Please determine if the answer is correct or not. "
            "Answer Step By Step, and finally answer 'Correct' or 'Incorrect'.\n"
        ),
        "parse_fn": "binary",
    },
    "type_question": {
        "data_dir": "check_type_question/data",
        "output_dir": "check_type_question/output",
        "question_key": "output",
        "has_answer": False,
        "system_prompt": "You are an intelligent chatbot designed for evaluating math questions.",
        "prompt_template": (
            "I want you to evaluate the following math question:\n"
            "Question: {question}\n"
            "you need to determine the type of error in the question. "
            "The question is incorrect, and your task is to classify the type of error.\n\n"
            'Return one of the following error types:\n'
            '"expression_error": Contains pronouns or expressions that are unclear or ambiguous.\n'
            '"lack_of_conditions": Missing necessary charts, diagrams, or key conditions.\n'
            '"contradictions": Contains contradictory conditions; the solution does not exist.\n'
            '"unrealistic": Results not feasible in real world; violates common sense.\n\n'
            "Answer Step By Step, and finally return only one of these error types.\n"
        ),
        "parse_fn": "type_question",
    },
    "type_answer": {
        "data_dir": "check_type_answer/data",
        "output_dir": "check_type_answer/output",
        "question_key": "question",
        "has_answer": True,
        "system_prompt": "You are an intelligent chatbot designed for evaluating math questions and answers.",
        "prompt_template": (
            "I want you to evaluate the following math question and answer:\n"
            "Question: {question}\n"
            "Answer: {answer}\n"
            "you need to determine the type of error in the answer. "
            "The answer is incorrect, and your task is to classify the type of error.\n\n"
            'Return one of the following error types:\n'
            '"logic error": Errors in problem-solving methods and mathematical logic.\n'
            '"computing error": Calculation errors, mistakes in program steps.\n'
            '"expression error": Language expression errors, unclear expression, grammatical issues.\n\n'
            "Answer Step By Step, and finally return only one of these error types.\n"
        ),
        "parse_fn": "type_answer",
    },
}


def parse_binary(text):
    last_incorrect = text.rfind("Incorrect")
    last_correct = text.rfind("Correct")
    return "correct" if last_incorrect < last_correct else "incorrect"


def parse_type_question(text):
    positions = {
        "expression_error": text.rfind("expression_error"),
        "lack_of_conditions": text.rfind("lack_of_conditions"),
        "contradictions": text.rfind("contradictions"),
        "unrealistic": text.rfind("unrealistic"),
    }
    valid = {k: v for k, v in positions.items() if v != -1}
    if not valid:
        return "Other"
    return max(valid, key=valid.get)


def parse_type_answer(text):
    positions = {
        "logic error": text.rfind("logic error"),
        "computing error": text.rfind("computing error"),
        "expression error": text.rfind("expression error"),
    }
    valid = {k: v for k, v in positions.items() if v != -1}
    if not valid:
        return "Other"
    return max(valid, key=valid.get)


PARSERS = {
    "binary": parse_binary,
    "type_question": parse_type_question,
    "type_answer": parse_type_answer,
}


def get_labels(task, label_data):
    if task == "correct_question":
        mapping = {"correct": 1, "expression_error": 0, "lack_of_conditions": 0,
                    "contradictions": 0, "unrealistic": 0}
        return [mapping[d["type"]] for d in label_data]
    elif task == "correct_answer":
        mapping = {"no error": 1, "not obvious error": 0, "obvious error": 0}
        return [mapping[d["extent"]] for d in label_data]
    elif task == "type_question":
        mapping = {"expression_error": 0, "lack_of_conditions": 1, "contradictions": 2, "unrealistic": 3}
        return [mapping[d["type"]] for d in label_data if d["type"] in mapping]
    elif task == "type_answer":
        mapping = {"logic error": 0, "computing error": 1, "expression error": 2}
        return [mapping[d["type"]] for d in label_data if d["type"] in mapping]


def get_pred_labels(task, predictions):
    if task == "correct_question" or task == "correct_answer":
        mapping = {"correct": 1, "incorrect": 0}
        return [mapping.get(p, 0) for p in predictions]
    elif task == "type_question":
        mapping = {"expression_error": 0, "lack_of_conditions": 1, "contradictions": 2, "unrealistic": 3}
        rng = np.random.RandomState(42)
        return [mapping[p] if p in mapping else rng.choice(list(mapping.values())) for p in predictions]
    elif task == "type_answer":
        mapping = {"logic error": 0, "computing error": 1, "expression error": 2}
        rng = np.random.RandomState(42)
        return [mapping[p] if p in mapping else rng.choice(list(mapping.values())) for p in predictions]


def run_single(client, model, data, config, temperature=1.0):
    parse = PARSERS[config["parse_fn"]]
    results = []
    for entry in tqdm(data, desc=f"  temp={temperature:.2f}"):
        question = entry.get(config["question_key"], "")
        answer = entry.get("answer", "") if config["has_answer"] else ""
        prompt = config["prompt_template"].format(question=question, answer=answer)

        retry = 0
        while retry < 5:
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": config["system_prompt"]},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temperature,
                    max_tokens=4000,
                )
                text = response.choices[0].message.content
                results.append(parse(text))
                break
            except Exception as e:
                print(f"    Retry {retry}: {e}")
                retry += 1
        if retry >= 5:
            results.append("Other")
    return results


def main():
    parser = argparse.ArgumentParser(description="Multi-run inference for stochasticity analysis")
    parser.add_argument("--task", required=True, choices=list(TASK_CONFIG.keys()))
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True, choices=["gsm8k", "math"])
    parser.add_argument("--n_runs", type=int, default=3)
    parser.add_argument("--api_key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--base_url", default=os.environ.get("OPENAI_BASE_URL", ""))
    args = parser.parse_args()

    config = TASK_CONFIG[args.task]
    data_path = f"{config['data_dir']}/{args.dataset}.json"
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    client = OpenAI(api_key=args.api_key, base_url=args.base_url if args.base_url else None)
    labels = get_labels(args.task, data)

    all_accs, all_f1s = [], []

    for run_idx in range(args.n_runs):
        print(f"\n=== Run {run_idx + 1}/{args.n_runs} ===")
        predictions = run_single(client, args.model, data, config, temperature=1.0)
        pred_labels = get_pred_labels(args.task, predictions)

        n = min(len(labels), len(pred_labels))
        acc = accuracy_score(labels[:n], pred_labels[:n])
        if args.task.startswith("type"):
            f1 = f1_score(labels[:n], pred_labels[:n], average="macro", zero_division=0)
        else:
            f1 = f1_score(labels[:n], pred_labels[:n], zero_division=0)

        all_accs.append(acc)
        all_f1s.append(f1)
        print(f"  Accuracy: {acc:.4f}, F1: {f1:.4f}")

        out_path = f"{config['output_dir']}/multirun_{args.model}_{args.dataset}_run{run_idx}.json"
        os.makedirs(config['output_dir'], exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump([{"result": p} for p in predictions], f, ensure_ascii=False, indent=2)

    print(f"\n=== Summary ({args.n_runs} runs) ===")
    print(f"  Accuracy: {np.mean(all_accs):.4f} ± {np.std(all_accs):.4f}")
    print(f"  F1:       {np.mean(all_f1s):.4f} ± {np.std(all_f1s):.4f}")


if __name__ == "__main__":
    main()
