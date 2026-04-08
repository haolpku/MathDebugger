"""
Prompt ablation study (R4-W5).

Tests 3 prompt variants on a representative model to assess sensitivity:
  1. zero-shot: original prompt (no examples)
  2. few-shot:  3 in-context examples prepended
  3. rephrased: semantically equivalent but differently worded prompt

Usage:
  python prompt_ablation.py \
    --task correct_answer \
    --model gpt-4o \
    --dataset math \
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


# ── Prompt variants for each task ──────────────────────────────────────────

PROMPTS = {
    "correct_answer": {
        "system": "You are an intelligent chatbot designed for evaluating math questions and answers.",
        "zero_shot": (
            "I want you to evaluate the following math question and answer:\n"
            "Question: {question}\n"
            "Answer: {answer}\n"
            "Please determine if the answer is correct or not. "
            "Answer Step By Step, and finally answer 'Correct' or 'Incorrect'.\n"
        ),
        "few_shot": (
            "Below are examples of evaluating math answers:\n\n"
            "Example 1:\n"
            "Question: What is 2+3?\n"
            "Answer: 2+3=6.\n"
            "Evaluation: The addition is wrong. 2+3=5, not 6. Incorrect.\n\n"
            "Example 2:\n"
            "Question: Solve x+1=3.\n"
            "Answer: x=2.\n"
            "Evaluation: Subtracting 1 from both sides gives x=2. Correct.\n\n"
            "Example 3:\n"
            "Question: What is the area of a circle with radius 3?\n"
            "Answer: A=pi*3^2=9pi.\n"
            "Evaluation: Using A=pi*r^2, A=9pi. Correct.\n\n"
            "Now evaluate:\n"
            "Question: {question}\n"
            "Answer: {answer}\n"
            "Answer Step By Step, and finally answer 'Correct' or 'Incorrect'.\n"
        ),
        "rephrased": (
            "You are given a math problem and its proposed solution below. "
            "Your job is to verify whether the solution is mathematically valid.\n\n"
            "Problem: {question}\n"
            "Proposed Solution: {answer}\n\n"
            "Think through the solution step by step. "
            "At the end, state your verdict: 'Correct' if the solution is valid, "
            "or 'Incorrect' if it contains any error.\n"
        ),
    },
    "correct_question": {
        "system": "You are an intelligent chatbot designed for evaluating math questions.",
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
            "Question: What is the sum of angles in a triangle?\n"
            "Evaluation: Well-defined geometry question. Correct.\n\n"
            "Example 3:\n"
            "Question: A rectangle has area 20 and perimeter 18. If its length is both 5 and 10, find width.\n"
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
    },
    "type_question": {
        "system": "You are an intelligent chatbot designed for evaluating math questions.",
        "zero_shot": (
            "I want you to evaluate the following math question:\n"
            "Question: {question}\n"
            "The question is incorrect. Classify the type of error.\n\n"
            "Return one of: \"expression_error\", \"lack_of_conditions\", "
            "\"contradictions\", \"unrealistic\".\n"
            "Answer Step By Step, and finally return only one error type.\n"
        ),
        "few_shot": (
            "Below are examples of classifying errors in math questions:\n\n"
            "Example 1:\n"
            "Question: A class has 30.5 students divided into groups of 5.\n"
            "Error type: unrealistic\n\n"
            "Example 2:\n"
            "Question: Find x if x > 5 and x < 3.\n"
            "Error type: contradictions\n\n"
            "Example 3:\n"
            "Question: Based on the diagram below, find the area.\n"
            "Error type: lack_of_conditions\n\n"
            "Now classify:\n"
            "Question: {question}\n"
            "Return one of: \"expression_error\", \"lack_of_conditions\", "
            "\"contradictions\", \"unrealistic\".\n"
        ),
        "rephrased": (
            "The following math question contains an error. "
            "Identify which category the error belongs to.\n\n"
            "Question: {question}\n\n"
            "Categories:\n"
            "- expression_error: unclear/ambiguous wording, grammatical issues\n"
            "- lack_of_conditions: missing information needed to solve\n"
            "- contradictions: conflicting conditions making it unsolvable\n"
            "- unrealistic: real-world impossibility (e.g., fractional people)\n\n"
            "Reason step by step, then state exactly one category.\n"
        ),
    },
    "type_answer": {
        "system": "You are an intelligent chatbot designed for evaluating math questions and answers.",
        "zero_shot": (
            "I want you to evaluate the following math question and answer:\n"
            "Question: {question}\n"
            "Answer: {answer}\n"
            "The answer is incorrect. Classify the type of error.\n\n"
            "Return one of: \"logic error\", \"computing error\", \"expression error\".\n"
            "Answer Step By Step, and finally return only one error type.\n"
        ),
        "few_shot": (
            "Below are examples of classifying errors in math answers:\n\n"
            "Example 1:\n"
            "Question: What is 15*12?\n"
            "Answer: 15*12 = 170.\n"
            "Error type: computing error\n\n"
            "Example 2:\n"
            "Question: Find area of triangle with base 6, height 4.\n"
            "Answer: A = base * height = 24.\n"
            "Error type: logic error\n\n"
            "Example 3:\n"
            "Question: Solve 2x=10.\n"
            "Answer: x=5. Therefore the total is.\n"
            "Error type: expression error\n\n"
            "Now classify:\n"
            "Question: {question}\n"
            "Answer: {answer}\n"
            "Return one of: \"logic error\", \"computing error\", \"expression error\".\n"
        ),
        "rephrased": (
            "The solution below contains an error. Determine what kind of mistake was made.\n\n"
            "Problem: {question}\n"
            "Solution: {answer}\n\n"
            "Error categories:\n"
            "- logic error: wrong method, flawed reasoning strategy\n"
            "- computing error: arithmetic or calculation mistake\n"
            "- expression error: unclear/incomplete writing, not a math mistake\n\n"
            "Analyze step by step, then state exactly one error category.\n"
        ),
    },
}


def parse_binary(text):
    return "correct" if text.rfind("Incorrect") < text.rfind("Correct") else "incorrect"


def parse_type_question(text):
    positions = {k: text.rfind(k) for k in
                 ["expression_error", "lack_of_conditions", "contradictions", "unrealistic"]}
    valid = {k: v for k, v in positions.items() if v != -1}
    return max(valid, key=valid.get) if valid else "Other"


def parse_type_answer(text):
    positions = {k: text.rfind(k) for k in ["logic error", "computing error", "expression error"]}
    valid = {k: v for k, v in positions.items() if v != -1}
    return max(valid, key=valid.get) if valid else "Other"


PARSE_FNS = {
    "correct_answer": parse_binary,
    "correct_question": parse_binary,
    "type_question": parse_type_question,
    "type_answer": parse_type_answer,
}


def get_labels(task, data):
    if task == "correct_question":
        m = {"correct": 1, "expression_error": 0, "lack_of_conditions": 0,
             "contradictions": 0, "unrealistic": 0}
        return [m[d["type"]] for d in data]
    elif task == "correct_answer":
        m = {"no error": 1, "not obvious error": 0, "obvious error": 0}
        return [m[d["extent"]] for d in data]
    elif task == "type_question":
        m = {"expression_error": 0, "lack_of_conditions": 1, "contradictions": 2, "unrealistic": 3}
        return [m[d["type"]] for d in data if d["type"] in m]
    elif task == "type_answer":
        m = {"logic error": 0, "computing error": 1, "expression error": 2}
        return [m[d["type"]] for d in data if d["type"] in m]


def preds_to_labels(task, preds):
    if task in ("correct_answer", "correct_question"):
        return [1 if p == "correct" else 0 for p in preds]
    elif task == "type_question":
        m = {"expression_error": 0, "lack_of_conditions": 1, "contradictions": 2, "unrealistic": 3}
        rng = np.random.RandomState(42)
        return [m[p] if p in m else rng.choice(list(m.values())) for p in preds]
    elif task == "type_answer":
        m = {"logic error": 0, "computing error": 1, "expression error": 2}
        rng = np.random.RandomState(42)
        return [m[p] if p in m else rng.choice(list(m.values())) for p in preds]


def run_variant(client, model, data, task, variant_name, prompt_template, system_prompt):
    parse = PARSE_FNS[task]
    q_key = "output" if "question" in task and "answer" not in task else "question"
    has_answer = "answer" in task

    results = []
    for entry in tqdm(data, desc=f"  [{variant_name}]"):
        question = entry.get(q_key, "")
        answer = entry.get("answer", "") if has_answer else ""
        prompt = prompt_template.format(question=question, answer=answer)

        retry = 0
        while retry < 5:
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=1, max_tokens=4000,
                )
                results.append(parse(resp.choices[0].message.content))
                break
            except Exception as e:
                retry += 1
                if retry >= 5:
                    results.append("Other")
    return results


def main():
    parser = argparse.ArgumentParser(description="Prompt ablation study")
    parser.add_argument("--task", required=True, choices=list(PROMPTS.keys()))
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True, choices=["gsm8k", "math"])
    parser.add_argument("--api_key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--base_url", default=os.environ.get("OPENAI_BASE_URL", ""))
    args = parser.parse_args()

    task_dirs = {
        "correct_question": "check_correct_question",
        "correct_answer": "check_correct_answer",
        "type_question": "check_type_question",
        "type_answer": "check_type_answer",
    }
    data_path = f"{task_dirs[args.task]}/data/{args.dataset}.json"
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    client = OpenAI(api_key=args.api_key, base_url=args.base_url if args.base_url else None)
    labels = get_labels(args.task, data)
    prompts_cfg = PROMPTS[args.task]

    print(f"\n{'='*60}")
    print(f"Prompt Ablation: task={args.task}, model={args.model}, dataset={args.dataset}")
    print(f"{'='*60}")

    for variant in ["zero_shot", "few_shot", "rephrased"]:
        print(f"\n--- Variant: {variant} ---")
        preds = run_variant(
            client, args.model, data, args.task,
            variant, prompts_cfg[variant], prompts_cfg["system"]
        )
        pred_labels = preds_to_labels(args.task, preds)
        n = min(len(labels), len(pred_labels))

        acc = accuracy_score(labels[:n], pred_labels[:n])
        if args.task.startswith("type"):
            f1 = f1_score(labels[:n], pred_labels[:n], average="macro", zero_division=0)
            print(f"  Accuracy: {acc:.4f}, Macro-F1: {f1:.4f}")
        else:
            f1 = f1_score(labels[:n], pred_labels[:n], zero_division=0)
            print(f"  Accuracy: {acc:.4f}, F1: {f1:.4f}")


if __name__ == "__main__":
    main()
