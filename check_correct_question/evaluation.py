"""Compatibility wrapper for question-correctness evaluation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.cli import legacy_main


if __name__ == "__main__":
    raise SystemExit(legacy_main(
        "correct_question",
        "check_correct_question/data/math.json",
        "check_correct_question/output/cot_math_GPT_deepseek-reasoner.json",
    ))
