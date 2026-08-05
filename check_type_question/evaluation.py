"""Compatibility wrapper for question-error-type evaluation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.cli import legacy_main


if __name__ == "__main__":
    raise SystemExit(legacy_main(
        "type_question",
        "check_type_question/data/math.json",
        "check_type_question/output/cot_math_GPT_o1-preview.json",
    ))
