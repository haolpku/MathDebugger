"""Compatibility wrapper for answer-error-type evaluation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.cli import legacy_main


if __name__ == "__main__":
    raise SystemExit(legacy_main(
        "type_answer",
        "check_type_answer/data/gsm8k.json",
        "check_type_answer/output/cot_gsm8k_GPT_deepseek-reasoner.json",
    ))
