"""Backward-compatible alias for the official evaluator.

Prefer ``python evaluate.py`` for new usage.
"""

from evaluation.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
