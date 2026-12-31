import io
import unittest
from contextlib import redirect_stdout

from analysis_model_error_breakdown import analyze_single_model
from evaluation.core import evaluate_records


class ModelErrorBreakdownTest(unittest.TestCase):
    def check_official_metrics(self, task, labels, predictions):
        official = evaluate_records(task, labels, predictions, n_bootstrap=0)
        with redirect_stdout(io.StringIO()) as stdout:
            breakdown = analyze_single_model("test", labels, predictions, task)
        self.assertEqual(breakdown["accuracy"], official["accuracy"])
        self.assertEqual(
            breakdown["f1"], official.get("f1_no_error", official["macro_f1"])
        )
        return breakdown, stdout.getvalue()

    def test_unparseable_binary_predictions_are_never_correct(self):
        labels = [{"type": "contradictions"}, {"type": "correct"}]
        predictions = [{"result": "Other"}, {"result": "Other"}]
        result, output = self.check_official_metrics("correct_question", labels, predictions)
        self.assertEqual(result["accuracy"], 0.0)
        self.assertIn("Other/unparsed: 2 (always incorrect)", output)
        self.assertIn("incorrect → Other: 1", output)
        self.assertIn("correct → Other: 1", output)

    def test_unparseable_type_predictions_are_never_randomly_correct(self):
        labels = [{"type": name} for name in (
            "expression_error", "lack_of_conditions", "contradictions", "unrealistic"
        )] * 25
        predictions = [{"result": "Other"} for _ in labels]
        result, output = self.check_official_metrics("type_question", labels, predictions)
        self.assertEqual(result["accuracy"], 0.0)
        self.assertEqual(result["f1"], 0.0)
        self.assertIn("expression_error → Other: 25", output)

    def test_prediction_ids_restore_dataset_order(self):
        labels = [{"type": "correct"}, {"type": "contradictions"}]
        predictions = [
            {"id": 2, "result": "incorrect"},
            {"id": 1, "result": "correct"},
        ]
        result, _ = self.check_official_metrics("correct_question", labels, predictions)
        self.assertEqual(result["accuracy"], 1.0)

    def test_incomplete_or_duplicate_predictions_are_rejected(self):
        labels = [{"type": "correct"}, {"type": "contradictions"}]
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            analyze_single_model("test", labels, [{"result": "correct"}], "correct_question")
        with self.assertRaisesRegex(ValueError, "unique"):
            analyze_single_model("test", labels, [
                {"id": 1, "result": "correct"}, {"id": 1, "result": "incorrect"},
            ], "correct_question")


if __name__ == "__main__":
    unittest.main()
