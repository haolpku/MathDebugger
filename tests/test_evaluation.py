import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from evaluation.cli import main
from evaluation.core import evaluate_records, order_predictions


class EvaluationProtocolTest(unittest.TestCase):
    def test_unparseable_type_prediction_is_always_wrong(self):
        labels = [
            {"type": "expression_error"},
            {"type": "lack_of_conditions"},
            {"type": "contradictions"},
            {"type": "unrealistic"},
        ]
        predictions = [
            {"result": "Other"},
            {"result": "lack_of_conditions"},
            {"result": "contradictions"},
            {"result": "unrealistic"},
        ]
        results = evaluate_records(
            "type_question", labels, predictions, n_bootstrap=0
        )
        self.assertEqual(results["unparseable"], 1)
        self.assertEqual(results["accuracy"], 0.75)
        self.assertEqual(results["macro_f1"], 0.75)
        self.assertEqual(results["confusion_matrix"][0][-1], 1)

    def test_unparseable_binary_prediction_is_not_treated_as_incorrect(self):
        labels = [{"type": "contradictions"}, {"type": "correct"}]
        predictions = [{"result": "Other"}, {"result": "correct"}]
        results = evaluate_records(
            "correct_question", labels, predictions, n_bootstrap=0
        )
        self.assertEqual(results["accuracy"], 0.5)
        self.assertEqual(results["f1_error"], 0.0)
        self.assertEqual(results["f1_no_error"], 1.0)

    def test_one_based_prediction_ids_restore_dataset_order(self):
        labels = [{"type": "correct"}, {"type": "contradictions"}]
        predictions = [
            {"id": 2, "result": "incorrect"},
            {"id": 1, "result": "correct"},
        ]
        results = evaluate_records(
            "correct_question", labels, predictions, n_bootstrap=0
        )
        self.assertEqual(results["accuracy"], 1.0)

    def test_duplicate_prediction_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            order_predictions([{"id": 1}, {"id": 1}])

    def test_length_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            evaluate_records(
                "correct_question",
                [{"type": "correct"}],
                [],
                n_bootstrap=0,
            )

    def test_cli_writes_machine_readable_results(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            labels_path = directory / "labels.json"
            predictions_path = directory / "predictions.json"
            output_path = directory / "metrics.json"
            labels_path.write_text(
                json.dumps([{"type": "correct"}, {"type": "contradictions"}]),
                encoding="utf-8",
            )
            predictions_path.write_text(
                json.dumps([{"id": 1, "result": "correct"}, {"id": 2, "result": "Other"}]),
                encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                exit_code = main([
                    "--task", "correct_question",
                    "--labels", str(labels_path),
                    "--predictions", str(predictions_path),
                    "--n-bootstrap", "0",
                    "--output-json", str(output_path),
                ])
            results = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(exit_code, 0)
            self.assertEqual(results["unparseable"], 1)
            self.assertEqual(results["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
