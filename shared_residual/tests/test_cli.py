"""Synthetic CLI, provenance rejection and fold-boundary checks."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from shared_residual.__main__ import main, _cross_validate, _synthetic_frames
from shared_residual.data import (verify_development, read_prediction_consumers,
    validate_features, save_features, load_features)
from shared_residual.features import build_feature_frame
from shared_residual.metrics import metrics
from shared_residual.model import SharedResidualModel


class CLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.consumers, cls.transactions = _synthetic_frames()
        cls.unlabeled = cls.consumers[["masked_consumer_id", "task", "evaluation_date"]]
        cls.features = build_feature_frame(cls.unlabeled, cls.transactions)

    def test_development_mismatch_rejected_before_parquet_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary).resolve()
            with patch("shared_residual.data.pd.read_parquet", side_effect=AssertionError("must verify first")):
                with self.assertRaisesRegex(ValueError, "file set"):
                    verify_development(temporary)

    def test_feature_cache_provenance_content_and_row_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary).resolve() / "features"
            provenance = {"synthetic": True}
            save_features(directory, self.features, self.consumers, provenance)
            pd.testing.assert_frame_equal(load_features(directory, self.consumers, provenance), self.features)
            with self.assertRaisesRegex(ValueError, "provenance"):
                load_features(directory, self.consumers, {"different": True})
            with self.assertRaisesRegex(ValueError, "identity and order"):
                validate_features(self.features.iloc[::-1], self.consumers)
            with (directory / "features.parquet").open("ab") as handle:
                handle.write(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_features(directory, self.consumers, provenance)

    def test_prediction_rejects_labels_before_parsing_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary).resolve() / "consumers.parquet"
            self.consumers.to_parquet(path, index=False)
            with patch("shared_residual.data.pd.read_parquet", side_effect=AssertionError("no label parsing")):
                with self.assertRaisesRegex(ValueError, "unlabeled"):
                    read_prediction_consumers(path)

    def test_fixed_fold_training_isolation_and_equal_task_metric(self):
        calls = []
        real_fit = SharedResidualModel.fit
        def record_fit(model, X, tasks, y):
            calls.append(set(X.index))
            return real_fit(model, X, tasks, y)
        with tempfile.TemporaryDirectory() as temporary, patch.object(SharedResidualModel, "fit", record_fit):
            result = _cross_validate(self.consumers, self.features, Path(temporary), "shared_xgb", shared_rounds=1)
            self.assertEqual(len(calls), 5)
            for fold, seen in enumerate(calls):
                expected = set(self.consumers.loc[self.consumers.cv_fold != fold, "masked_consumer_id"])
                self.assertEqual(seen, expected)
            self.assertEqual(len(result["fold_task_metrics"]), 15)
            self.assertAlmostEqual(result["primary_macro_auc"], np.mean([cell["auc"] for cell in result["fold_task_metrics"]]))
            invalid = self.consumers.copy()
            invalid.loc[(invalid.cv_fold == 0) & (invalid.task == "C01"), "FPF_TARGET"] = 0
            with self.assertRaises(ValueError):
                metrics(invalid, np.full(len(invalid), .5))

    def test_synthetic_cli_demo_then_unlabeled_predict(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            temporary = Path(temporary).resolve()
            demo = temporary / "demo"
            self.assertEqual(main(["demo", "--output", str(demo)]), 0)
            self.assertTrue(json.loads((demo / "demo.json").read_text())["competition_records_read"] is False)
            with self.assertRaisesRegex(ValueError, "already exists"):
                main(["demo", "--output", str(demo)])
            inputs = temporary / "inputs"
            inputs.mkdir()
            self.unlabeled.to_parquet(inputs / "consumers.parquet", index=False)
            self.transactions.to_parquet(inputs / "transactions.parquet", index=False)
            output = temporary / "predictions"
            self.assertEqual(main(["predict", "--model", str(demo / "model"),
                "--consumers", str(inputs / "consumers.parquet"),
                "--transactions", str(inputs / "transactions.parquet"), "--output", str(output)]), 0)
            with self.assertRaisesRegex(ValueError, "outside input"):
                main(["predict", "--model", str(demo / "model"),
                    "--consumers", str(inputs / "consumers.parquet"),
                    "--transactions", str(inputs / "transactions.parquet"), "--output", str(inputs / "new_output")])
            prediction = pd.read_parquet(output / "predictions.parquet")
            self.assertEqual(prediction.masked_consumer_id.tolist(), self.unlabeled.masked_consumer_id.tolist())
            self.assertTrue(prediction.risk_score.between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
