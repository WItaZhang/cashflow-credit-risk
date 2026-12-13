"""Synthetic checks of native margins, routing, schemas and serialization."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit

from shared_residual._margin import (TASKS, train_booster, predict_margin,
                                    MARGIN_ATOL, MARGIN_RTOL)
from shared_residual.model import SharedResidualModel, BASE_PARAMS
from shared_residual.features import FEATURE_COLUMNS


def fixture():
    rng = np.random.default_rng(20261210)
    tasks = np.repeat(TASKS, 24)
    values = np.zeros((len(tasks), 4670))
    values[:, :8] = rng.normal(size=(len(tasks), 8))
    values[0, 2] = np.nan
    X = pd.DataFrame(values, columns=FEATURE_COLUMNS,
                     index=[f"{task}_synthetic_{i}" for i, task in enumerate(tasks)])
    y = np.tile([0, 1], len(tasks) // 2)
    return X, tasks, y


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.tasks, cls.y = fixture()
        cls.model = SharedResidualModel(shared_rounds=4, residual_rounds=3).fit(cls.X, cls.tasks, cls.y)

    def test_exact_study_defaults(self):
        model = SharedResidualModel()
        self.assertEqual((model.shared_rounds, model.residual_rounds), (600, 50))
        self.assertEqual(BASE_PARAMS, dict(objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", nthread=4, seed=20261210, base_score=.5, max_depth=3,
            eta=.03, min_child_weight=10, reg_lambda=20., reg_alpha=1., subsample=.85,
            colsample_bytree=.75))
        for booster in self.model.predictor.task_boosters.values():
            parameters = json.loads(booster.attr("margin_effective_params"))
            self.assertEqual((parameters["eta"], parameters["max_depth"], parameters["min_child_weight"], parameters["subsample"]), (.02, 2, 1, 1.))

    def test_zero_tree_offset_identity_and_one_sigmoid(self):
        offset = np.linspace(-3, 2, len(self.X))
        model = train_booster(self.X, self.tasks, self.y, BASE_PARAMS, 0, base_margin=offset)
        np.testing.assert_array_equal(predict_margin(model, self.X, self.tasks, base_margin=offset), offset.astype(np.float32))
        components = self.model.predict_components(self.X, self.tasks)
        np.testing.assert_allclose(components["total_raw"], components["shared_raw"] + components["correction_delta"], atol=MARGIN_ATOL, rtol=MARGIN_RTOL)
        np.testing.assert_array_equal(self.model.predict(self.X, self.tasks), expit(components["total_raw"]))
        with self.assertRaises(ValueError):
            predict_margin(model, self.X, self.tasks)

    def test_serialization_and_hash_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "model"
            self.model.save(directory)
            restored = SharedResidualModel.load(directory)
            np.testing.assert_array_equal(self.model.predict(self.X, self.tasks), restored.predict(self.X, self.tasks))
            with self.assertRaises(FileExistsError):
                self.model.save(directory)
            with (directory / "C01.ubj").open("ab") as handle:
                handle.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                SharedResidualModel.load(directory)

    def test_prediction_is_label_free_and_batch_invariant(self):
        prediction = self.model.predict(self.X, self.tasks)
        with patch("shared_residual.model.train_booster", side_effect=AssertionError("predict must not fit")):
            order = np.arange(len(self.X))[::-1]
            np.testing.assert_array_equal(self.model.predict(self.X.iloc[order], self.tasks[order]), prediction[order])
            for task in TASKS:
                mask = self.tasks == task
                np.testing.assert_array_equal(self.model.predict(self.X.iloc[mask], self.tasks[mask]), prediction[mask])
            self.assertEqual(self.model.predict(self.X.iloc[:0], self.tasks[:0]).shape, (0,))

    def test_invalid_inputs_rejected(self):
        for frame in [self.X.iloc[:, ::-1], self.X.iloc[:, :-1], self.X.rename(columns={self.X.columns[0]: "FPF_TARGET"})]:
            with self.assertRaises(ValueError):
                self.model.predict(frame, self.tasks)
        tasks = self.tasks.copy()
        tasks[0] = "C99"
        with self.assertRaises(ValueError):
            self.model.predict(self.X, tasks)
        with self.assertRaises(ValueError):
            SharedResidualModel().fit(self.X.iloc[:24], self.tasks[:24], self.y[:24])
        with self.assertRaises(ValueError):
            SharedResidualModel(shared_rounds=True)
        with self.assertRaisesRegex(ValueError, "packaged"):
            SharedResidualModel().fit(self.X.rename(columns={self.X.columns[0]: "total_balance"}), self.tasks, self.y)
        frame = self.X.copy()
        frame.iloc[0, 0] = np.finfo(np.float64).max
        with self.assertRaisesRegex(ValueError, "float32"):
            self.model.predict(frame, self.tasks)


if __name__ == "__main__":
    unittest.main()
