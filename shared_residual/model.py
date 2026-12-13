"""Fresh native XGBoost shared training followed by task-specific corrections.

Only the shared baseline and two 50-tree task-residual configurations are
exported. This is not a replay runner for the original ten-way development
study. Training offsets are shared-model in-sample raw logits; validation
offsets must come from that fold's training-only shared model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from ._margin import TASKS, MarginPredictor, train_booster, predict_margin

SEED = 20261210
VARIANTS = ("task_d2_r50_mc1", "task_d2_r50_mc10", "shared_xgb")
BASE_PARAMS = dict(objective="binary:logistic", eval_metric="logloss",
                   tree_method="hist", nthread=4, seed=SEED, base_score=.5,
                   max_depth=3, eta=.03, min_child_weight=10,
                   reg_lambda=20., reg_alpha=1., subsample=.85,
                   colsample_bytree=.75)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")


def _rounds(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError("Boosting rounds must be nonnegative integers")
    return int(value)


def _frozen_schema(columns):
    expected = json.loads((Path(__file__).resolve().parent / "feature_schema.json").read_text())["columns"]
    if list(columns) != expected:
        raise ValueError("Model requires the exact packaged 4670-column feature schema/order")


class SharedResidualModel:
    """Train/predict/save a shared Booster and optional three task correctors.

    Defaults are the frozen study parameters. Round overrides are provided for
    synthetic engineering checks; changing them defines a different experiment.
    No validation labels, early stopping, calibration, or fitting during predict.
    """

    def __init__(self, variant="task_d2_r50_mc1", *, shared_rounds=600, residual_rounds=50):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        self.shared_rounds = _rounds(shared_rounds)
        self.residual_rounds = _rounds(residual_rounds)
        self.predictor = None

    def fit(self, X, tasks, y):
        """Fit on the supplied training consumers only; caller owns fold isolation."""
        tasks = np.asarray(tasks)
        labels = np.asarray(y)
        if not isinstance(X, pd.DataFrame) or tasks.shape != (len(X),) or labels.shape != (len(X),):
            raise ValueError("X, tasks and y must have aligned rows")
        _frozen_schema(X.columns)
        if X.index.has_duplicates or X.index.isna().any():
            raise ValueError("X must have unique non-null consumer row keys")
        if set(tasks) != set(TASKS):
            raise ValueError("Training requires all three tasks")
        for task in TASKS:
            if set(labels[tasks == task]) != {0, 1}:
                raise ValueError(f"Both binary classes are required for {task}")
        shared = train_booster(X, tasks, labels, BASE_PARAMS, self.shared_rounds, shared=True)
        corrections = {}
        residual_params = None
        if self.variant != "shared_xgb":
            offsets = predict_margin(shared, X, tasks, shared=True)
            residual_params = dict(BASE_PARAMS, eta=.02, subsample=1., max_depth=2,
                                   min_child_weight=1 if self.variant.endswith("mc1") else 10)
            for task in TASKS:
                mask = tasks == task
                corrections[task] = train_booster(
                    X.iloc[mask], tasks[mask], labels[mask], residual_params,
                    self.residual_rounds, base_margin=offsets[mask])
        self.predictor = MarginPredictor(shared, corrections, list(X.columns),
                                        BASE_PARAMS, residual_params)
        return self

    def _fitted(self):
        if self.predictor is None:
            raise RuntimeError("Model has not been fitted or loaded")
        return self.predictor

    def predict(self, X, tasks):
        """Return binary logistic scores; no labels or fitting are accepted."""
        return self._fitted().predict(X, tasks)

    def predict_components(self, X, tasks):
        return self._fitted().predict_components(X, tasks)

    def save(self, directory):
        """Write native UBJ models and JSON metadata to a new directory."""
        predictor = self._fitted()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        boosters = {"shared.ubj": predictor.shared_booster}
        boosters.update({f"{task}.ubj": booster for task, booster in predictor.task_boosters.items()})
        for name, booster in boosters.items():
            booster.save_model(directory / name)
        write_json(directory / "model.json", {
            "format": "shared_residual_native_v1", "variant": self.variant,
            "shared_rounds": self.shared_rounds, "residual_rounds": self.residual_rounds,
            "columns": predictor.columns, "tasks": list(TASKS),
            "shared_params": predictor.shared_params, "task_params": predictor.task_params,
            "offset": "in-sample shared raw logit on the supplied training rows",
            "prediction": "native total raw margin with base_margin once, then one sigmoid",
            "xgboost_version": xgb.__version__,
            "files": {name: sha256(directory / name) for name in boosters},
        })

    @classmethod
    def load(cls, directory):
        """Read only native XGBoost/JSON artifacts, verifying each model hash."""
        directory = Path(directory)
        record = json.loads((directory / "model.json").read_text())
        if record.get("format") != "shared_residual_native_v1" or record.get("tasks") != list(TASKS):
            raise ValueError("Unsupported model format or task schema")
        _frozen_schema(record["columns"])
        model = cls(record["variant"], shared_rounds=record["shared_rounds"],
                    residual_rounds=record["residual_rounds"])
        expected = {"shared.ubj"}
        if model.variant != "shared_xgb":
            expected.update(f"{task}.ubj" for task in TASKS)
        if set(record["files"]) != expected:
            raise ValueError("Model file list does not match its variant")
        boosters = {}
        for name in sorted(expected):
            path = directory / name
            if path.is_symlink() or not path.is_file() or sha256(path) != record["files"][name]:
                raise ValueError(f"Model checksum mismatch: {name}")
            booster = xgb.Booster()
            booster.load_model(path)
            boosters[name] = booster
        model.predictor = MarginPredictor(
            boosters["shared.ubj"], {task: boosters[f"{task}.ubj"] for task in TASKS
                                    if f"{task}.ubj" in boosters},
            record["columns"], record["shared_params"], record["task_params"])
        return model
