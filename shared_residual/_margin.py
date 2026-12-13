"""Native XGBoost binary raw-margin helpers and immutable shared corrections.

base_margin always means a raw log-odds margin, never a probability. Native
XGBoost output_margin predictions already include the supplied margin.
"""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit
import xgboost as xgb

TASKS = ("C01", "C02", "C03")
FEATURE_COUNT = 4670
TASK_COLUMNS = tuple("__margin_task_" + task for task in TASKS)
FORBIDDEN = {"masked_consumer_id", "masked_transaction_id", "task", "cv_fold", "FPF_TARGET", "evaluation_date"}
MARGIN_ATOL = 1e-5
MARGIN_RTOL = 1e-6
THREADS = 4


def _columns(columns):
    columns = list(columns)
    if len(columns) != FEATURE_COUNT or len(set(columns)) != FEATURE_COUNT:
        raise ValueError("Exactly 4670 unique feature columns are required")
    if not all(isinstance(column, str) for column in columns):
        raise ValueError("Feature names must be strings")
    if FORBIDDEN.intersection(columns) or set(TASK_COLUMNS).intersection(columns):
        raise ValueError("IDs, task, fold, label, evaluation date and reserved one-hot columns are forbidden inputs")
    return columns


def _matrix(X, tasks, shared):
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a numeric DataFrame with the fixed feature schema")
    columns = _columns(X.columns)
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise TypeError("All feature columns must be numeric")
    if not isinstance(shared, (bool, np.bool_)):
        raise TypeError("shared must be a boolean")
    tasks = np.asarray(tasks)
    if tasks.ndim != 1 or len(tasks) != len(X):
        raise ValueError("X and tasks must have the same row count")
    if not np.isin(tasks, TASKS).all():
        raise ValueError("Unknown task; only C01/C02/C03 are supported")
    matrix = X.to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    matrix[~np.isfinite(matrix)] = np.nan
    # XGBoost uses float32 data/margins. Do not silently turn an unrepresentable
    # finite value into a different missing value or learned clipping threshold.
    if np.any(np.abs(matrix[np.isfinite(matrix)]) > np.finfo(np.float32).max):
        raise ValueError("Finite feature value exceeds XGBoost float32 range")
    if shared:
        matrix = np.column_stack([matrix] + [(tasks == task).astype(float) for task in TASKS])
    names = columns + list(TASK_COLUMNS) if shared else columns
    return matrix, tasks.copy(), columns, names


def _margin(base_margin, rows):
    if base_margin is None:
        return None
    margin = np.asarray(base_margin, dtype=np.float64)
    if margin.shape != (rows,) or not np.isfinite(margin).all():
        raise ValueError("base_margin must be a finite one-dimensional raw-margin vector matching X")
    if np.any(np.abs(margin) > np.finfo(np.float32).max):
        raise ValueError("base_margin exceeds XGBoost float32 range")
    return margin.copy()


def _parameters(params):
    if not isinstance(params, dict):
        raise TypeError("params must be an explicit native XGBoost parameter dictionary")
    effective = copy.deepcopy(params)
    fixed = {"objective": "binary:logistic", "base_score": .5, "nthread": THREADS,
             "device": "cpu", "tree_method": "hist", "booster": "gbtree"}
    for key, value in fixed.items():
        if key in effective and effective[key] != value:
            raise ValueError(f"This experiment fixes {key}={value}")
        effective[key] = value
    if any(key in effective for key in ["xgb_model", "early_stopping_rounds", "callbacks", "evals"]):
        raise ValueError("Continuation, early stopping and evaluation sets are not accepted by this helper")
    effective.setdefault("verbosity", 0)
    return effective


def _validate_booster_schema(booster, columns, names, shared):
    if not isinstance(booster, xgb.Booster):
        raise TypeError("Expected an xgboost.Booster")
    stored = booster.attr("margin_columns")
    if stored is None or json.loads(stored) != columns:
        raise ValueError("Booster feature schema/order differs from the provided X")
    if booster.attr("margin_shared") != ("1" if shared else "0"):
        raise ValueError("The shared/task-private feature representation differs from training")
    if booster.feature_names != names or booster.num_features() != len(names):
        raise ValueError("Native Booster feature names/count differ from training")


def train_booster(X, tasks, y, params, rounds, shared=False, base_margin=None):
    """Train one fresh native Booster; caller controls every learning parameter.

    No existing Booster, validation set, early stopping, selection or calibration
    is used. When supplied, base_margin is a raw margin from a model fitted only
    on the caller's permitted training data. The helper cannot establish that
    caller-side provenance, so the runner must record the fold boundaries.
    """
    if isinstance(rounds, (bool, np.bool_)) or int(rounds) != rounds or int(rounds) < 0:
        raise ValueError("rounds must be a nonnegative integer")
    matrix, tasks, columns, names = _matrix(X, tasks, shared)
    if len(X) == 0:
        raise ValueError("Cannot train a Booster with zero rows")
    labels = np.asarray(y)
    if labels.shape != (len(X),) or not np.isin(labels, [0, 1]).all():
        raise ValueError("y must contain one finite binary 0/1 label per training row")
    margin = _margin(base_margin, len(X))
    effective = _parameters(params)
    dtrain = xgb.DMatrix(matrix, label=labels.astype(np.float32, copy=True), base_margin=margin,
                        missing=np.nan, feature_names=names, nthread=THREADS)
    del matrix
    booster = xgb.train(effective, dtrain, num_boost_round=int(rounds), verbose_eval=False)
    booster.set_attr(margin_columns=json.dumps(columns), margin_shared="1" if shared else "0",
        margin_trained_with_offset="1" if margin is not None else "0",
        margin_training_rows=str(len(X)), margin_rounds=str(int(rounds)),
        margin_columns_sha256=hashlib.sha256("\n".join(columns).encode()).hexdigest(),
        margin_effective_params=json.dumps(effective, sort_keys=True))
    return booster


def predict_margin(booster, X, tasks, shared=False, base_margin=None):
    """Return native TOTAL raw margin, including base_margin exactly once."""
    matrix, tasks, columns, names = _matrix(X, tasks, shared)
    _validate_booster_schema(booster, columns, names, shared)
    margin = _margin(base_margin, len(X))
    if len(X) == 0:
        return np.array([], dtype=np.float64)
    if booster.attr("margin_trained_with_offset") == "1" and margin is None:
        raise ValueError("This correction Booster was trained with base_margin; inference must explicitly supply a raw margin")
    data = xgb.DMatrix(matrix, base_margin=margin, missing=np.nan, feature_names=names, nthread=THREADS)
    total = np.asarray(booster.predict(data, output_margin=True, validate_features=True, training=False), dtype=np.float64)
    if total.shape != (len(X),) or not np.isfinite(total).all():
        raise ValueError("XGBoost returned invalid raw margins")
    return total


def predict_prob(booster, X, tasks, shared=False, base_margin=None):
    """Stable sigmoid of the native total margin; no second offset addition."""
    return expit(predict_margin(booster, X, tasks, shared=shared, base_margin=base_margin))


class MarginPredictor:
    """A frozen shared model with either per-task or global native corrections.

    Task correctors use the 4670 raw columns. The optional global corrector uses
    the same fixed task one-hot augmentation as the shared model. Global and
    per-task corrections are mutually exclusive. Parameter dictionaries are
    copied for audit only; prediction never trains or mutates any Booster.
    """
    def __init__(self, shared_booster, task_boosters=None, columns=None, shared_params=None,
                 task_params=None, global_correction=None, global_params=None):
        if not isinstance(shared_booster, xgb.Booster):
            raise TypeError("shared_booster must be a fitted native Booster")
        if columns is None:
            stored = shared_booster.attr("margin_columns")
            if stored is None: raise ValueError("Explicit columns or helper-trained Booster schema required")
            columns = json.loads(stored)
        self.columns = _columns(columns)
        self.shared_booster = shared_booster
        self.task_boosters = dict(task_boosters or {})
        if self.task_boosters and set(self.task_boosters) != set(TASKS):
            raise ValueError("Task corrections must provide exactly C01/C02/C03")
        if global_correction is not None and self.task_boosters:
            raise ValueError("Global and task-specific corrections are mutually exclusive")
        self.global_correction = global_correction
        self.shared_params = copy.deepcopy(shared_params)
        self.task_params = copy.deepcopy(task_params)
        self.global_params = copy.deepcopy(global_params)
        _validate_booster_schema(shared_booster, self.columns, self.columns + list(TASK_COLUMNS), True)
        if shared_booster.attr("margin_trained_with_offset") != "0":
            raise ValueError("The first-stage shared Booster must be trained without an external margin")
        for booster in self.task_boosters.values():
            _validate_booster_schema(booster, self.columns, self.columns, False)
            if booster.attr("margin_trained_with_offset") != "1":
                raise ValueError("Each task correction must be trained with its shared raw base_margin")
        if global_correction is not None:
            _validate_booster_schema(global_correction, self.columns, self.columns + list(TASK_COLUMNS), True)
            if global_correction.attr("margin_trained_with_offset") != "1":
                raise ValueError("The global correction must be trained with the shared raw base_margin")

    def predict_components(self, X, tasks):
        if not isinstance(X, pd.DataFrame) or list(X.columns) != self.columns:
            raise ValueError("Predictor requires the exact 4670-column training schema/order")
        tasks = np.asarray(tasks)
        shared_raw = predict_margin(self.shared_booster, X, tasks, shared=True)
        correction_delta = np.zeros(len(X), dtype=np.float64)
        total_raw = shared_raw.copy()
        if self.global_correction is not None:
            correction_delta = predict_margin(self.global_correction, X, tasks, shared=True, base_margin=np.zeros(len(X)))
            total_raw = predict_margin(self.global_correction, X, tasks, shared=True, base_margin=shared_raw)
        elif self.task_boosters:
            for task in TASKS:
                rows = tasks == task
                if rows.any():
                    booster = self.task_boosters[task]
                    correction_delta[rows] = predict_margin(booster, X.iloc[rows], tasks[rows], base_margin=np.zeros(int(rows.sum())))
                    total_raw[rows] = predict_margin(booster, X.iloc[rows], tasks[rows], base_margin=shared_raw[rows])
        # Native float32 accumulation can differ slightly depending on the initial
        # margin. This fixed tolerance was declared before real-record fitting.
        if not np.allclose(total_raw, shared_raw + correction_delta, atol=MARGIN_ATOL, rtol=MARGIN_RTOL):
            maximum = float(np.max(np.abs(total_raw - shared_raw - correction_delta), initial=0))
            raise AssertionError(f"Native total margin does not equal shared plus correction within float32 tolerance: {maximum}")
        return {"shared_raw": shared_raw, "correction_delta": correction_delta, "total_raw": total_raw}

    def predict(self, X, tasks):
        return expit(self.predict_components(X, tasks)["total_raw"])

    def fit(self, *args, **kwargs):
        raise RuntimeError("MarginPredictor is inference-only; the runner must train fresh Boosters with explicit fold provenance")
