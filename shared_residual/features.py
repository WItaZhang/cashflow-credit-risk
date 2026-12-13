"""Public interface for the frozen 4,670-column, label-free feature pipeline.

The four builders in ``vendor`` are unmodified exports of the fresh development
study. This module only validates inputs and verifies their output contract.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .vendor.features_original import build_features
from .vendor.features_advanced import build_advanced_features
from .vendor.features_dynamics import build_dynamics_features
from .vendor.features_cycles import build_cycles_features

ID = "masked_consumer_id"
CONSUMER_COLUMNS = (ID, "evaluation_date")
TRANSACTION_COLUMNS = (ID, "posted_date", "amount", "category")
BLOCK_SIZES = (1112, 2060, 564, 934)
FEATURE_SCHEMA = json.loads(Path(__file__).with_name("feature_schema.json").read_text())
FEATURE_COLUMNS = tuple(FEATURE_SCHEMA["columns"])


def _validate_schema() -> None:
    if (
        FEATURE_SCHEMA["feature_set"] != "all_extended"
        or FEATURE_SCHEMA["n_features"] != 4670
        or tuple(FEATURE_SCHEMA["blocks"]) != BLOCK_SIZES
        or len(FEATURE_COLUMNS) != 4670
        or len(set(FEATURE_COLUMNS)) != 4670
    ):
        raise ValueError("The frozen all_extended schema is invalid")
    digest = hashlib.sha256("\n".join(FEATURE_COLUMNS).encode()).hexdigest()
    if digest != FEATURE_SCHEMA["columns_sha256"]:
        raise ValueError("The frozen feature-column checksum does not match")
    forbidden = ("target", "balance", "fold", ID, "evaluation_date")
    if any(any(token in name.lower() for token in forbidden) for name in FEATURE_COLUMNS):
        raise ValueError("Target, balance, ID, date, or fold appeared in the predictive schema")


_validate_schema()


def build_feature_frame(
    consumers: pd.DataFrame,
    transactions: pd.DataFrame | str | Path | list[str | Path] | tuple[str | Path, ...],
    *,
    threads: int = 1,
) -> pd.DataFrame:
    """Build the fixed ``all_extended`` features in consumer input order.

    ``consumers`` requires unique non-null string ``masked_consumer_id`` values
    and non-null, parseable ``evaluation_date`` values. All other columns are
    discarded before feature construction, including target, task, balance and
    fold columns. IDs are output index labels, never predictive columns.

    ``transactions`` is a DataFrame, parquet path/glob, or list/tuple of parquet
    paths. Required columns are ``masked_consumer_id``, ``posted_date``, numeric
    ``amount`` and numeric ``category``. Extra columns are never used. Each
    builder retains only rows with ``DATE(posted_date) < DATE(evaluation_date)``;
    the entire evaluation day and null transaction dates are excluded. Invalid
    non-null dates raise. Unsupported category codes map to unknown category 37;
    missing/nonfinite amounts become missing and duplicate rows are retained.

    The result contains exactly 4,670 ordered float64 columns. NaNs preserve
    undefined summaries; no imputation or population statistics are fitted.
    Consumers with no available transactions remain in the result. ``threads``
    is an extraction upper bound; deterministic reductions use a single thread.
    """
    if not isinstance(consumers, pd.DataFrame):
        raise TypeError("consumers must be a pandas DataFrame")
    if consumers.columns.duplicated().any():
        raise ValueError("Consumer column names must be unique")
    missing = [name for name in CONSUMER_COLUMNS if name not in consumers]
    if missing:
        raise ValueError(f"Missing consumer columns: {missing}")
    clean_consumers = consumers.loc[:, list(CONSUMER_COLUMNS)].copy()
    ids = clean_consumers[ID]
    if ids.isna().any() or ids.duplicated().any() or not ids.map(lambda value: isinstance(value, str)).all():
        raise ValueError("Consumer IDs must be unique non-null strings")
    clean_consumers["evaluation_date"] = pd.to_datetime(
        clean_consumers["evaluation_date"], errors="raise"
    ).dt.normalize()
    if clean_consumers["evaluation_date"].isna().any():
        raise ValueError("Missing evaluation_date")
    expected_index = pd.Index(ids, name=ID)
    if isinstance(transactions, pd.DataFrame):
        if transactions.columns.duplicated().any():
            raise ValueError("Transaction column names must be unique")
        missing = [name for name in TRANSACTION_COLUMNS if name not in transactions]
        if missing:
            raise ValueError(f"Missing transaction columns: {missing}")
        transactions = transactions.loc[:, list(TRANSACTION_COLUMNS)]
    elif not isinstance(transactions, (str, Path, list, tuple)):
        raise TypeError("transactions must be a DataFrame or parquet path/glob/list")
    if len(clean_consumers) == 0:
        return pd.DataFrame(index=expected_index, columns=FEATURE_COLUMNS, dtype=np.float64)

    builders = (build_features, build_advanced_features, build_dynamics_features, build_cycles_features)
    pieces = []
    offset = 0
    for builder, count in zip(builders, BLOCK_SIZES):
        block = builder(clean_consumers, transactions, threads=threads)
        expected_columns = FEATURE_COLUMNS[offset:offset + count]
        if not block.index.equals(expected_index):
            raise AssertionError(f"{builder.__name__} changed consumer alignment")
        if tuple(block.columns) != expected_columns:
            raise AssertionError(f"{builder.__name__} does not match its frozen schema block")
        pieces.append(block)
        offset += count
    result = pd.concat(pieces, axis=1)
    if tuple(result.columns) != FEATURE_COLUMNS or not result.index.equals(expected_index):
        raise AssertionError("Feature schema or consumer alignment changed")
    if not all(dtype == np.dtype("float64") for dtype in result.dtypes):
        raise AssertionError("Feature builders must return float64 columns")
    if np.isinf(result.to_numpy()).any():
        raise AssertionError("Feature builders returned infinite values")
    return result
