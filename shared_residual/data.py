"""Manifest-gated development loading; fixed folds and label-free inference.

No downloader, split generator, external evaluation, or unrestricted training
dataset discovery is provided. Feature caches are accepted only with matching
development input, schema, code, content and consumer-order fingerprints.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ._margin import TASKS, FEATURE_COUNT
from .model import sha256, write_json

PACKAGE = Path(__file__).resolve().parent
ID = "masked_consumer_id"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def schema_columns():
    columns = json.loads((PACKAGE / "feature_schema.json").read_text())["columns"]
    if len(columns) != FEATURE_COUNT or len(set(columns)) != FEATURE_COUNT:
        raise ValueError("Invalid packaged feature schema")
    return columns


def feature_code_hashes():
    names = ["features.py", "vendor/features_original.py", "vendor/features_advanced.py",
             "vendor/features_dynamics.py", "vendor/features_cycles.py"]
    return {name: sha256(PACKAGE / name) for name in names}


def _no_symlinks(path):
    path = Path(path).absolute()
    if any(part.is_symlink() for part in [path, *path.parents]):
        raise ValueError("Symbolic links are not accepted for data or feature inputs")
    return path


def verify_development(directory):
    """Verify the entire authorized development package before parsing any labels."""
    directory = _no_symlinks(directory)
    manifest = json.loads((PACKAGE / "development_manifest.json").read_text())
    files = manifest["files"]
    if not {"consumer_data.parquet", "cv_folds.parquet"}.issubset(files):
        raise ValueError("Packaged manifest lacks consumer/fold files")
    expected = {}
    for name, item in files.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".parquet":
            raise ValueError("Unsafe path in packaged manifest")
        if name not in {"consumer_data.parquet", "cv_folds.parquet"} and not (
                len(path.parts) == 2 and path.parts[0] == "transactions"):
            raise ValueError("Unexpected file in development manifest")
        expected[name] = item["sha256"] if isinstance(item, dict) else item
    actual = {str(path.relative_to(directory)) for path in directory.rglob("*.parquet")}
    if actual != set(expected):
        raise ValueError("Development parquet file set differs from the authorized manifest")
    for name, checksum in expected.items():
        path = _no_symlinks(directory / name)
        if not path.is_file() or sha256(path) != checksum:
            raise ValueError(f"Development input checksum mismatch: {name}")
    return {"manifest_sha256": sha256(PACKAGE / "development_manifest.json"),
            "files": expected}


def validate_consumers(consumers):
    if not isinstance(consumers, pd.DataFrame) or not {ID, "evaluation_date"}.issubset(consumers):
        raise ValueError("Consumers require masked_consumer_id and evaluation_date")
    consumers = consumers.copy()
    ids = consumers[ID]
    if ids.isna().any() or ids.duplicated().any() or not ids.map(lambda x: isinstance(x, str)).all():
        raise ValueError("Consumer IDs must be unique non-null strings")
    tasks = ids.str[:3]
    if not tasks.isin(TASKS).all():
        raise ValueError("Consumer IDs must carry C01/C02/C03 task prefixes")
    if "task" in consumers and not np.array_equal(consumers.task.to_numpy(), tasks.to_numpy()):
        raise ValueError("task must agree with the full consumer ID prefix")
    if pd.to_datetime(consumers.evaluation_date, errors="coerce").isna().any():
        raise ValueError("Each consumer needs a valid evaluation_date")
    consumers["task"] = tasks
    return consumers


def load_development(directory):
    provenance = verify_development(directory)
    directory = Path(directory)
    consumers = pd.read_parquet(directory / "consumer_data.parquet")
    folds = pd.read_parquet(directory / "cv_folds.parquet")
    if set(consumers) != {ID, "task", "evaluation_date", "FPF_TARGET"}:
        raise ValueError("Unexpected development consumer columns")
    if set(folds) != {ID, "task", "cv_fold"} or folds[ID].duplicated().any():
        raise ValueError("Unexpected fixed-fold columns or duplicate keys")
    consumers = validate_consumers(consumers)
    if set(consumers[ID]) != set(folds[ID]):
        raise ValueError("Fold and consumer identity sets differ")
    consumers = consumers.merge(folds, on=[ID, "task"], how="left", validate="one_to_one", sort=False)
    if len(consumers) != 7186 or not consumers.FPF_TARGET.isin([0, 1]).all():
        raise ValueError("The authorized package requires 7186 binary-labeled consumers")
    if set(consumers.cv_fold) != set(range(5)):
        raise ValueError("The five immutable folds 0..4 are required")
    for fold in range(5):
        for task in TASKS:
            labels = consumers.loc[(consumers.cv_fold == fold) & (consumers.task == task), "FPF_TARGET"]
            if set(labels) != {0, 1}:
                raise ValueError(f"Both classes required in fixed fold {fold}, task {task}")
    return consumers, provenance


def read_prediction_consumers(path):
    """Inspect schema first and reject labeled/fold/balance inputs without parsing them."""
    path = _no_symlinks(path)
    names = set(pq.read_schema(path).names)
    if names.intersection({"FPF_TARGET", "cv_fold", "total_balance"}):
        raise ValueError("Prediction consumers must be unlabeled and exclude cv_fold/total_balance")
    if not {ID, "evaluation_date"}.issubset(names):
        raise ValueError("Prediction consumers require ID and evaluation_date")
    columns = [ID, "evaluation_date"] + (["task"] if "task" in names else [])
    return validate_consumers(pd.read_parquet(path, columns=columns))


def validate_features(features, consumers):
    if list(features.columns) != schema_columns():
        raise ValueError("Feature schema/order differs from the frozen 4670-column schema")
    if features.index.has_duplicates or features.index.isna().any() or list(features.index) != consumers[ID].tolist():
        raise ValueError("Feature rows must exactly match consumer identity and order")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("Features must be numeric")
    return features


def save_features(directory, features, consumers, provenance):
    validate_features(features, consumers)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    features.to_parquet(directory / "features.parquet", index=True)
    write_json(directory / "features.json", {
        "format": "shared_residual_development_features_v1",
        "inputs": provenance, "feature_code": feature_code_hashes(),
        "schema_sha256": digest(schema_columns()),
        "consumer_order_sha256": digest(consumers[ID].tolist()),
        "features_sha256": sha256(directory / "features.parquet"),
        "rows": len(features), "columns": len(features.columns),
    })


def load_features(directory, consumers, provenance):
    directory = _no_symlinks(directory)
    record = json.loads(_no_symlinks(directory / "features.json").read_text())
    if record.get("format") != "shared_residual_development_features_v1":
        raise ValueError("Unsupported feature-cache format")
    if (record.get("inputs") != provenance or record.get("feature_code") != feature_code_hashes()
            or record.get("schema_sha256") != digest(schema_columns())
            or record.get("consumer_order_sha256") != digest(consumers[ID].tolist())):
        raise ValueError("Feature cache input/code/schema/identity provenance mismatch")
    path = _no_symlinks(directory / "features.parquet")
    if sha256(path) != record.get("features_sha256"):
        raise ValueError("Feature cache checksum mismatch")
    return validate_features(pd.read_parquet(path), consumers)
