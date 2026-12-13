"""Local-only feature, fixed-fold development, fitting and inference commands."""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from ._margin import TASKS
from .data import (ID, digest, load_development, load_features,
                   read_prediction_consumers, save_features,
                   validate_features, verify_development)
from .features import build_feature_frame
from .metrics import metrics
from .model import SharedResidualModel, VARIANTS, sha256, write_json


def _output_path(value, protected=()):
    path = Path(value).absolute()
    if path.exists() or path.is_symlink():
        raise ValueError("Output directory already exists; choose a new directory")
    for source in protected:
        source = Path(source).resolve()
        if path.resolve() == source or source in path.resolve().parents:
            raise ValueError("Output must be outside input data/model/cache directories")
    return path


def _cross_validate(consumers, features, output, variant, *, shared_rounds=600, residual_rounds=50):
    tasks = consumers.task.to_numpy()
    y = consumers.FPF_TARGET.to_numpy()
    folds = consumers.cv_fold.to_numpy()
    # Validate every one of the 15 cells before starting any model fit.
    metrics(consumers, np.full(len(consumers), .5))
    predictions = np.full(len(consumers), np.nan)
    fold_provenance = []
    for fold in range(5):
        held = folds == fold
        model = SharedResidualModel(variant, shared_rounds=shared_rounds,
                                    residual_rounds=residual_rounds)
        model.fit(features.iloc[~held], tasks[~held], y[~held])
        predictions[held] = model.predict(features.iloc[held], tasks[held])
        model.save(output / f"fold_{fold}")
        fold_provenance.append({"held_fold": fold, "training_folds": [k for k in range(5) if k != fold],
                                "training_consumer_order_sha256": digest(consumers.loc[~held, ID].tolist()),
                                "held_consumer_order_sha256": digest(consumers.loc[held, ID].tolist())})
    result = metrics(consumers, predictions)
    result.update({"variant": variant, "folds": fold_provenance,
                   "scope": "development CV; fixed fold/task equal-weight AUC; not external evaluation",
                   "offset_training": "shared in-sample raw margins within each outer training partition"})
    oof = consumers[[ID, "task", "cv_fold"]].copy()
    oof["risk_score"] = predictions
    oof.to_parquet(output / "oof.parquet", index=False)
    write_json(output / "metrics.json", result)
    return result


def _synthetic_frames():
    rng = np.random.default_rng(20261210)
    consumers, transactions = [], []
    for fold in range(5):
        for task in TASKS:
            for j in range(4):
                consumer_id = f"{task}_SYNTHETIC_{fold}_{j}"
                consumers.append({ID: consumer_id, "task": task, "evaluation_date": pd.Timestamp("2020-01-01"),
                                  "cv_fold": fold, "FPF_TARGET": j % 2})
                for day in [2, 10, 20, 40, 80, 160]:
                    transactions.append({ID: consumer_id,
                        "posted_date": pd.Timestamp("2020-01-01") - pd.Timedelta(days=day),
                        "amount": float(rng.normal((j % 2) * 50 - 20, 70)),
                        "category": int(rng.integers(0, 37)),
                        "masked_transaction_id": f"{consumer_id}_{day}"})
    return pd.DataFrame(consumers), pd.DataFrame(transactions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    feature = commands.add_parser("build-features", help="Build personal-history features from the verified development package")
    feature.add_argument("--data-dir", required=True)
    feature.add_argument("--output", required=True)
    for name in ["cross-validate", "fit"]:
        child = commands.add_parser(name)
        child.add_argument("--data-dir", required=True)
        child.add_argument("--features", required=True, help="Directory created by build-features")
        child.add_argument("--variant", choices=VARIANTS, default="task_d2_r50_mc1")
        child.add_argument("--output", required=True)
    predict = commands.add_parser("predict", help="Predict from unlabeled consumers and historical transactions")
    predict.add_argument("--model", required=True)
    predict.add_argument("--consumers", required=True)
    predict.add_argument("--transactions", required=True, help="Quoted parquet file/glob")
    predict.add_argument("--output", required=True)
    demo = commands.add_parser("demo", help="Synthetic raw-data -> features -> CV -> fit -> reload -> predict smoke check")
    demo.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    if args.command == "demo":
        output = _output_path(args.output)
        consumers, transactions = _synthetic_frames()
        features = build_feature_frame(consumers[[ID, "task", "evaluation_date"]], transactions)
        validate_features(features, consumers)
        output.mkdir(parents=True)
        result = _cross_validate(consumers, features, output, "task_d2_r50_mc1",
                                 shared_rounds=10, residual_rounds=3)
        model = SharedResidualModel(shared_rounds=10, residual_rounds=3).fit(
            features, consumers.task, consumers.FPF_TARGET)
        model.save(output / "model")
        reloaded = SharedResidualModel.load(output / "model")
        predictions = reloaded.predict(features, consumers.task)
        np.testing.assert_array_equal(predictions, model.predict(features, consumers.task))
        frame = consumers[[ID, "task"]].copy()
        frame["risk_score"] = predictions
        frame.to_parquet(output / "predictions.parquet", index=False)
        write_json(output / "demo.json", {"synthetic_only": True, "competition_records_read": False,
            "shared_rounds": 10, "residual_rounds": 3, "serialization_exact": True,
            "note": "Engineering smoke check only; these metrics are not competition performance."})
        print("Synthetic end-to-end smoke check passed; no competition records were read.")
        return 0

    if args.command == "predict":
        paths = [Path(name) for name in sorted(glob.glob(args.transactions))]
        if not paths or any(not path.is_file() or path.suffix != ".parquet" for path in paths):
            raise ValueError("transactions must match one or more parquet files")
        if any(any(part.is_symlink() for part in [path.absolute(), *path.absolute().parents]) for path in paths):
            raise ValueError("Symbolic links are not accepted for prediction transaction inputs")
        output = _output_path(args.output, [args.model, Path(args.consumers).parent, *[path.parent for path in paths]])
        consumers = read_prediction_consumers(args.consumers)
        model = SharedResidualModel.load(args.model)
        features = build_feature_frame(consumers, [str(path) for path in paths])
        validate_features(features, consumers)
        frame = consumers[[ID, "task"]].copy()
        frame["risk_score"] = model.predict(features, consumers.task)
        output.mkdir(parents=True)
        frame.to_parquet(output / "predictions.parquet", index=False)
        write_json(output / "prediction.json", {"n_consumers": len(frame),
            "consumer_input_sha256": sha256(args.consumers),
            "transaction_input_sha256": [sha256(path) for path in paths],
            "model_metadata_sha256": sha256(Path(args.model) / "model.json"),
            "prediction": "binary-logistic score for FPF_TARGET=1; not externally calibrated"})
        print(f"Wrote {len(frame)} consumer scores to {output}")
        return 0

    protected = [args.data_dir] + ([args.features] if hasattr(args, "features") else [])
    output = _output_path(args.output, protected)
    consumers, provenance = load_development(args.data_dir)
    if args.command == "build-features":
        features = build_feature_frame(consumers[[ID, "task", "evaluation_date"]],
                                       str(Path(args.data_dir) / "transactions" / "*.parquet"))
        if verify_development(args.data_dir) != provenance:
            raise ValueError("Development inputs changed while building features")
        save_features(output, features, consumers, provenance)
        print(f"Wrote {len(features)} rows and {features.shape[1]} columns to {output}")
        return 0
    features = load_features(args.features, consumers, provenance)
    if args.command == "cross-validate":
        output.mkdir(parents=True)
        result = _cross_validate(consumers, features, output, args.variant)
        print(f"Development five-fold equal-task ROC-AUC: {result['primary_macro_auc']:.10f}")
    elif args.command == "fit":
        model = SharedResidualModel(args.variant).fit(features, consumers.task, consumers.FPF_TARGET)
        model.save(output)
        print(f"Wrote all-development model to {output}; no external evaluation was performed.")
    if verify_development(args.data_dir) != provenance:
        raise ValueError("Development inputs changed during model training")
    write_json(output / "training_inputs.json", {"inputs": provenance,
        "feature_record_sha256": sha256(Path(args.features) / "features.json"),
        "consumer_order_sha256": digest(consumers[ID].tolist()),
        "variant": args.variant, "command": args.command})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
