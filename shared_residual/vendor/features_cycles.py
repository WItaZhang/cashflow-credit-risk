"""Individual calendar phase and acute activity descriptors, with fixed schema."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

ID = "masked_consumer_id"
FEATURE_VERSION = "individual_cycles_v1"
CODE_GROUPS = {
    "paycheck_code": (3, 5), "benefit_code": (8, 9), "transfer_code": (0, 1),
    "credit_code": (10, 12, 26, 35, 36), "fee_code": (23, 25),
    "housing_code": (31, 32, 34), "consumption_code": (14, 16, 18, 20, 21),
    "deposit_refund_investment_code": (2, 6, 7),
}
GROUPS = ("all", *CODE_GROUPS)
FULL_PHASE_GROUPS = ("all", "paycheck_code", "credit_code")
SIGNS = ("pos", "neg")
PERIODS = ((90, "90"), (None, "all"))


def _schema():
    names = []
    for _, window in PERIODS:
        for group in GROUPS:
            for sign in SIGNS:
                names.extend(f"cyc_sample_{window}_{group}_{sign}_{metric}" for metric in ("n", "active_days", "eligible"))
                for phase, size in (("weekday", 7), ("monthpart", 6)):
                    for weight in ("count", "amount"):
                        names.extend(f"cyc_phase_{window}_{group}_{sign}_{phase}_{weight}_{metric}" for metric in ("entropy", "dominant_share"))
                        if group in FULL_PHASE_GROUPS:
                            names.extend(f"cyc_phase_{window}_{group}_{sign}_{phase}_{weight}_share{index}" for index in range(size))
    for group in GROUPS:
        for sign in SIGNS:
            for horizon in (7, 14):
                for weight in ("count", "amount"):
                    names.extend(f"cyc_shock_{horizon}d_{group}_{sign}_{weight}_{metric}" for metric in ("recent_rate", "ratio_to_15_90", "delta_to_15_90"))
    for period in ("7", "14", "15_90"):
        names.extend(f"cyc_coverage_{period}_{metric}" for metric in ("days", "fraction", "available"))
    names.append("cyc_coverage_has_history")
    return names


def _consumer_batches(reader):
    """Keep whole consumers while bounding the temporary transaction payload."""
    pending = None
    for batch in reader:
        frame = batch.to_pandas()
        if pending is not None:
            frame = pd.concat([pending, frame], ignore_index=True)
        if not len(frame):
            continue
        ids = frame[ID].to_numpy()
        boundaries = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(frame)]
        for start, end in zip(boundaries[:-2], boundaries[1:-1]):
            yield ids[start], np.ascontiguousarray(frame.iloc[start:end].drop(columns=ID).to_numpy(dtype=float))
        pending = frame.iloc[boundaries[-2]:].copy()
    if pending is not None and len(pending):
        yield pending.iloc[0][ID], np.ascontiguousarray(pending.drop(columns=ID).to_numpy(dtype=float))


def build_cycles_features(consumers: pd.DataFrame, transactions, threads: int = 1) -> pd.DataFrame:
    if ID not in consumers or "evaluation_date" not in consumers:
        raise ValueError("Consumers require masked_consumer_id and evaluation_date")
    c = consumers[[ID, "evaluation_date"]].copy()
    if c[ID].isna().any() or c[ID].duplicated().any() or not c[ID].map(lambda value: isinstance(value, str)).all():
        raise ValueError("Consumer IDs must be unique non-null strings")
    c["evaluation_date"] = pd.to_datetime(c["evaluation_date"], errors="raise").dt.normalize()
    if c.evaluation_date.isna().any():
        raise ValueError("Missing evaluation_date")
    ids = pd.Index(c[ID], name=ID)
    positions = {consumer_id: i for i, consumer_id in enumerate(ids)}
    out = {name: np.full(len(ids), np.nan) for name in _schema()}
    for name in out:
        if name.startswith(("cyc_sample_", "cyc_coverage_")):
            out[name][:] = 0.
    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute("SET memory_limit='4GB'")
    con.register("consumers_input", c)
    if isinstance(transactions, pd.DataFrame):
        con.register("transactions_input", transactions[[ID, "posted_date", "amount", "category"]])
    else:
        source = [str(path) for path in transactions] if isinstance(transactions, (list, tuple)) else str(transactions)
        con.read_parquet(source).create_view("transactions_input")
    try:
        con.execute("""
            CREATE TEMP TABLE t AS
            SELECT c.masked_consumer_id,
                date_diff('day',CAST(t.posted_date AS DATE),CAST(c.evaluation_date AS DATE))::INTEGER AS age,
                CASE WHEN isfinite(CAST(t.amount AS DOUBLE)) THEN CAST(t.amount AS DOUBLE) ELSE NULL END AS amount,
                CASE WHEN TRY_CAST(t.category AS DOUBLE) BETWEEN 0 AND 36
                    AND TRY_CAST(t.category AS DOUBLE)=floor(TRY_CAST(t.category AS DOUBLE))
                    THEN CAST(t.category AS INTEGER) ELSE 37 END AS cat,
                (isodow(CAST(t.posted_date AS DATE))-1)::INTEGER AS weekday,
                least((day(CAST(t.posted_date AS DATE))-1)//5,5)::INTEGER AS monthpart
            FROM transactions_input t JOIN consumers_input c USING(masked_consumer_id)
            WHERE CAST(t.posted_date AS DATE)<CAST(c.evaluation_date AS DATE)
            ORDER BY c.masked_consumer_id,age,cat,amount
        """)
        reader = con.execute("SELECT masked_consumer_id,age,amount,cat,weekday,monthpart FROM t ORDER BY masked_consumer_id,age,cat,amount").fetch_record_batch(rows_per_batch=131072)
        seen = set()
        for consumer_id, values in _consumer_batches(reader):
            if consumer_id in seen:
                raise AssertionError("A complete consumer was split")
            seen.add(consumer_id)
            i = positions[consumer_id]
            age, amount, category, weekday, monthpart = (np.ascontiguousarray(values[:, j]) for j in range(5))
            oldest = float(np.max(age))
            coverages = {"7": min(oldest, 7.), "14": min(oldest, 14.), "15_90": float(np.clip(oldest - 14., 0., 76.))}
            for tag, duration in coverages.items():
                out[f"cyc_coverage_{tag}_days"][i] = duration
                out[f"cyc_coverage_{tag}_fraction"][i] = duration / (76. if tag == "15_90" else float(tag))
                out[f"cyc_coverage_{tag}_available"][i] = float(duration > 0)
            out["cyc_coverage_has_history"][i] = 1.
            group_masks = {"all": np.ones(len(age), dtype=bool), **{group: np.isin(category, cats) for group, cats in CODE_GROUPS.items()}}
            sign_masks = {"pos": amount > 0, "neg": amount < 0}
            for group, group_mask in group_masks.items():
                for sign, sign_mask in sign_masks.items():
                    channel = group_mask & sign_mask
                    for window, tag in PERIODS:
                        mask = channel if window is None else channel & (age <= window)
                        n = int(mask.sum())
                        n_days = len(np.unique(age[mask]))
                        eligible = n >= 5 and n_days >= 3
                        sample_prefix = f"cyc_sample_{tag}_{group}_{sign}_"
                        out[sample_prefix + "n"][i] = n
                        out[sample_prefix + "active_days"][i] = n_days
                        out[sample_prefix + "eligible"][i] = float(eligible)
                        if not eligible:
                            continue
                        weights = np.ascontiguousarray(np.abs(amount[mask]))
                        for phase, phase_values, size in (("weekday", weekday, 7), ("monthpart", monthpart, 6)):
                            phase_indices = phase_values[mask].astype(int)
                            mass = {"count": np.bincount(phase_indices, minlength=size).astype(float), "amount": np.bincount(phase_indices, weights=weights, minlength=size)}
                            for weight, vector in mass.items():
                                shares = vector / np.sum(vector)
                                nonzero = shares > 0
                                prefix = f"cyc_phase_{tag}_{group}_{sign}_{phase}_{weight}_"
                                out[prefix + "entropy"][i] = -np.sum(shares[nonzero] * np.log(shares[nonzero])) / np.log(size)
                                out[prefix + "dominant_share"][i] = np.max(shares)
                                if group in FULL_PHASE_GROUPS:
                                    for phase_index in range(size):
                                        out[prefix + f"share{phase_index}"][i] = shares[phase_index]
                    baseline_mask = channel & (age >= 15) & (age <= 90)
                    baseline = {"count": float(baseline_mask.sum()), "amount": float(np.sum(np.abs(amount[baseline_mask])))}
                    for horizon in (7, 14):
                        recent_mask = channel & (age <= horizon)
                        recent = {"count": float(recent_mask.sum()), "amount": float(np.sum(np.abs(amount[recent_mask])))}
                        recent_duration = coverages[str(horizon)]
                        baseline_duration = coverages["15_90"]
                        for weight in ("count", "amount"):
                            recent_rate = recent[weight] / recent_duration if recent_duration > 0 else np.nan
                            baseline_rate = baseline[weight] / baseline_duration if baseline_duration > 0 else np.nan
                            prefix = f"cyc_shock_{horizon}d_{group}_{sign}_{weight}_"
                            out[prefix + "recent_rate"][i] = recent_rate
                            out[prefix + "ratio_to_15_90"][i] = recent_rate / baseline_rate if baseline_rate > 0 else np.nan
                            out[prefix + "delta_to_15_90"][i] = recent_rate - baseline_rate
        result = pd.DataFrame(out, index=ids).replace([np.inf, -np.inf], np.nan).astype(np.float64)
        assert list(result.columns) == _schema() and result.index.equals(ids)
        return result
    finally:
        con.close()


def cycles_feature_groups(columns):
    columns = list(columns)
    return {**{family: [col for col in columns if col.startswith(f"cyc_{family}_")] for family in ("phase", "sample", "shock", "coverage")}, "all": columns}
