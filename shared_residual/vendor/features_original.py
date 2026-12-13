"""Inductive, label-free transaction features defined before model fitting.

Only within-consumer operations occur here. No observed category vocabulary,
cross-consumer cutoffs, imputation, scaling or fitted representation is learned.
"""
from __future__ import annotations

from typing import Iterable

import duckdb
import numpy as np
import pandas as pd

ID = "masked_consumer_id"
FEATURE_VERSION = "individual_history_v1"
WINDOWS = (30, 90, 180, 365, None)
CATEGORY_WINDOWS = (30, 90, 365, None)
CATEGORIES = tuple(range(38))  # 37 is unknown/missing; 0..36 is supplied dictionary.


def _aligned(frame: pd.DataFrame, ids: pd.Index) -> pd.DataFrame:
    return frame.set_index(ID).reindex(ids)


def build_features(consumers: pd.DataFrame, transactions, threads: int = 4) -> pd.DataFrame:
    """Return fixed numeric columns indexed by ID, in consumer input order.

    ``transactions`` accepts a parquet path/glob, list of parquet paths or a
    DataFrame. Required consumer columns are ID and evaluation_date. Extra
    columns (including any labels/folds) are discarded immediately.
    Daily time cutoff excludes the entire evaluation day. Unparseable dates raise;
    NULL transaction dates are excluded because temporal availability is unknown.
    missing/nonfinite amounts are retained as missing, with explicit counts.
    Duplicate transaction records are retained; no de-duplication is inferred.
    """
    if ID not in consumers or "evaluation_date" not in consumers:
        raise ValueError("Consumers require masked_consumer_id and evaluation_date")
    c = consumers[[ID, "evaluation_date"]].copy()
    if c[ID].isna().any() or c[ID].duplicated().any():
        raise ValueError("Consumer IDs must be non-null and unique")
    if not c[ID].map(lambda x: isinstance(x, str)).all():
        raise ValueError("Consumer IDs must be strings")
    c["evaluation_date"] = pd.to_datetime(c["evaluation_date"], errors="raise").dt.normalize()
    if c["evaluation_date"].isna().any():
        raise ValueError("Missing evaluation_date")
    ids = pd.Index(c[ID], name=ID)
    con = duckdb.connect()
    con.execute(f"SET threads={max(1, int(threads))}")
    con.execute("SET memory_limit='8GB'")
    con.register("consumers_input", c)
    if isinstance(transactions, pd.DataFrame):
        required = [ID, "posted_date", "amount", "category"]
        if any(col not in transactions for col in required):
            raise ValueError(f"Transactions require {required}")
        con.register("transactions_input", transactions[required])
    else:
        source = [str(p) for p in transactions] if isinstance(transactions, (list, tuple)) else str(transactions)
        con.read_parquet(source).create_view("transactions_input")
    try:
        con.execute("""
            CREATE TEMP TABLE t AS
            SELECT c.masked_consumer_id,
                   date_diff('day', CAST(t.posted_date AS DATE), CAST(c.evaluation_date AS DATE))::INTEGER AS age,
                   CASE WHEN isfinite(CAST(t.amount AS DOUBLE)) THEN CAST(t.amount AS DOUBLE) ELSE NULL END AS amount,
                   CASE WHEN t.category BETWEEN 0 AND 36 AND t.category = floor(t.category)
                        THEN CAST(t.category AS INTEGER) ELSE 37 END AS cat
            FROM transactions_input t INNER JOIN consumers_input c USING(masked_consumer_id)
            WHERE CAST(t.posted_date AS DATE) < CAST(c.evaluation_date AS DATE)
            ORDER BY c.masked_consumer_id, age, cat, amount
        """)
        # Single-thread reductions over a stable order make floating aggregates
        # independent of batch composition and worker scheduling.
        con.execute("SET threads=1")
        pieces: list[pd.DataFrame] = []
        global_part = _aligned(con.execute("""
            SELECT masked_consumer_id, min(age)::DOUBLE AS basic_recency_days,
                   max(age)::DOUBLE AS basic_oldest_days,
                   (max(age)-min(age))::DOUBLE AS basic_span_days,
                   count(DISTINCT cat)::DOUBLE AS basic_category_count,
                   count(DISTINCT amount)::DOUBLE AS basic_distinct_amounts
            FROM t GROUP BY masked_consumer_id
        """).df(), ids)
        pieces.append(global_part)
        window_frames = {}
        for window in WINDOWS:
            tag = "all" if window is None else str(window)
            prefix = "basic" if window is None else f"win_{tag}"
            where = "" if window is None else f"WHERE age <= {window}"
            p = _aligned(con.execute(f"""
                SELECT masked_consumer_id, count(*)::DOUBLE AS n,
                    count(DISTINCT age)::DOUBLE AS active_days,
                    count(amount)::DOUBLE AS amount_observed,
                    count(*) FILTER(WHERE amount IS NULL)::DOUBLE AS amount_missing,
                    count(*) FILTER(WHERE amount>0)::DOUBLE AS positive_n,
                    count(*) FILTER(WHERE amount<0)::DOUBLE AS negative_n,
                    count(*) FILTER(WHERE amount=0)::DOUBLE AS zero_n,
                    sum(amount) AS signed_sum, sum(abs(amount)) AS abs_sum,
                    sum(CASE WHEN amount>0 THEN amount ELSE 0 END) AS positive_sum,
                    sum(CASE WHEN amount<0 THEN -amount ELSE 0 END) AS negative_abs_sum,
                    avg(amount) AS amount_mean, stddev_pop(amount) AS amount_std,
                    min(amount) AS amount_min, max(amount) AS amount_max,
                    avg(abs(amount)) AS abs_mean,
                    quantile_cont(abs(amount),0.5) AS abs_median,
                    quantile_cont(abs(amount),0.9) AS abs_q90,
                    max(abs(amount)) AS abs_max
                FROM t {where} GROUP BY masked_consumer_id
            """).df(), ids)
            zero_cols = ["n", "active_days", "amount_observed", "amount_missing", "positive_n", "negative_n", "zero_n", "signed_sum", "abs_sum", "positive_sum", "negative_abs_sum"]
            p[zero_cols] = p[zero_cols].fillna(0.)
            duration = global_part["basic_oldest_days"].clip(lower=1).fillna(1) if window is None else float(window)
            p["n_per_day"] = p["n"] / duration
            p["abs_per_day"] = p["abs_sum"] / duration
            p["active_day_fraction"] = p["active_days"] / duration
            p["positive_count_fraction"] = p["positive_n"] / (p["n"] + 1.)
            p["signed_abs_ratio"] = p["signed_sum"] / (p["abs_sum"] + 1.)
            p["positive_negative_ratio"] = p["positive_sum"] / (p["negative_abs_sum"] + 1.)
            p["amount_cv"] = p["amount_std"] / (p["abs_mean"] + 1.)
            p["max_abs_share"] = p["abs_max"].fillna(0) / (p["abs_sum"] + 1.)
            window_frames[tag] = p
            pieces.append(p.add_prefix(prefix + "_"))
        extras = pd.DataFrame(index=ids)
        extras["basic_has_history"] = (window_frames["all"]["n"] > 0).astype(float)
        extras["basic_distinct_amount_fraction"] = global_part["basic_distinct_amounts"].fillna(0) / (window_frames["all"]["n"] + 1.)
        for recent, long in (("30", "90"), ("90", "180"), ("180", "365")):
            for metric in ("n_per_day", "abs_per_day", "signed_abs_ratio", "positive_count_fraction"):
                extras[f"win_change_{recent}_{long}_{metric}"] = window_frames[recent][metric] - window_frames[long][metric]
        pieces.append(extras)

        # Nominal categories: fixed columns, no vocabulary learned from inputs.
        for window in CATEGORY_WINDOWS:
            tag = "all" if window is None else str(window)
            where = "" if window is None else f"WHERE age <= {window}"
            cats = con.execute(f"""
                SELECT masked_consumer_id, cat, count(*)::DOUBLE AS n,
                       sum(abs(amount)) AS abs_sum, sum(amount) AS signed_sum
                FROM t {where} GROUP BY masked_consumer_id, cat
            """).df()
            cat_columns = {}
            for metric in ("n", "abs_sum", "signed_sum"):
                wide = cats.pivot(index=ID, columns="cat", values=metric).reindex(index=ids, columns=CATEGORIES).fillna(0)
                for category in CATEGORIES:
                    cat_columns[f"cat_{tag}_{category:02d}_{metric}"] = wide[category]
                    if metric == "abs_sum":
                        cat_columns[f"cat_{tag}_{category:02d}_abs_share"] = wide[category] / (window_frames[tag]["abs_sum"] + 1.)
            pieces.append(pd.DataFrame(cat_columns, index=ids))
        cat_recency = con.execute("SELECT masked_consumer_id, cat, min(age)::DOUBLE AS recency FROM t GROUP BY masked_consumer_id, cat").df()
        wide_recency = cat_recency.pivot(index=ID, columns="cat", values="recency").reindex(index=ids, columns=CATEGORIES)
        wide_recency.columns = [f"cat_all_{category:02d}_recency" for category in CATEGORIES]
        pieces.append(wide_recency)

        # Active-day volatility and gaps describe observed activity, not balances.
        con.execute("""CREATE TEMP TABLE daily AS
            SELECT masked_consumer_id, age, count(*)::DOUBLE AS n,
                   sum(abs(amount)) AS abs_sum, sum(amount) AS signed_sum,
                   sum(CASE WHEN amount>0 THEN amount ELSE 0 END) AS positive_sum,
                   sum(CASE WHEN amount<0 THEN -amount ELSE 0 END) AS negative_abs_sum
            FROM t GROUP BY masked_consumer_id, age ORDER BY masked_consumer_id, age""")
        for window in (90, 365, None):
            tag = "all" if window is None else str(window)
            where = "" if window is None else f"WHERE age <= {window}"
            expressions = [f"{agg}({metric}) AS {metric}_{agg}" for metric in ("n", "abs_sum", "signed_sum", "positive_sum", "negative_abs_sum") for agg in ("avg", "stddev_pop", "max")]
            expressions += ["avg(CASE WHEN signed_sum<0 THEN 1.0 ELSE 0.0 END) AS negative_net_day_fraction"]
            frame = _aligned(con.execute(f"SELECT masked_consumer_id, {', '.join(expressions)} FROM daily {where} GROUP BY masked_consumer_id").df(), ids)
            pieces.append(frame.add_prefix(f"temp_daily_{tag}_"))
        gaps = _aligned(con.execute("""
            SELECT masked_consumer_id, avg(gap) AS mean, stddev_pop(gap) AS std,
                   max(gap)::DOUBLE AS max, quantile_cont(gap,0.5) AS median
            FROM (SELECT masked_consumer_id, age-lag(age) OVER (PARTITION BY masked_consumer_id ORDER BY age) AS gap FROM daily)
            GROUP BY masked_consumer_id
        """).df(), ids)
        pieces.append(gaps.add_prefix("temp_active_day_gap_"))

        # Fixed, evaluation-relative bins; zero bins are retained including before
        # first observed history. Coverage features let models distinguish this.
        for bin_days, n_bins, label in ((7, 52, "weekly"), (30, 12, "monthly")):
            bins = con.execute(f"""
                SELECT masked_consumer_id, ((age-1)//{bin_days})::INTEGER AS bin,
                       count(*)::DOUBLE AS n, count(DISTINCT age)::DOUBLE AS active_days,
                       sum(amount) AS signed_sum, sum(abs(amount)) AS abs_sum,
                       sum(CASE WHEN amount>0 THEN amount ELSE 0 END) AS positive_sum,
                       sum(CASE WHEN amount<0 THEN -amount ELSE 0 END) AS negative_abs_sum,
                       count(*) FILTER(WHERE cat IN (3,5))::DOUBLE AS paycheck_code_n,
                       count(*) FILTER(WHERE cat IN (0,1))::DOUBLE AS transfer_code_n,
                       count(*) FILTER(WHERE cat IN (10,12,26,35,36))::DOUBLE AS credit_code_n,
                       count(*) FILTER(WHERE cat IN (23,25))::DOUBLE AS fee_code_n
                FROM t WHERE age <= {bin_days*n_bins} GROUP BY masked_consumer_id, bin
            """).df()
            outputs = {}
            x = np.arange(n_bins, dtype=float)
            x = x - x.mean()
            for metric in [col for col in bins if col not in (ID, "bin")]:
                wide = bins.pivot(index=ID, columns="bin", values=metric).reindex(index=ids, columns=range(n_bins)).fillna(0)
                # Fixed row-contiguous reduction order also avoids tiny floating
                # differences when predicting one consumer versus a large batch.
                arr = np.ascontiguousarray(wide.to_numpy(dtype=float))
                outputs[f"temp_{label}_{metric}_mean"] = arr.mean(axis=1)
                outputs[f"temp_{label}_{metric}_std"] = arr.std(axis=1)
                outputs[f"temp_{label}_{metric}_max"] = arr.max(axis=1)
                outputs[f"temp_{label}_{metric}_zero_fraction"] = (arr == 0).mean(axis=1)
                # Positive trend means activity grows toward prediction time.
                outputs[f"temp_{label}_{metric}_recent_trend"] = -np.sum(arr * x[None, :], axis=1) / np.sum(x*x)
                outputs[f"temp_{label}_{metric}_recent_half_delta"] = arr[:, :n_bins//2].mean(axis=1) - arr[:, n_bins//2:].mean(axis=1)
                outputs[f"temp_{label}_{metric}_cv"] = arr.std(axis=1) / (np.abs(arr).mean(axis=1) + 1.)
                if label == "monthly":
                    for bin_number in range(n_bins):
                        outputs[f"seq_m{bin_number:02d}_{metric}"] = arr[:, bin_number]
            pieces.append(pd.DataFrame(outputs, index=ids))
        result = pd.concat(pieces, axis=1)
        if result.columns.duplicated().any():
            raise AssertionError("Duplicate feature names")
        result = result.replace([np.inf, -np.inf], np.nan).astype(np.float64)
        if not result.index.equals(ids) or len(result) != len(consumers):
            raise AssertionError("Consumer alignment changed")
        return result
    finally:
        con.close()


def feature_groups(columns: Iterable[str]) -> dict[str, list[str]]:
    """Stable, prespecified feature ablations; no data-derived selection."""
    columns = list(columns)
    basic = [c for c in columns if c.startswith("basic_")]
    multi = [c for c in columns if c.startswith(("basic_", "win_", "cat_"))]
    def category_related(c: str) -> bool:
        return c.startswith("cat_") or any(s in c for s in ("category_count", "paycheck_code", "transfer_code", "credit_code", "fee_code"))
    return {
        "basic": basic,
        "multiscale": multi,
        "full": columns,
        "sequence": [c for c in columns if c.startswith(("basic_", "seq_"))],
        "no_category": [c for c in columns if not category_related(c)],
        "no_temporal": multi,
    }
