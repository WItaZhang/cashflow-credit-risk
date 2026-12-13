"""Fixed, individual-only event dynamics; no label or cross-consumer learning."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

ID = "masked_consumer_id"
FEATURE_VERSION = "individual_event_dynamics_v1"
CODE_GROUPS = {
    "paycheck_code": (3, 5), "benefit_code": (8, 9), "transfer_code": (0, 1),
    "credit_code": (10, 12, 26, 35, 36), "fee_code": (23, 25),
    "housing_code": (31, 32, 34), "consumption_code": (14, 16, 18, 20, 21),
    "deposit_refund_investment_code": (2, 6, 7),
}
SIGNS = {1: "pos", -1: "neg"}
WINDOWS = ((90, "90"), (None, "all"))
RHYTHM_METRICS = ("active_days", "gap_median", "gap_std", "weekly_gap_fraction", "fortnight_gap_fraction", "monthly_gap_fraction", "latest_completed_gap_ratio", "current_incomplete_gap_ratio")
RESPONSE_METRICS = ("eligible_anchor_days", "negative_to_anchor_ratio_mean", "negative_to_anchor_ratio_median", "negative_response_fraction", "eligible_anchor_fraction")
TIMING_METRICS = ("max_no_pos_days", "max_no_pos_coverage_fraction", "pos_active_day_fraction", "neg_active_day_fraction", "both_sign_active_day_fraction", "pos_to_neg_centroid_delay_days", "pos_to_neg_corr_lag0", "pos_to_neg_corr_lag1", "pos_to_neg_corr_lag3", "pos_to_neg_corr_lag7")
DISTRIBUTION_GROUPS = ("all", "paycheck_code", "transfer_code", "credit_code", "fee_code")
DISTRIBUTION_METRICS = ("amount_hhi", "normalized_amount_entropy", "top1_amount_share", "top5_amount_share", "relative_median_bin0", "relative_median_bin1", "relative_median_bin2", "relative_median_bin3", "relative_median_bin4", "relative_median_bin5")


def _schema():
    names = []
    for _, window in WINDOWS:
        for group in ("all", *CODE_GROUPS):
            for sign in SIGNS.values():
                names.extend(f"dyn_rhythm_{window}_{group}_{sign}_{metric}" for metric in RHYTHM_METRICS)
        for anchor in ("all", "paycheck_code", "credit_code"):
            for horizon in (1, 3, 7):
                names.extend(f"dyn_response_{window}_{anchor}_{horizon}d_{metric}" for metric in RESPONSE_METRICS)
        names.extend(f"dyn_timing_{window}_{metric}" for metric in TIMING_METRICS)
    for origin in CODE_GROUPS:
        for destination in CODE_GROUPS:
            names.append(f"dyn_transition_{origin}_to_{destination}")
    names.extend(("dyn_transition_eligible_day_pairs", "dyn_transition_mean_day_gap"))
    for group in DISTRIBUTION_GROUPS:
        for sign in SIGNS.values():
            names.extend(f"dyn_distribution_{group}_{sign}_{metric}" for metric in DISTRIBUTION_METRICS)
    return names


def _correlation(x, y):
    if len(x) < 2:
        return np.nan
    x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
    dx, dy = x - np.mean(x), y - np.mean(y)
    denominator = np.sqrt(np.sum(dx * dx) * np.sum(dy * dy))
    return np.sum(dx * dy) / denominator if denominator > 0 else np.nan


def build_dynamics_features(consumers: pd.DataFrame, transactions, threads: int = 1) -> pd.DataFrame:
    """Return fixed numeric features indexed by each full consumer ID, in order.

    ``transactions`` may be a DataFrame, parquet path/glob, or list of paths.
    Learning targets and folds are never accessed. NULL transaction dates are
    excluded; unparseable dates raise. Unsupported categories map to unknown=37.
    """
    if ID not in consumers or "evaluation_date" not in consumers:
        raise ValueError("Consumers require masked_consumer_id and evaluation_date")
    c = consumers[[ID, "evaluation_date"]].copy()
    if c[ID].isna().any() or c[ID].duplicated().any() or not c[ID].map(lambda value: isinstance(value, str)).all():
        raise ValueError("Consumer IDs must be unique non-null strings")
    c["evaluation_date"] = pd.to_datetime(c["evaluation_date"], errors="raise").dt.normalize()
    if c.evaluation_date.isna().any():
        raise ValueError("Missing evaluation_date")
    ids = pd.Index(c[ID], name=ID)
    position = {consumer_id: i for i, consumer_id in enumerate(ids)}
    out = {name: np.full(len(ids), np.nan) for name in _schema()}
    for name in out:
        if name.endswith(("_active_days", "_eligible_anchor_days", "_eligible_day_pairs")):
            out[name][:] = 0.
    con = duckdb.connect()
    # Single-thread execution intentionally overrides the optional upper bound.
    con.execute("SET threads=1")
    con.execute("SET memory_limit='4GB'")
    con.register("consumers_input", c)
    if isinstance(transactions, pd.DataFrame):
        con.register("transactions_input", transactions[[ID, "posted_date", "amount", "category"]])
    else:
        source = [str(path) for path in transactions] if isinstance(transactions, (list, tuple)) else str(transactions)
        con.read_parquet(source).create_view("transactions_input")
    group_case = "CASE " + " ".join(f"WHEN cat IN ({','.join(map(str, values))}) THEN '{name}'" for name, values in CODE_GROUPS.items()) + " ELSE NULL END"
    try:
        con.execute(f"""
            CREATE TEMP TABLE t AS
            WITH available AS (
                SELECT c.masked_consumer_id,
                    date_diff('day',CAST(t.posted_date AS DATE),CAST(c.evaluation_date AS DATE))::INTEGER AS age,
                    CASE WHEN isfinite(CAST(t.amount AS DOUBLE)) THEN CAST(t.amount AS DOUBLE) ELSE NULL END AS amount,
                    CASE WHEN TRY_CAST(t.category AS DOUBLE) BETWEEN 0 AND 36
                        AND TRY_CAST(t.category AS DOUBLE)=floor(TRY_CAST(t.category AS DOUBLE))
                        THEN CAST(t.category AS INTEGER) ELSE 37 END AS cat
                FROM transactions_input t JOIN consumers_input c USING(masked_consumer_id)
                WHERE CAST(t.posted_date AS DATE)<CAST(c.evaluation_date AS DATE)
            )
            SELECT *,abs(amount) AS abs_amount,sign(amount)::INTEGER AS sign,{group_case} AS code_group
            FROM available ORDER BY masked_consumer_id,age,cat,amount
        """)
        rhythm = con.execute("""
            SELECT masked_consumer_id,code_group,sign,age FROM t
                WHERE code_group IS NOT NULL AND sign IN(-1,1)
                GROUP BY masked_consumer_id,code_group,sign,age
            UNION ALL
            SELECT masked_consumer_id,'all' AS code_group,sign,age FROM t
                WHERE sign IN(-1,1) GROUP BY masked_consumer_id,sign,age
            ORDER BY masked_consumer_id,code_group,sign,age
        """).df()
        age_values = rhythm.age.to_numpy()
        for (consumer_id, group, sign), indexes in rhythm.groupby([ID, "code_group", "sign"], sort=False).indices.items():
            i = position[consumer_id]
            ages_all = np.ascontiguousarray(age_values[indexes], dtype=float)
            for window, tag in WINDOWS:
                ages = ages_all if window is None else ages_all[ages_all <= window]
                if not len(ages):
                    continue
                prefix = f"dyn_rhythm_{tag}_{group}_{SIGNS[sign]}_"
                out[prefix + "active_days"][i] = len(ages)
                gaps = np.diff(ages)
                if not len(gaps):
                    continue
                median = np.median(gaps)
                metrics = {
                    "gap_median": median, "gap_std": np.std(gaps),
                    "weekly_gap_fraction": np.mean((gaps >= 6) & (gaps <= 8)),
                    "fortnight_gap_fraction": np.mean((gaps >= 12) & (gaps <= 16)),
                    "monthly_gap_fraction": np.mean((gaps >= 27) & (gaps <= 33)),
                    "latest_completed_gap_ratio": gaps[0] / (np.median(gaps[1:]) + 1.) if len(gaps) > 1 else np.nan,
                    "current_incomplete_gap_ratio": max(ages[0] - 1., 0.) / (median + 1.),
                }
                for metric, value in metrics.items():
                    out[prefix + metric][i] = value
        del rhythm, age_values

        presence = ", ".join(f"max(CASE WHEN code_group='{name}' AND sign IN(-1,1) THEN 1 ELSE 0 END) AS {name}" for name in CODE_GROUPS)
        daily = con.execute(f"""
            SELECT masked_consumer_id,age,
                coalesce(sum(abs_amount ORDER BY cat,amount) FILTER(WHERE sign=1),0.) AS pos,
                coalesce(sum(abs_amount ORDER BY cat,amount) FILTER(WHERE sign=-1),0.) AS neg,
                coalesce(sum(abs_amount ORDER BY cat,amount) FILTER(WHERE sign=1 AND code_group='paycheck_code'),0.) AS paycheck_pos,
                coalesce(sum(abs_amount ORDER BY cat,amount) FILTER(WHERE sign=1 AND code_group='credit_code'),0.) AS credit_pos,
                {presence}
            FROM t GROUP BY masked_consumer_id,age ORDER BY masked_consumer_id,age DESC
        """).df()
        daily_values = daily[["age", "pos", "neg", "paycheck_pos", "credit_pos", *CODE_GROUPS]].to_numpy(dtype=float)
        for consumer_id, indexes in daily.groupby(ID, sort=False).indices.items():
            i = position[consumer_id]
            values = np.ascontiguousarray(daily_values[indexes])
            ages = values[:, 0].astype(int)
            oldest = int(ages.max())
            # Arrays are consumer-local; oldest observed day is the coverage proxy.
            full = np.zeros((oldest, 4), dtype=float)
            full[ages - 1] = values[:, 1:5]
            full = np.ascontiguousarray(full)
            negative_prefix = np.r_[0., np.cumsum(np.ascontiguousarray(full[:, 1]))]
            for window, tag in WINDOWS:
                coverage = oldest if window is None else min(oldest, window)
                observed = np.ascontiguousarray(full[:coverage])
                pos, neg = (np.ascontiguousarray(observed[:, j]) for j in (0, 1))
                positive_ages = np.flatnonzero(pos > 0) + 1
                gap_max = np.max(np.diff(np.r_[0, positive_ages, coverage + 1]) - 1)
                pos_total, neg_total = np.sum(pos), np.sum(neg)
                age_axis = np.arange(1, coverage + 1, dtype=float)
                timing = {
                    "max_no_pos_days": gap_max,
                    "max_no_pos_coverage_fraction": gap_max / coverage,
                    "pos_active_day_fraction": np.mean(pos > 0),
                    "neg_active_day_fraction": np.mean(neg > 0),
                    "both_sign_active_day_fraction": np.mean((pos > 0) & (neg > 0)),
                    "pos_to_neg_centroid_delay_days": np.sum(age_axis * pos) / pos_total - np.sum(age_axis * neg) / neg_total if pos_total > 0 and neg_total > 0 else np.nan,
                }
                for lag in (0, 1, 3, 7):
                    timing[f"pos_to_neg_corr_lag{lag}"] = _correlation(pos[lag:], neg[:-lag] if lag else neg)
                for metric, value in timing.items():
                    out[f"dyn_timing_{tag}_{metric}"][i] = value
                for anchor, column in (("all", 0), ("paycheck_code", 2), ("credit_code", 3)):
                    amounts = np.ascontiguousarray(observed[:, column])
                    all_anchors = np.flatnonzero(amounts > 0) + 1
                    for horizon in (1, 3, 7):
                        eligible = all_anchors[all_anchors > horizon]
                        prefix = f"dyn_response_{tag}_{anchor}_{horizon}d_"
                        out[prefix + "eligible_anchor_days"][i] = len(eligible)
                        out[prefix + "eligible_anchor_fraction"][i] = len(eligible) / len(all_anchors) if len(all_anchors) else np.nan
                        if not len(eligible):
                            continue
                        response = negative_prefix[eligible - 1] - negative_prefix[eligible - horizon - 1]
                        ratio = response / (amounts[eligible - 1] + 1.)
                        out[prefix + "negative_to_anchor_ratio_mean"][i] = np.mean(ratio)
                        out[prefix + "negative_to_anchor_ratio_median"][i] = np.median(ratio)
                        out[prefix + "negative_response_fraction"][i] = np.mean(response > 0)
            if len(ages) > 1:
                gaps = -np.diff(ages)
                eligible = gaps <= 7
                flags = values[:, 5:].astype(bool)
                source, destination = flags[:-1], flags[1:]
                denominator = np.sum(source & eligible[:, None], axis=0)
                numerator = np.sum(source[:, :, None] & destination[:, None, :] & eligible[:, None, None], axis=0)
                conditional = np.divide(numerator, denominator[:, None], out=np.full((len(CODE_GROUPS), len(CODE_GROUPS)), np.nan), where=denominator[:, None] > 0)
                for row, origin in enumerate(CODE_GROUPS):
                    for column, destination_name in enumerate(CODE_GROUPS):
                        out[f"dyn_transition_{origin}_to_{destination_name}"][i] = conditional[row, column]
                out["dyn_transition_eligible_day_pairs"][i] = np.sum(eligible)
                out["dyn_transition_mean_day_gap"][i] = np.mean(gaps[eligible]) if eligible.any() else np.nan
        del daily, daily_values

        selected_groups = ",".join(f"'{group}'" for group in DISTRIBUTION_GROUPS if group != "all")
        amounts = con.execute(f"""
            SELECT masked_consumer_id,code_group,sign,list(abs_amount ORDER BY abs_amount) AS amounts
                FROM t WHERE sign IN(-1,1) AND code_group IN({selected_groups})
                GROUP BY masked_consumer_id,code_group,sign
            UNION ALL
            SELECT masked_consumer_id,'all' AS code_group,sign,list(abs_amount ORDER BY abs_amount) AS amounts
                FROM t WHERE sign IN(-1,1) GROUP BY masked_consumer_id,sign
            ORDER BY masked_consumer_id,code_group,sign
        """).df()
        for consumer_id, group, sign, values in amounts.itertuples(index=False, name=None):
            i = position[consumer_id]
            values = np.ascontiguousarray(values, dtype=float)
            total = np.sum(values)
            shares = values / total
            relative = values / np.median(values)
            bins = np.bincount(np.searchsorted(np.array([.25, .5, 1., 2., 4.]), relative, side="left"), minlength=6) / len(values)
            statistics = {
                "amount_hhi": np.sum(shares * shares),
                "normalized_amount_entropy": -np.sum(shares * np.log(shares)) / np.log(len(values)) if len(values) > 1 else 0.,
                "top1_amount_share": values[-1] / total,
                "top5_amount_share": np.sum(values[-5:]) / total,
                **{f"relative_median_bin{j}": bins[j] for j in range(6)},
            }
            for metric, value in statistics.items():
                out[f"dyn_distribution_{group}_{SIGNS[sign]}_{metric}"][i] = value
        result = pd.DataFrame(out, index=ids).replace([np.inf, -np.inf], np.nan).astype(np.float64)
        assert list(result.columns) == _schema() and result.index.equals(ids)
        return result
    finally:
        con.close()


def dynamics_feature_groups(columns):
    columns = list(columns)
    return {**{family: [col for col in columns if col.startswith(f"dyn_{family}_")] for family in ("rhythm", "response", "timing", "transition", "distribution")}, "all": columns}
