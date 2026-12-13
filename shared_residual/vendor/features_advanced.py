"""Prespecified within-consumer directional, recurring and temporal features.

This module does not import or mutate V1 code. No estimator or across-consumer
statistic is fitted here. See research_v2/docs/features_v2.md for definitions.
"""
from __future__ import annotations

import math
from typing import Iterable

import duckdb
import numpy as np
import pandas as pd

ID = "masked_consumer_id"
FEATURE_VERSION = "individual_behavior_v2"
CATEGORIES = tuple(range(38))
SIGNS = {"pos": 1, "neg": -1}
PERIODS = ((1, 30), (31, 90), (91, 180), (181, 365))
CODE_GROUPS = {
    "paycheck_code": (3, 5),
    "benefit_code": (8, 9),
    "transfer_code": (0, 1),
    "credit_code": (10, 12, 26, 35, 36),
    "fee_code": (23, 25),
    "housing_code": (31, 32, 34),
    "consumption_code": (14, 16, 18, 20, 21),
    "deposit_refund_investment_code": (2, 6, 7),
}


def _aligned(frame, ids):
    return frame.set_index(ID).reindex(ids)


def _wide(frame, ids, column, metric, levels, fill=None):
    result = frame.pivot(index=ID, columns=column, values=metric).reindex(index=ids, columns=levels)
    return result.fillna(fill) if fill is not None else result


def _safe_fraction(numerator, denominator):
    return numerator / np.maximum(denominator, 1.)


def build_advanced_features(consumers: pd.DataFrame, transactions, threads: int = 4) -> pd.DataFrame:
    """Return new fixed numeric columns, indexed in full consumer input order."""
    if ID not in consumers or "evaluation_date" not in consumers:
        raise ValueError("Consumers require masked_consumer_id and evaluation_date")
    c = consumers[[ID, "evaluation_date"]].copy()
    if c[ID].isna().any() or c[ID].duplicated().any():
        raise ValueError("Consumer IDs must be non-null and unique")
    if not c[ID].map(lambda value: isinstance(value, str)).all():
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
    group_case = "CASE " + " ".join(f"WHEN cat IN ({','.join(map(str, values))}) THEN '{name}'" for name, values in CODE_GROUPS.items()) + " ELSE NULL END"
    out = {}
    try:
        con.execute(f"""
            CREATE TEMP TABLE t AS
            WITH available AS (
                SELECT c.masked_consumer_id,
                    date_diff('day', CAST(t.posted_date AS DATE), CAST(c.evaluation_date AS DATE))::INTEGER AS age,
                    CASE WHEN isfinite(CAST(t.amount AS DOUBLE)) THEN CAST(t.amount AS DOUBLE) ELSE NULL END AS amount,
                    CASE WHEN TRY_CAST(t.category AS DOUBLE) BETWEEN 0 AND 36
                         AND TRY_CAST(t.category AS DOUBLE)=floor(TRY_CAST(t.category AS DOUBLE))
                         THEN CAST(t.category AS INTEGER) ELSE 37 END AS cat
                FROM transactions_input t JOIN consumers_input c USING(masked_consumer_id)
                WHERE CAST(t.posted_date AS DATE) < CAST(c.evaluation_date AS DATE)
            )
            SELECT *, abs(amount) AS abs_amount, sign(amount)::INTEGER AS sign, {group_case} AS code_group
            FROM available ORDER BY masked_consumer_id, age, cat, amount
        """)
        con.execute("SET threads=1")
        base = _aligned(con.execute("""
            SELECT masked_consumer_id, max(age)::DOUBLE AS oldest, count(*)::DOUBLE AS n,
                count(*) FILTER(WHERE amount IS NULL)::DOUBLE AS missing_n,
                count(*) FILTER(WHERE amount=0)::DOUBLE AS zero_n
            FROM t GROUP BY masked_consumer_id
        """).df(), ids).fillna(0.)
        oldest = base.oldest.to_numpy()
        out["adv_coverage_observed_history_days"] = oldest
        out["adv_coverage_has_history"] = (base.n.to_numpy() > 0).astype(float)
        out["adv_coverage_missing_amount_fraction"] = _safe_fraction(base.missing_n.to_numpy(), base.n.to_numpy())
        out["adv_coverage_zero_amount_fraction"] = _safe_fraction(base.zero_n.to_numpy(), base.n.to_numpy())

        # Fixed category-sign schema; distinct signs are never mixed for quantiles.
        for window in (90, None):
            tag = "all" if window is None else str(window)
            where = "sign IN (-1,1)" + ("" if window is None else f" AND age <= {window}")
            rows = con.execute(f"""
                SELECT masked_consumer_id, cat, sign, count(*)::DOUBLE AS n,
                    sum(abs_amount) AS abs_sum, avg(abs_amount) AS mean, quantile_cont(abs_amount,0.5) AS median,
                    quantile_cont(abs_amount,0.9) AS q90,
                    stddev_pop(abs_amount)/(avg(abs_amount)+1.0) AS cv,
                    min(age)::DOUBLE AS recency
                FROM t WHERE {where} GROUP BY masked_consumer_id,cat,sign
            """).df()
            coverage = np.maximum(oldest if window is None else np.minimum(oldest, window), 1.)
            for sign_name, sign in SIGNS.items():
                signed = rows.loc[rows.sign == sign]
                for metric in ("n", "abs_sum", "mean", "median", "q90", "cv", "recency"):
                    wide = _wide(signed, ids, "cat", metric, CATEGORIES, 0. if metric in ("n", "abs_sum") else None)
                    for category in CATEGORIES:
                        values = wide[category].to_numpy(dtype=float)
                        out[f"adv_catsign_{tag}_{category:02d}_{sign_name}_{metric}"] = values
                        if metric in ("n", "abs_sum"):
                            out[f"adv_catsign_{tag}_{category:02d}_{sign_name}_{metric}_per_observed_day"] = values / coverage

        # Disjoint windows do not reuse transactions in the change numerator.
        period_stats = []
        for lo, hi in PERIODS:
            tag = f"{lo}_{hi}"
            coverage = np.clip(oldest - lo + 1, 0, hi - lo + 1)
            valid_coverage = np.maximum(coverage, 1.)
            out[f"adv_period_{tag}_covered_days"] = coverage
            out[f"adv_period_{tag}_coverage_fraction"] = coverage / (hi - lo + 1)
            stats = _aligned(con.execute(f"""
                SELECT masked_consumer_id,
                    count(*) FILTER(WHERE sign=1)::DOUBLE AS pos_n,
                    count(*) FILTER(WHERE sign=-1)::DOUBLE AS neg_n,
                    sum(CASE WHEN sign=1 THEN abs_amount ELSE 0 END) AS pos_abs_sum,
                    sum(CASE WHEN sign=-1 THEN abs_amount ELSE 0 END) AS neg_abs_sum
                FROM t WHERE age BETWEEN {lo} AND {hi} GROUP BY masked_consumer_id
            """).df(), ids).fillna(0.)
            derived = {}
            for metric in stats:
                values = stats[metric].to_numpy()
                out[f"adv_period_{tag}_{metric}"] = values
                derived[metric + "_rate"] = values / valid_coverage
                out[f"adv_period_{tag}_{metric}_rate"] = derived[metric + "_rate"]
            signed_total = stats.pos_abs_sum - stats.neg_abs_sum
            abs_total = stats.pos_abs_sum + stats.neg_abs_sum
            derived["net_abs_ratio"] = (signed_total / (abs_total + 1.)).to_numpy()
            out[f"adv_period_{tag}_net_abs_ratio"] = derived["net_abs_ratio"]
            period_stats.append(derived)
            groups = con.execute(f"""
                SELECT masked_consumer_id,code_group,sign,count(*)::DOUBLE AS n,sum(abs_amount ORDER BY age,cat,amount) AS abs_sum
                FROM t WHERE age BETWEEN {lo} AND {hi} AND sign IN (-1,1) AND code_group IS NOT NULL
                GROUP BY masked_consumer_id,code_group,sign
            """).df()
            group_values = {}
            for sign_name, sign in SIGNS.items():
                signed = groups.loc[groups.sign == sign]
                for metric in ("n", "abs_sum"):
                    wide = _wide(signed, ids, "code_group", metric, list(CODE_GROUPS), 0.)
                    for group in CODE_GROUPS:
                        values = wide[group].to_numpy()
                        out[f"adv_group_{tag}_{group}_{sign_name}_{metric}"] = values
                        if metric == "abs_sum":
                            group_values[(group, sign_name)] = values
                            out[f"adv_group_{tag}_{group}_{sign_name}_amount_rate"] = values / valid_coverage
                            out[f"adv_group_{tag}_{group}_{sign_name}_amount_share"] = values / (stats[f"{sign_name}_abs_sum"].to_numpy() + 1.)
            denominator = group_values[("paycheck_code", "pos")] + 1.
            for group, sign_name in (("credit_code", "pos"), ("credit_code", "neg"), ("transfer_code", "pos"), ("fee_code", "neg"), ("housing_code", "neg"), ("consumption_code", "neg")):
                out[f"adv_group_ratio_{tag}_{group}_{sign_name}_to_paycheck_pos"] = group_values[(group, sign_name)] / denominator
            for group in ("paycheck_code", "benefit_code"):
                out[f"adv_group_ratio_{tag}_{group}_pos_to_all_neg"] = group_values[(group, "pos")] / (stats.neg_abs_sum.to_numpy() + 1.)
        for number in range(len(PERIODS) - 1):
            newer, older = period_stats[number], period_stats[number + 1]
            for metric in newer:
                out[f"adv_nonoverlap_change_p{number}_p{number+1}_{metric}"] = newer[metric] - older[metric]
                if metric != "net_abs_ratio":
                    out[f"adv_nonoverlap_ratio_p{number}_p{number+1}_{metric}"] = newer[metric] / (np.abs(older[metric]) + 1.)

        global_sign_windows = {}
        for window in (90, 180, None):
            tag = "all" if window is None else str(window)
            where = "" if window is None else f"WHERE age <= {window}"
            rows = _aligned(con.execute(f"""
                SELECT masked_consumer_id,
                    count(*) FILTER(WHERE sign=1)::DOUBLE AS pos_n,
                    count(*) FILTER(WHERE sign=-1)::DOUBLE AS neg_n,
                    sum(CASE WHEN sign=1 THEN abs_amount ELSE 0 END) AS pos_abs_sum,
                    sum(CASE WHEN sign=-1 THEN abs_amount ELSE 0 END) AS neg_abs_sum
                FROM t {where} GROUP BY masked_consumer_id
            """).df(), ids).fillna(0.)
            coverage = np.maximum(oldest if window is None else np.minimum(oldest, window), 1.)
            global_sign_windows[tag] = {metric: rows[metric].to_numpy() / coverage for metric in rows}
        for recent in ("90", "180"):
            for metric in global_sign_windows[recent]:
                r, a = global_sign_windows[recent][metric], global_sign_windows["all"][metric]
                out[f"adv_coverage_rate_ratio_{recent}_all_{metric}"] = r / (a + 1.)
                out[f"adv_coverage_rate_delta_{recent}_all_{metric}"] = r - a

        # Opposite signs with identical amounts are only potential cancellation.
        # Event-presence within +/-3d does not claim one-to-one transaction links.
        con.execute("""CREATE TEMP TABLE amount_dates AS
            SELECT masked_consumer_id,sign,abs_amount,age,count(*)::DOUBLE AS n
            FROM t WHERE sign IN(-1,1) GROUP BY masked_consumer_id,sign,abs_amount,age
            ORDER BY masked_consumer_id,sign,abs_amount,age""")
        for window in (90, 365, None):
            tag = "all" if window is None else str(window)
            clause = "" if window is None else f"WHERE age<={window}"
            rows = _aligned(con.execute(f"""
                WITH keys AS (
                    SELECT masked_consumer_id,abs_amount,
                        sum(CASE WHEN sign=1 THEN n ELSE 0 END) AS pos_n,
                        sum(CASE WHEN sign=-1 THEN n ELSE 0 END) AS neg_n
                    FROM amount_dates {clause} GROUP BY masked_consumer_id,abs_amount
                )
                SELECT masked_consumer_id,
                    sum(2*least(pos_n,neg_n))/sum(pos_n+neg_n) AS matched_event_fraction_upper_bound,
                    sum(2*least(pos_n,neg_n)*abs_amount)/(sum((pos_n+neg_n)*abs_amount)+1.) AS matched_amount_fraction_upper_bound,
                    sum(least(pos_n,neg_n))/greatest(sum(pos_n),1.) AS pos_event_match_fraction,
                    sum(least(pos_n,neg_n))/greatest(sum(neg_n),1.) AS neg_event_match_fraction,
                    avg(CASE WHEN pos_n>0 AND neg_n>0 THEN 1.0 ELSE 0.0 END) AS both_sign_amount_key_fraction,
                    sum((pos_n-least(pos_n,neg_n))*abs_amount)/(sum((neg_n-least(pos_n,neg_n))*abs_amount)+1.) AS unmatched_pos_neg_amount_ratio
                FROM keys GROUP BY masked_consumer_id
            """).df(), ids).fillna(0.)
            for metric in rows:
                out[f"adv_offset_{tag}_{metric}"] = rows[metric].to_numpy()
            # Both sides must lie in the selected window.
            rows = con.execute(f"""
                WITH events AS (SELECT * FROM amount_dates {clause}),
                nearby AS (
                    SELECT l.*,EXISTS(SELECT 1 FROM events r WHERE r.masked_consumer_id=l.masked_consumer_id
                        AND r.abs_amount=l.abs_amount AND r.sign=-l.sign AND abs(r.age-l.age)<=3) AS has_opposite
                    FROM events l
                )
                SELECT masked_consumer_id,sign,
                    sum(CASE WHEN has_opposite THEN n ELSE 0 END)/sum(n) AS event_fraction,
                    sum(CASE WHEN has_opposite THEN n*abs_amount ELSE 0 END)/(sum(n*abs_amount)+1.) AS amount_fraction
                FROM nearby GROUP BY masked_consumer_id,sign
            """).df()
            for sign_name, sign in SIGNS.items():
                signed = _aligned(rows.loc[rows.sign==sign].drop(columns="sign"), ids).fillna(0.)
                for metric in signed:
                    out[f"adv_offset_{tag}_near3d_{sign_name}_{metric}"] = signed[metric].to_numpy()

        # Repeated amounts do not use a population-derived threshold.
        for name, amount_key in (("exact", "abs_amount"), ("unit1", "round(abs_amount,0)"), ("unit10", "10*round(abs_amount/10,0)")):
            con.execute(f"""CREATE OR REPLACE TEMP TABLE repeat_events AS
                SELECT masked_consumer_id,sign,age,abs_amount,{amount_key} AS amount_key
                FROM t WHERE sign IN (-1,1) ORDER BY masked_consumer_id,sign,amount_key,age,abs_amount""")
            groups = con.execute("""
                WITH amounts AS (
                    SELECT masked_consumer_id,sign,amount_key,count(*)::DOUBLE AS n,sum(abs_amount) AS amount
                    FROM repeat_events GROUP BY masked_consumer_id,sign,amount_key
                )
                SELECT masked_consumer_id,sign,count(*)::DOUBLE AS distinct_keys,
                    sum(CASE WHEN n>=2 THEN n ELSE 0 END)/sum(n) AS repeated_event_fraction,
                    count(*) FILTER(WHERE n>=3)::DOUBLE AS keys_at_least_three,
                    max(n)/sum(n) AS largest_key_event_fraction,
                    sum(CASE WHEN n>=2 THEN amount ELSE 0 END)/(sum(amount)+1.) AS repeated_amount_fraction
                FROM amounts GROUP BY masked_consumer_id,sign
            """).df()
            intervals = con.execute("""
                WITH gaps AS (
                    SELECT masked_consumer_id,sign,
                        age-lag(age) OVER(PARTITION BY masked_consumer_id,sign,amount_key ORDER BY age,abs_amount) AS gap
                    FROM repeat_events
                )
                SELECT masked_consumer_id,sign,
                    avg(gap) FILTER(WHERE gap>0) AS positive_gap_mean,
                    stddev_pop(gap ORDER BY gap) FILTER(WHERE gap>0) AS positive_gap_std,
                    quantile_cont(gap,0.5) FILTER(WHERE gap>0) AS positive_gap_median,
                    avg(CASE WHEN gap=0 THEN 1.0 ELSE 0.0 END) FILTER(WHERE gap IS NOT NULL) AS zero_gap_fraction,
                    avg(CASE WHEN gap BETWEEN 6 AND 8 THEN 1.0 ELSE 0.0 END) FILTER(WHERE gap>0) AS weekly_gap_fraction,
                    avg(CASE WHEN gap BETWEEN 12 AND 16 THEN 1.0 ELSE 0.0 END) FILTER(WHERE gap>0) AS fortnight_gap_fraction,
                    avg(CASE WHEN gap BETWEEN 27 AND 33 THEN 1.0 ELSE 0.0 END) FILTER(WHERE gap>0) AS monthly_gap_fraction
                FROM gaps GROUP BY masked_consumer_id,sign
            """).df()
            for sign_name, sign in SIGNS.items():
                for frame, fill in ((groups, 0.), (intervals, None)):
                    aligned = _aligned(frame.loc[frame.sign == sign].drop(columns="sign"), ids)
                    if fill is not None:
                        aligned = aligned.fillna(fill)
                    for metric in aligned:
                        out[f"adv_repeat_{name}_{sign_name}_{metric}"] = aligned[metric].to_numpy()

        code_repeat = con.execute("""
            WITH amounts AS (
                SELECT masked_consumer_id,code_group,sign,abs_amount,count(*)::DOUBLE AS n
                FROM t WHERE sign IN (-1,1) AND code_group IS NOT NULL
                GROUP BY masked_consumer_id,code_group,sign,abs_amount
            )
            SELECT masked_consumer_id,code_group,sign,count(*)::DOUBLE AS distinct_keys,
                sum(CASE WHEN n>=2 THEN n ELSE 0 END)/sum(n) AS repeated_event_fraction,
                max(n)/sum(n) AS largest_key_event_fraction,
                sum(CASE WHEN n>=2 THEN abs_amount*n ELSE 0 END ORDER BY abs_amount)/(sum(abs_amount*n ORDER BY abs_amount)+1.) AS repeated_amount_fraction
            FROM amounts GROUP BY masked_consumer_id,code_group,sign
        """).df()
        for sign_name, sign in SIGNS.items():
            frame = code_repeat.loc[code_repeat.sign == sign]
            for metric in ("distinct_keys", "repeated_event_fraction", "largest_key_event_fraction", "repeated_amount_fraction"):
                wide = _wide(frame, ids, "code_group", metric, list(CODE_GROUPS), 0.)
                for group in CODE_GROUPS:
                    out[f"adv_group_repeat_{group}_{sign_name}_{metric}"] = wide[group].to_numpy()

        con.execute("""CREATE TEMP TABLE daily AS
            SELECT masked_consumer_id,age,count(*)::DOUBLE AS n,
                sum(CASE WHEN sign=1 THEN abs_amount ELSE 0 END ORDER BY cat,amount) AS pos,
                sum(CASE WHEN sign=-1 THEN abs_amount ELSE 0 END ORDER BY cat,amount) AS neg,
                coalesce(sum(amount ORDER BY cat,amount),0.) AS net
            FROM t GROUP BY masked_consumer_id,age ORDER BY masked_consumer_id,age""")
        coverage365 = np.minimum(oldest, 365.)
        for width in (7, 14, 30):
            count = math.ceil(365 / width)
            rows = con.execute(f"""SELECT masked_consumer_id,((age-1)//{width})::INTEGER AS bin,
                sum(n) AS n,sum(pos) AS pos,sum(neg) AS neg,sum(net) AS net
                FROM daily WHERE age<=365 GROUP BY masked_consumer_id,bin""").df()
            covered_days = np.clip(coverage365[:, None] - np.arange(count)[None, :] * width, 0., float(width))
            observed = covered_days > 0
            obs_n = observed.sum(axis=1)
            out[f"adv_stability_{width}d_observed_bins"] = obs_n.astype(float)
            out[f"adv_stability_{width}d_unobserved_bin_fraction"] = 1. - obs_n / count
            out[f"adv_stability_{width}d_covered_days"] = coverage365
            for metric in ("n", "pos", "neg", "net"):
                values = np.ascontiguousarray(_wide(rows, ids, "bin", metric, list(range(count)), 0.).to_numpy(dtype=float))
                values = values / np.maximum(covered_days, 1.)
                denom = np.maximum(obs_n, 1)
                mean = np.sum(values * observed, axis=1) / denom
                centered = values - mean[:, None]
                variance = np.sum(centered**2 * observed, axis=1) / denom
                std = np.sqrt(variance)
                minimum = np.min(np.where(observed, values, np.inf), axis=1)
                maximum = np.max(np.where(observed, values, -np.inf), axis=1)
                minimum[obs_n == 0] = np.nan
                maximum[obs_n == 0] = np.nan
                zero = np.sum((values == 0) & observed, axis=1) / denom
                # Compare each consumer's own observed range halves, not padding.
                recent = observed & (np.arange(count)[None, :] < np.ceil(obs_n[:, None] / 2.))
                earlier = observed & ~recent
                delta = np.sum(values * recent, axis=1) / np.maximum(recent.sum(axis=1), 1) - np.sum(values * earlier, axis=1) / np.maximum(earlier.sum(axis=1), 1)
                delta[obs_n < 2] = np.nan
                pair = observed[:, 1:] & observed[:, :-1]
                pair_n = pair.sum(axis=1)
                left, right = values[:, :-1], values[:, 1:]
                lm = np.sum(left * pair, axis=1) / np.maximum(pair_n, 1)
                rm = np.sum(right * pair, axis=1) / np.maximum(pair_n, 1)
                ld, rd = left - lm[:, None], right - rm[:, None]
                covariance = np.sum(ld * rd * pair, axis=1)
                corr_denom = np.sqrt(np.sum(ld**2 * pair, axis=1) * np.sum(rd**2 * pair, axis=1))
                corr = np.divide(covariance, corr_denom, out=np.full(len(ids), np.nan), where=(corr_denom > 0) & (pair_n >= 2))
                statistics = {"mean_rate": mean, "std_rate": std, "cv_rate": std / (np.abs(mean) + 1.), "min_rate": minimum, "max_rate": maximum, "zero_observed_bin_fraction": zero, "lag1_correlation": corr, "recent_half_rate_delta": delta}
                for stat, val in statistics.items():
                    out[f"adv_stability_{width}d_{metric}_{stat}"] = val

        # One-dimensional per-consumer cumsums avoid SQL window segment-tree
        # floating association changing when the batch composition changes.
        daily = con.execute("SELECT masked_consumer_id,age,pos,neg,net FROM daily ORDER BY masked_consumer_id,age DESC").df()
        grouped_rows = daily.groupby(ID, sort=False).indices
        consumer_position = {consumer_id: i for i, consumer_id in enumerate(ids)}
        values_all = daily[["age", "pos", "neg", "net"]].to_numpy(dtype=float)
        path_metrics = ("active_days", "negative_net_active_day_fraction", "total_abs_amount", "max_drawdown", "cumulative_peak", "cumulative_min", "cumulative_terminal", "cumulative_negative_active_day_fraction", "max_active_day_gap", "mean_active_day_gap", "max_drawdown_abs_ratio", "terminal_drawdown_abs_ratio", "longest_negative_calendar_day_run", "mean_negative_calendar_day_run")
        for window in (90, 365, None):
            tag = "all" if window is None else str(window)
            outputs = {metric: np.full(len(ids), np.nan) for metric in path_metrics}
            for metric in ("active_days", "longest_negative_calendar_day_run", "mean_negative_calendar_day_run"):
                outputs[metric][:] = 0.
            for consumer_id, positions in grouped_rows.items():
                arr = np.ascontiguousarray(values_all[positions])
                if window is not None:
                    arr = arr[arr[:, 0] <= window]
                if not len(arr):
                    continue
                i = consumer_position[consumer_id]
                age, pos, neg, net = (np.ascontiguousarray(arr[:, j]) for j in range(4))
                cumulative = np.cumsum(net)
                peak = np.maximum.accumulate(np.r_[0., cumulative])[1:]
                total = np.sum(pos + neg)
                drawdown = np.max(peak - cumulative)
                gaps = -np.diff(age)
                negative_age = age[net < 0]
                runs = np.diff(np.r_[0, np.flatnonzero(np.diff(negative_age) != -1) + 1, len(negative_age)]) if len(negative_age) else np.array([0.])
                row = {
                    "active_days": len(arr), "negative_net_active_day_fraction": np.mean(net < 0),
                    "total_abs_amount": total, "max_drawdown": drawdown,
                    "cumulative_peak": np.max(peak), "cumulative_min": min(0., np.min(cumulative)),
                    "cumulative_terminal": cumulative[-1], "cumulative_negative_active_day_fraction": np.mean(cumulative < 0),
                    "max_active_day_gap": np.max(gaps) if len(gaps) else np.nan,
                    "mean_active_day_gap": np.mean(gaps) if len(gaps) else np.nan,
                    "max_drawdown_abs_ratio": drawdown / (total + 1.),
                    "terminal_drawdown_abs_ratio": (np.max(peak) - cumulative[-1]) / (total + 1.),
                    "longest_negative_calendar_day_run": np.max(runs), "mean_negative_calendar_day_run": np.mean(runs),
                }
                for metric, value in row.items():
                    outputs[metric][i] = value
            for metric, values in outputs.items():
                out[f"adv_path_{tag}_{metric}"] = values
        result = pd.DataFrame(out, index=ids).replace([np.inf, -np.inf], np.nan).astype(np.float64)
        if not result.index.equals(ids) or len(result) != len(c):
            raise AssertionError("Consumer alignment changed")
        if result.columns.duplicated().any():
            raise AssertionError("Duplicate feature names")
        return result
    finally:
        con.close()


def advanced_feature_groups(columns: Iterable[str]) -> dict[str, list[str]]:
    columns = list(columns)
    families = {
        "directional_category": ("adv_catsign_",),
        "nonoverlap_groups": ("adv_period_", "adv_group_", "adv_nonoverlap_"),
        "recurrence": ("adv_repeat_", "adv_group_repeat_"),
        "potential_offset": ("adv_offset_",),
        "observed_stability": ("adv_coverage_", "adv_stability_", "adv_path_"),
    }
    result = {name: [c for c in columns if c.startswith(prefixes)] for name, prefixes in families.items()}
    # Group recurrence belongs only in recurrence, not the disjoint group family.
    result["nonoverlap_groups"] = [c for c in result["nonoverlap_groups"] if not c.startswith("adv_group_repeat_")]
    result["all"] = columns
    return result
