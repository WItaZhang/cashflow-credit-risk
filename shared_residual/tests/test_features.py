"""Synthetic checks for feature availability, alignment and reproducibility."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from shared_residual.features import FEATURE_COLUMNS, FEATURE_SCHEMA, ID, build_feature_frame


def synthetic_inputs():
    consumers = pd.DataFrame({
        ID: ["consumer_b", "consumer_empty", "consumer_a"],
        "evaluation_date": pd.to_datetime(["2024-07-01"] * 3),
        "FPF_TARGET": [1, 0, 0],
        "cv_fold": [2, 1, 0],
        "total_balance": [9e7, 4e8, -2e7],
    })
    rows = []
    # Enough sign/category diversity and repeated events to exercise all blocks.
    for consumer_id, scale in (("consumer_a", 1.), ("consumer_b", 1.7)):
        for j, age in enumerate([1, 2, 7, 8, 14, 15, 21, 28, 30, 31, 42, 60, 90, 120, 180, 365, 400]):
            day = pd.Timestamp("2024-07-01") - pd.Timedelta(days=age)
            rows.extend([
                (consumer_id, day, 1000. * scale, 3),
                (consumer_id, day, -(j + 1) * 11.13 * scale, [0, 10, 23, 31, 14][j % 5]),
                (consumer_id, day, ((-1.) ** j) * 17. * scale, 37),
            ])
    rows.extend([
        ("consumer_a", pd.Timestamp("2024-06-30"), np.nan, 1),
        ("consumer_b", pd.Timestamp("2024-06-30"), np.inf, 3),
        ("consumer_a", pd.Timestamp("2024-06-29"), 0., np.nan),
        ("consumer_a", pd.NaT, 1e15, 3),
    ])
    transactions = pd.DataFrame(rows, columns=[ID, "posted_date", "amount", "category"])
    transactions["total_balance"] = 1e20
    return consumers, transactions


class FeatureContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.consumers, cls.transactions = synthetic_inputs()
        cls.features = build_feature_frame(cls.consumers, cls.transactions)

    def test_full_schema_and_empty_history(self):
        self.assertEqual(self.features.shape, (3, 4670))
        self.assertEqual(tuple(self.features.columns), FEATURE_COLUMNS)
        self.assertEqual(self.features.index.tolist(), self.consumers[ID].tolist())
        self.assertTrue(all(dtype == np.dtype("float64") for dtype in self.features.dtypes))
        self.assertFalse(np.isinf(self.features.to_numpy()).any())
        empty = self.features.loc["consumer_empty"]
        for column in ("basic_n", "basic_has_history", "adv_coverage_has_history", "cyc_coverage_has_history"):
            self.assertEqual(empty[column], 0.)
        self.assertTrue(np.isnan(empty["basic_recency_days"]))
        self.assertEqual(self.features.loc["consumer_a", "basic_n"], 53.)
        self.assertEqual(self.features.loc["consumer_b", "basic_amount_missing"], 1.)
        for token in ("target", "balance", "fold", ID, "evaluation_date"):
            self.assertFalse(any(token in name.lower() for name in self.features.columns))

    def test_same_day_future_and_null_dates_are_excluded(self):
        extra = pd.DataFrame([
            ("consumer_a", "2024-07-01 00:00:00", 1e12, 3),
            ("consumer_b", "2024-07-01 23:59:59", -1e12, 23),
            ("consumer_a", "2025-01-01 00:00:00", 1e14, 5),
            ("consumer_empty", "2024-07-01 00:00:00", 2e14, 3),
            ("consumer_empty", None, 5e14, 3),
            ("not_requested", "2024-06-20 00:00:00", 7e14, 3),
        ], columns=[ID, "posted_date", "amount", "category"])
        extra["posted_date"] = pd.to_datetime(extra["posted_date"])
        result = build_feature_frame(self.consumers, pd.concat([self.transactions, extra], ignore_index=True))
        assert_frame_equal(result, self.features, check_exact=True)

    def test_labels_balances_folds_and_input_objects_do_not_change_features(self):
        consumers = self.consumers.copy(deep=True)
        transactions = self.transactions.copy(deep=True)
        consumers["FPF_TARGET"] = 1 - consumers["FPF_TARGET"]
        consumers["cv_fold"] = 999
        consumers["total_balance"] = -1e25
        transactions["total_balance"] = -1e30
        transactions["FPF_TARGET"] = 99
        consumers_before, transactions_before = consumers.copy(deep=True), transactions.copy(deep=True)
        assert_frame_equal(build_feature_frame(consumers, transactions), self.features, check_exact=True)
        assert_frame_equal(consumers, consumers_before)
        assert_frame_equal(transactions, transactions_before)

    def test_batch_and_row_order_stability(self):
        reordered_consumers = self.consumers.iloc[::-1]
        shuffled_transactions = self.transactions.sample(frac=1., random_state=24).reset_index(drop=True)
        reordered = build_feature_frame(reordered_consumers, shuffled_transactions, threads=2)
        assert_frame_equal(reordered, self.features.iloc[::-1], check_exact=True)
        for row in range(len(self.consumers)):
            consumer = self.consumers.iloc[[row]]
            subset = shuffled_transactions.loc[shuffled_transactions[ID].isin(consumer[ID])]
            alone = build_feature_frame(consumer, subset)
            assert_frame_equal(alone, self.features.loc[consumer[ID]], check_exact=True)

    def test_parquet_glob_matches_dataframe(self):
        with tempfile.TemporaryDirectory() as directory:
            self.transactions.iloc[::2].to_parquet(Path(directory) / "part1.parquet", index=False)
            self.transactions.iloc[1::2].to_parquet(Path(directory) / "part2.parquet", index=False)
            result = build_feature_frame(self.consumers, str(Path(directory) / "part*.parquet"))
        assert_frame_equal(result, self.features, check_exact=True)

    def test_input_validation(self):
        for invalid_id in (None, "consumer_b", 123):
            consumers = self.consumers.copy()
            consumers.loc[2, ID] = invalid_id
            with self.subTest(invalid_id=invalid_id), self.assertRaisesRegex(ValueError, "unique non-null strings"):
                build_feature_frame(consumers, self.transactions)
        consumers = self.consumers.copy()
        consumers.loc[0, "evaluation_date"] = pd.NaT
        with self.assertRaisesRegex(ValueError, "Missing evaluation_date"):
            build_feature_frame(consumers, self.transactions)
        with self.assertRaisesRegex(ValueError, "Missing transaction columns"):
            build_feature_frame(self.consumers, self.transactions.drop(columns="amount"))

    def test_empty_consumer_batch(self):
        result = build_feature_frame(self.consumers.iloc[:0], self.transactions)
        self.assertEqual(result.shape, (0, 4670))
        self.assertEqual(tuple(result.columns), FEATURE_COLUMNS)

    def test_exported_source_checksums_and_schema_digest(self):
        package = Path(__file__).resolve().parents[1]
        provenance = json.loads((package / "source_provenance.json").read_text())
        self.assertEqual(len(provenance["files"]), 5)
        for entry in provenance["files"]:
            payload = (package.parent / entry["exported_relative_path"]).read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), entry["source_sha256"])
            self.assertEqual(entry["source_sha256"], entry["exported_sha256"])
            self.assertTrue(entry["byte_identical"])
        digest = hashlib.sha256("\n".join(FEATURE_COLUMNS).encode()).hexdigest()
        self.assertEqual(digest, FEATURE_SCHEMA["columns_sha256"])


if __name__ == "__main__":
    unittest.main()
