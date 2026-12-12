"""Integrity tests verifying split hygiene, paired evaluation, and metric math."""

import json
import math
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


class TestExperimentIntegrity(unittest.TestCase):
    def test_splits_disjoint_and_balanced(self) -> None:
        with open(ROOT / "splits.json", "r", encoding="utf-8") as f:
            splits = json.load(f)

        train_idx = set(splits["train_indices"])
        val_idx = set(splits["val_indices"])
        test_idx = set(splits["test_indices"])

        self.assertEqual(len(train_idx), 5000)
        self.assertEqual(len(val_idx), 1000)
        self.assertEqual(len(test_idx), 1000)
        self.assertTrue(train_idx.isdisjoint(val_idx), "Train and validation indices overlap")

        counts = splits["actual_counts"]
        self.assertTrue(all(v == 500 for v in counts["train_per_class"].values()))
        self.assertTrue(all(v == 100 for v in counts["val_per_class"].values()))
        self.assertTrue(all(v == 100 for v in counts["test_per_class"].values()))

    def test_paired_results_and_summary_match(self) -> None:
        with open(ROOT / "splits.json", "r", encoding="utf-8") as f:
            splits = json.load(f)
        with open(ROOT / "experiment_config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)

        cutoff = cfg["frozen_cutoff"]
        results = pd.read_csv(ROOT / "results.csv")
        summary = pd.read_csv(ROOT / "summary_metrics.csv")

        expected_test_ids = sorted(splits["test_indices"])
        self.assertEqual(len(results), 3000)
        self.assertEqual(set(results["condition"]), {"Clean", "Light blur", "Strong blur"})

        for cond in ["Clean", "Light blur", "Strong blur"]:
            sub = results[results["condition"] == cond]
            self.assertEqual(sorted(sub["image_id"].tolist()), expected_test_ids)
            self.assertTrue(((sub["top_score"] >= cutoff) == sub["answered"]).all())

            row = summary[summary["Condition"] == cond].iloc[0]
            self.assertAlmostEqual(row["Always-predict error"], (~sub["correct"]).mean(), places=6)
            self.assertAlmostEqual(row["Coverage at fixed cutoff"], sub["answered"].mean(), places=6)
            answered_sub = sub[sub["answered"]]
            expected_sel_err = (~answered_sub["correct"]).mean() if len(answered_sub) > 0 else float("nan")
            if math.isnan(expected_sel_err):
                self.assertTrue(math.isnan(row["Error among answers"]))
            else:
                self.assertAlmostEqual(row["Error among answers"], expected_sel_err, places=6)
            self.assertEqual(int(row["Answered and wrong"]), int((sub["answered"] & (~sub["correct"])).sum()))


if __name__ == "__main__":
    unittest.main()
