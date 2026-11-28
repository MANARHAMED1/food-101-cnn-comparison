"""Read-only guarantees: no torch, no protected-tree modification."""

from __future__ import annotations

import csv
import sys
import unittest

from dashboard.config import EXPERIMENTS, EXPERIMENT_BY_KEY, SPLITS_CSV
from dashboard.data import loader
from dashboard.data.integrity import (
    checkpoint_hash_report,
    compare_snapshots,
    snapshot,
)
from dashboard.data.models import DashboardData


class ReadOnlyTests(unittest.TestCase):
    def test_protected_tree_unchanged_by_full_load(self) -> None:
        before = snapshot()
        self.assertGreater(len(before), 100, "snapshot should cover the protected tree")
        data = loader.load_dashboard()
        self.assertIsInstance(data, DashboardData)
        after = snapshot()
        self.assertEqual(
            compare_snapshots(before, after),
            {"added": [], "removed": [], "changed": []},
        )

    def test_no_torch_import(self) -> None:
        loader.load_dashboard()
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("torchvision", sys.modules)
        self.assertNotIn("food101.models", sys.modules)
        self.assertNotIn("food101.training", sys.modules)

    def test_registry_is_exactly_the_six_official_runs(self) -> None:
        self.assertEqual(len(EXPERIMENTS), 6)
        self.assertEqual(len({spec.run_dir for spec in EXPERIMENTS}), 6)
        self.assertEqual(len({spec.key for spec in EXPERIMENTS}), 6)

    def test_recorded_checkpoint_hashes_still_match(self) -> None:
        rows = checkpoint_hash_report(EXPERIMENT_BY_KEY["E6_L3"])
        self.assertEqual({row["file"] for row in rows}, {"best.pt", "last.pt"})
        for row in rows:
            self.assertTrue(row["match"], row)
            self.assertEqual(len(row["current"]), 64)

    def test_sample_grid_uses_training_split_only(self) -> None:
        items = loader.load_sample_grid()
        self.assertTrue(items)
        selected = {item["relpath"] for item in items}
        splits = {}
        with open(SPLITS_CSV, "r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["relpath"] in selected:
                    splits[row["relpath"]] = row["split"]
        self.assertEqual(set(splits), selected)
        self.assertEqual(set(splits.values()), {"train"})

    def test_resolution_profile_is_measured(self) -> None:
        profile = loader.load_resolution_profile()
        self.assertTrue(profile)
        self.assertEqual(profile["n"], 101_000)
        self.assertGreater(profile["short_median"], 0)


if __name__ == "__main__":
    unittest.main()
