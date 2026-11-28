"""Data-loading, schema and invariant tests."""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path

from dashboard.config import EVAL_DIR, EXPERIMENTS, EXPERIMENT_BY_KEY, REQUIRED_METRIC_COLUMNS, RUNS_DIR
from dashboard.data import loader
from dashboard.data.errors import DashboardDataError

EXPECTED_EPOCHS = {"E1": 50, "E2": 45, "E3": 30, "E4_L3": 19, "E5": 30, "E6_L3": 12}


class DashboardLoadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = loader.load_dashboard()

    # ------------------------------------------------------------- registry

    def test_registry_has_exactly_six_official_experiments(self) -> None:
        self.assertEqual(len(EXPERIMENTS), 6)
        self.assertEqual(tuple(self.data.runs), tuple(EXPECTED_EPOCHS))

    def test_run_and_eval_directories_exist(self) -> None:
        for spec in EXPERIMENTS:
            self.assertTrue((RUNS_DIR / spec.run_dir).is_dir(), spec.run_dir)
            self.assertTrue((EVAL_DIR / spec.key).is_dir(), spec.key)

    # ---------------------------------------------------------------- runs

    def test_epoch_counts(self) -> None:
        for key, expected in EXPECTED_EPOCHS.items():
            self.assertEqual(self.data.runs[key].epochs, expected, key)

    def test_epochs_are_contiguous(self) -> None:
        for run in self.data.runs.values():
            self.assertEqual(run.metrics["epoch"].tolist(), list(range(1, run.epochs + 1)))

    def test_best_epoch_is_minimum_validation_loss(self) -> None:
        for key, run in self.data.runs.items():
            argmin = int(run.metrics.loc[run.metrics["val_loss"].idxmin(), "epoch"])
            self.assertEqual(run.best_epoch, argmin, key)
            self.assertEqual(int(run.best_checkpoint["epoch"]), argmin, key)
            self.assertAlmostEqual(
                float(run.best_checkpoint["best_val_loss"]),
                float(run.metrics["val_loss"].min()),
                delta=1e-6,
                msg=key,
            )

    def test_required_metric_columns_present(self) -> None:
        for run in self.data.runs.values():
            for column in REQUIRED_METRIC_COLUMNS:
                self.assertIn(column, run.metrics.columns, f"{run.spec.key}:{column}")

    def test_e1_has_no_ram_or_disk_measurements(self) -> None:
        run = self.data.runs["E1"]
        self.assertFalse(run.has_ram)
        self.assertFalse(run.has_disk)
        self.assertIsNone(run.peak_ram_gib)
        self.assertIsNone(run.min_disk_free_gib)
        self.assertNotIn("ram_used_gib", run.metrics.columns)
        self.assertNotIn("disk_free_gib", run.metrics.columns)

    def test_e2_to_e6_record_ram_and_disk(self) -> None:
        for key in ("E2", "E3", "E4_L3", "E5", "E6_L3"):
            run = self.data.runs[key]
            self.assertTrue(run.has_ram, key)
            self.assertTrue(run.has_disk, key)
            self.assertIsNotNone(run.peak_ram_gib, key)
            self.assertIsNotNone(run.min_disk_free_gib, key)

    def test_backbone_learning_rate_only_for_two_group_runs(self) -> None:
        with_backbone = {key for key, run in self.data.runs.items() if run.has_lr_backbone}
        self.assertEqual(with_backbone, {"E4_L3", "E6_L3"})

    def test_config_hashes_are_pinned_and_match_evaluations(self) -> None:
        for key, run in self.data.runs.items():
            self.assertEqual(run.config["_hash"], run.best_checkpoint["config_hash"], key)
            self.assertEqual(run.config["_hash"], self.data.tests[key].raw["config_hash"], key)

    def test_test_checkpoint_is_the_selected_best_epoch(self) -> None:
        for key, test in self.data.tests.items():
            self.assertEqual(test.epoch, self.data.runs[key].best_epoch, key)

    def test_class_order_matches_manifest(self) -> None:
        expected = self.data.dataset.classes
        self.assertEqual(len(expected), 101)
        for key, test in self.data.tests.items():
            self.assertEqual(test.class_names, expected, key)

    # ------------------------------------------------------------ monitors

    def test_monitor_coverage(self) -> None:
        for run in self.data.runs.values():
            self.assertIsNotNone(run.monitor, run.spec.key)
        self.assertIn("Partial coverage", self.data.runs["E1"].monitor_note)
        self.assertIn("Full-run", self.data.runs["E6_L3"].monitor_note)

    def test_wall_clock_is_derived_and_plausible(self) -> None:
        for key, run in self.data.runs.items():
            self.assertIsNotNone(run.wall_clock, key)
            self.assertGreater(run.wall_clock.seconds, run.training_seconds * 0.95, key)
        self.assertIn("queue.log", self.data.runs["E2"].wall_clock.source)
        self.assertIn("run metadata", self.data.runs["E1"].wall_clock.source)

    # ------------------------------------------------------------- failures

    def test_missing_run_directory_raises(self) -> None:
        broken = dataclasses.replace(EXPERIMENT_BY_KEY["E1"], run_dir="__missing_run__")
        with self.assertRaises(DashboardDataError):
            loader.load_run(broken)

    def test_malformed_metrics_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "metrics.csv").write_text("epoch,val_loss\n1,1.0\n", encoding="utf-8")
            with self.assertRaises(DashboardDataError) as context:
                loader.read_metrics(path)
            self.assertIn("missing required columns", str(context.exception))

    def test_non_contiguous_epochs_raise(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            header = ",".join(REQUIRED_METRIC_COLUMNS)
            rows = [
                "1,1,4.0,0.1,100,100,3.5,0.15,0.4,0.1,10,110,0.001,3.5,1,0,100,200,80,5",
                "3,2,3.0,0.2,100,100,3.0,0.25,0.5,0.2,10,110,0.001,3.0,1,0,100,200,80,5",
            ]
            (path / "metrics.csv").write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
            with self.assertRaises(DashboardDataError) as context:
                loader.read_metrics(path)
            self.assertIn("1..N", str(context.exception))

    def test_dataset_summary_counts(self) -> None:
        dataset = self.data.dataset
        self.assertEqual(dataset.counts, {"train": 68_175, "val": 7_575, "test": 25_250})
        self.assertEqual(dataset.total, 101_000)
        self.assertEqual(len(dataset.classes), 101)
        for split, expected in (("train", 675), ("val", 75), ("test", 250)):
            self.assertEqual(set(dataset.per_class[split].values()), {expected})


if __name__ == "__main__":
    unittest.main()
