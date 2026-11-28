"""Metric, confusion-matrix and per-class consistency tests."""

from __future__ import annotations

import unittest

import numpy as np

from dashboard.config import N_TEST, REPORT_TEST_METRICS, REPORT_TOLERANCE
from dashboard.data import loader
from dashboard.data.models import DatasetSummary
from dashboard.data.metrics_ref import metrics_from_confusion


class MetricConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = loader.load_dashboard()

    # -------------------------------------------------------- confusion matrix

    def test_confusion_matrix_shape_dtype_and_total(self) -> None:
        for key, test in self.data.tests.items():
            self.assertEqual(test.cm.shape, (101, 101), key)
            self.assertTrue(np.issubdtype(test.cm.dtype, np.integer), key)
            self.assertEqual(int(test.cm.sum()), N_TEST, key)

    def test_npy_matrix_matches_json_matrix(self) -> None:
        for key, test in self.data.tests.items():
            json_matrix = np.asarray(test.raw["confusion_matrix"], dtype=np.int64)
            self.assertTrue(np.array_equal(json_matrix, test.cm), key)

    def test_recomputed_metrics_match_stored_values(self) -> None:
        for key, test in self.data.tests.items():
            recomputed = metrics_from_confusion(test.cm)
            for metric in ("top1", "macro_f1", "macro_precision", "macro_recall"):
                self.assertAlmostEqual(
                    float(test.metrics[metric]),
                    float(recomputed[metric]),
                    places=12,
                    msg=f"{key}:{metric}",
                )
            for metric in ("per_class_precision", "per_class_recall", "per_class_f1", "per_class_support"):
                self.assertTrue(
                    np.allclose(
                        np.asarray(test.metrics[metric], dtype=float),
                        np.asarray(recomputed[metric], dtype=float),
                        atol=1e-12,
                        rtol=0.0,
                    ),
                    f"{key}:{metric}",
                )

    def test_per_class_frame_matches_arrays(self) -> None:
        for key, test in self.data.tests.items():
            frame = test.per_class
            self.assertEqual(len(frame), 101, key)
            self.assertTrue(np.allclose(frame["precision"], test.metrics["per_class_precision"]))
            self.assertTrue(np.allclose(frame["recall"], test.metrics["per_class_recall"]))
            self.assertTrue(np.allclose(frame["f1"], test.metrics["per_class_f1"]))
            self.assertTrue(np.array_equal(frame["support"].to_numpy(), np.asarray(test.metrics["per_class_support"])))
            self.assertEqual(int(frame["support"].sum()), N_TEST, key)
            self.assertTrue(np.array_equal(frame["support"].to_numpy(), test.cm.sum(axis=1)), key)

    # ------------------------------------------------------------ predictions

    def test_predictions_reproduce_top1_and_top5(self) -> None:
        for key, test in self.data.tests.items():
            frame = loader.load_predictions(test.spec, test)
            self.assertEqual(len(frame), N_TEST, key)

            top1 = float(frame["correct"].mean())
            self.assertAlmostEqual(top1, test.top1, places=12, msg=key)

            class_to_label = {name: index for index, name in enumerate(test.class_names)}
            hits = []
            for names, label in zip(frame["top5_classes"].fillna("").str.split("|"), frame["label"].astype(int)):
                hits.append(any(class_to_label.get(name, -1) == label for name in names))
            top5 = float(np.mean(hits))
            self.assertAlmostEqual(top5, test.top5, places=12, msg=key)

            self.assertEqual(int(np.trace(test.cm)), int(frame["correct"].sum()), key)

    # ---------------------------------------------------------- report values

    def test_test_metrics_match_final_evaluation_report(self) -> None:
        for key, expected in REPORT_TEST_METRICS.items():
            test = self.data.tests[key]
            for metric in ("loss", "top1", "top5", "macro_f1"):
                self.assertLessEqual(
                    abs(getattr(test, metric) - expected[metric]),
                    REPORT_TOLERANCE,
                    msg=f"{key}:{metric} stored={getattr(test, metric)} report={expected[metric]}",
                )

    def test_integrity_recorded_metrics_match_evaluation(self) -> None:
        for key, test in self.data.tests.items():
            recorded = test.raw["metrics"]
            self.assertEqual(recorded["n"], test.n, key)
            for metric in ("loss", "top1", "top5", "macro_f1"):
                self.assertAlmostEqual(float(recorded[metric]), getattr(test, metric), places=12, msg=key)

    # ------------------------------------------------------- validation source

    def test_validation_best_row_matches_summary_history(self) -> None:
        for key, run in self.data.runs.items():
            history = run.summary["history"]
            entry = next(row for row in history if int(row["epoch"]) == run.best_epoch)
            for column in ("val_loss", "val_top1", "val_top5", "val_macro_f1"):
                self.assertAlmostEqual(
                    float(entry[column]),
                    float(run.best_row[column]),
                    delta=1e-9,
                    msg=f"{key}:{column}",
                )

    def test_selected_model_has_lowest_validation_loss(self) -> None:
        losses = {key: float(run.summary["best_val_loss"]) for key, run in self.data.runs.items()}
        self.assertEqual(min(losses, key=losses.get), self.data.selected_key)

    def test_dataset_summary_is_a_dataset_summary(self) -> None:
        self.assertIsInstance(self.data.dataset, DatasetSummary)


if __name__ == "__main__":
    unittest.main()
