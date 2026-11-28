"""Smoke tests for the dashboard pages and course-requirement invariants."""

from __future__ import annotations

import unittest
from pathlib import Path

from dashboard.config import EXPERIMENT_BY_KEY
from dashboard.data import loader


class ViewImportTests(unittest.TestCase):
    def test_all_view_modules_import(self) -> None:
        from dashboard.views import comparison, notes, overview, resources, test_evaluation, training

        for module in (comparison, notes, overview, resources, test_evaluation, training):
            self.assertTrue(hasattr(module, "render"))


class CourseRequirementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = loader.load_dashboard()

    def test_ranking_order_by_test_top1(self) -> None:
        expected = ["E6_L3", "E4_L3", "E2", "E1", "E5", "E3"]
        actual = [key for key, _ in sorted(self.data.tests.items(), key=lambda item: item[1].top1, reverse=True)]
        self.assertEqual(actual, expected)

    def test_best_model_is_e6_l3(self) -> None:
        self.assertEqual(self.data.selected_key, "E6_L3")
        losses = {key: test.loss for key, test in self.data.tests.items()}
        self.assertEqual(min(losses, key=losses.get), "E6_L3")
        top1 = {key: test.top1 for key, test in self.data.tests.items()}
        self.assertEqual(max(top1, key=top1.get), "E6_L3")

    def test_strategy_groups_are_complete_and_disjoint(self) -> None:
        scratch = {k for k, r in self.data.runs.items() if r.spec.mode == "scratch"}
        frozen = {k for k, r in self.data.runs.items() if r.spec.mode == "frozen"}
        finetuned = {k for k, r in self.data.runs.items() if r.spec.mode == "finetune"}
        self.assertEqual(scratch, {"E1", "E2"})
        self.assertEqual(frozen, {"E3", "E5"})
        self.assertEqual(finetuned, {"E4_L3", "E6_L3"})
        self.assertEqual(scratch | frozen | finetuned, set(self.data.runs))

    def test_finetuning_improves_over_frozen_within_architecture(self) -> None:
        self.assertGreater(self.data.tests["E4_L3"].top1, self.data.tests["E3"].top1)
        self.assertGreater(self.data.tests["E6_L3"].top1, self.data.tests["E5"].top1)

    def test_all_six_experiments_have_test_artefacts(self) -> None:
        self.assertEqual(set(self.data.tests), {"E1", "E2", "E3", "E4_L3", "E5", "E6_L3"})
        for key, test in self.data.tests.items():
            self.assertEqual(test.n, 25250, key)
            self.assertEqual(test.cm.shape, (101, 101), key)

    def test_longest_training_time_and_lowest_top5(self) -> None:
        # E3 has the longest measured training time and the lowest Top-5.
        train_secs = {k: run.training_seconds for k, run in self.data.runs.items()}
        self.assertEqual(max(train_secs, key=train_secs.get), "E3")
        top5 = {k: test.top5 for k, test in self.data.tests.items()}
        self.assertEqual(min(top5, key=top5.get), "E3")

    def test_backbone_lr_labels(self) -> None:
        def backbone_lr(run):
            if run.spec.mode == "scratch":
                return "n/a (single group)"
            if run.spec.mode == "frozen":
                return "frozen (not trained)"
            return f"{run.config['optim']['backbone_lr']:.0e}"
        d = self.data
        self.assertEqual(backbone_lr(d.runs["E1"]), "n/a (single group)")
        self.assertEqual(backbone_lr(d.runs["E2"]), "n/a (single group)")
        self.assertEqual(backbone_lr(d.runs["E3"]), "frozen (not trained)")
        self.assertEqual(backbone_lr(d.runs["E5"]), "frozen (not trained)")
        self.assertEqual(backbone_lr(d.runs["E4_L3"]), "1e-04")
        self.assertEqual(backbone_lr(d.runs["E6_L3"]), "1e-04")
        for key, run in d.runs.items():
            has = "lr_backbone" in run.metrics.columns and run.metrics["lr_backbone"].notna().any()
            if key in ("E4_L3", "E6_L3"):
                self.assertTrue(has, key)
            else:
                self.assertFalse(has, key)


class FigureTests(unittest.TestCase):
    def test_model_data_files_exist(self) -> None:
        fig_dir = Path(r"D:\projet_dl\dashboard\assets\figures")
        for name in ("e1_layers.json", "architecture_info.json"):
            self.assertTrue((fig_dir / name).is_file(), name)
        self.assertEqual(list(fig_dir.glob("*.svg")), [])

    def test_e1_layer_table_total(self) -> None:
        import json
        data = json.loads(Path(r"D:\projet_dl\dashboard\assets\figures\e1_layers.json").read_text(encoding="utf-8"))
        self.assertEqual(data["total"], 1199173)
        self.assertEqual(sum(r["params"] for r in data["layers"]), 1199173)

    def test_stage_counts_come_from_the_constructor(self) -> None:
        import json
        info = json.loads(Path(r"D:\projet_dl\dashboard\assets\figures\architecture_info.json").read_text(encoding="utf-8"))
        self.assertEqual(info["mobilenet_v2"]["num_feature_modules"], 19)
        self.assertEqual(info["efficientnet_b0"]["num_feature_modules"], 9)
        self.assertEqual(len(info["mobilenet_v2"]["stages"]), 7)
        self.assertEqual(len(info["efficientnet_b0"]["stages"]), 7)
        self.assertEqual(
            sum(s["repeats"] for s in info["mobilenet_v2"]["stages"]), 17
        )

    def test_no_hardcoded_1_1813_in_views(self) -> None:
        for p in Path(r"D:\projet_dl\dashboard\views").glob("*.py"):
            text = p.read_text(encoding="utf-8")
            self.assertNotIn("1.1813", text, p.name)

    def test_e2_init_label_is_random(self) -> None:
        # E2 is scratch/random init, not ImageNet.
        from dashboard.data import loader
        d = loader.load_dashboard()
        self.assertEqual(d.runs["E2"].config["experiment"]["init"], "scratch")
        self.assertEqual(d.runs["E1"].config["experiment"]["init"], "scratch")
        for k in ("E3", "E4_L3", "E5", "E6_L3"):
            self.assertEqual(d.runs[k].config["experiment"]["init"], "imagenet_v1", k)


class ModelsNativeTests(unittest.TestCase):
    """The Models page must be built from native widgets only."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = Path(r"D:\projet_dl\dashboard\views\models.py").read_text(encoding="utf-8")

    def test_no_svg_or_embedding(self) -> None:
        self.assertNotIn("svg", self.source.lower())
        self.assertNotIn("components.html", self.source)
        self.assertNotIn("<iframe", self.source)
        self.assertNotIn("unsafe_allow_html", self.source)
        self.assertNotIn("st.image", self.source)

    def test_mobilenet_text_has_no_efficientnet(self) -> None:
        start = self.source.index('if family == "mobilenet_v2":')
        mid = self.source.index("    else:", start)
        end = self.source.index("cards: list", mid)
        mobilenet_branch = self.source[start:mid]
        efficientnet_branch = self.source[mid:end]
        self.assertNotIn("EfficientNet", mobilenet_branch)
        self.assertNotIn("MobileNet", efficientnet_branch)

    def test_renders_without_exceptions(self) -> None:
        import sys
        from streamlit.testing.v1 import AppTest

        root = r"D:\projet_dl"
        if root not in sys.path:
            sys.path.insert(0, root)
        code = (
            "import sys\n"
            f"sys.path.insert(0, {root!r})\n"
            "from dashboard.views import models\n"
            "models.render()\n"
        )
        at = AppTest.from_string(code, default_timeout=240).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertEqual(len(at.error), 0, [e.value for e in at.error])
        self.assertGreaterEqual(len(at.tabs), 5)


if __name__ == "__main__":
    unittest.main()
