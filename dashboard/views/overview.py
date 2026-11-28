"""Page 1 - Project Overview."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..components import charts, layout
from ..components import tables as tbl
from ..config import ARCHITECTURES, N_CLASSES, N_IMAGES
from ..data.cache import dashboard_data, resolution_profile, sample_grid
from ..data.models import DashboardData


def _decision_note(data: DashboardData) -> str:
    selected = data.selected_key
    run = data.runs[selected]
    epoch_highest_top1 = int(run.metrics.loc[run.metrics["val_top1"].idxmax(), "epoch"])
    if epoch_highest_top1 == run.best_epoch:
        return (
            f"The selected checkpoint is epoch {run.best_epoch}, which is both the "
            "minimum-validation-loss epoch and the highest validation Top-1 epoch."
        )
    highest_top1 = float(run.row_at(epoch_highest_top1)["val_top1"])
    best_top1 = float(run.best_row["val_top1"])
    return (
        f"Epoch {epoch_highest_top1} reached the highest validation Top-1 "
        f"({tbl.pct_text(highest_top1)}) but a higher validation loss "
        f"({float(run.row_at(epoch_highest_top1)['val_loss']):.4f}) than epoch "
        f"{run.best_epoch} ({float(run.best_row['val_loss']):.4f}, Top-1 {tbl.pct_text(best_top1)}). "
        "Checkpoint selection follows validation loss only; the higher-accuracy epoch is diagnostic."
    )


def _kpis(data: DashboardData) -> None:
    layout.metric_row(
        [
            ("Classes", f"{len(data.dataset.classes)}", "101 food categories in label order."),
            ("Images", f"{N_IMAGES:,}", "75,750 official train pool + 25,250 held-out test images."),
            ("Experiments", f"{len(data.runs)}", "Six official runs across three architectures."),
            ("Selected model", data.selected_key, "Lowest recorded validation loss of the six runs."),
        ]
    )


def _best_model(data: DashboardData) -> None:
    key = data.selected_key
    run = data.runs[key]
    test = data.tests[key]
    layout.section(
        "Best model",
        "Selected by minimum validation loss. All test values below come from the single authorised "
        "evaluation pass stored under outputs/eval/test.",
    )
    layout.metric_row(
        [
            ("Test loss", f"{test.loss:.4f}", "Stored eval_test.json metrics.loss."),
            ("Test Top-1", tbl.pct_text(test.top1), "Stored eval_test.json metrics.top1."),
            ("Test Top-5", tbl.pct_text(test.top5), "Stored eval_test.json metrics.top5."),
            ("Test Macro-F1", tbl.pct_text(test.macro_f1), "Stored eval_test.json metrics.macro_f1."),
        ]
    )
    st.caption(
        f"{run.spec.title} · selected checkpoint epoch {run.best_epoch} of {run.epochs} "
        f"(best validation loss {float(run.summary['best_val_loss']):.4f})."
    )
    layout.callout(_decision_note(data), "info")


def _dataset_section(data: DashboardData) -> None:
    layout.section(
        "Dataset",
        "Facts recomputed from data/splits/splits.csv, the frozen manifest used by every run.",
    )
    counts = data.dataset.counts
    total = data.dataset.total
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        st.plotly_chart(charts.split_composition(counts), config={"displayModeBar": False})
        split_frame = pd.DataFrame(
            [
                {
                    "Split": name,
                    "Images": counts[key],
                    "Per class": data.dataset.per_class[key][data.dataset.classes[0]],
                    "Share": f"{counts[key] / total * 100:.2f}%",
                }
                for key, name in (
                    ("train", "Train"),
                    ("val", "Validation"),
                    ("test", "Test (held out)"),
                )
            ]
        )
        tbl.show_table(split_frame, hide_index=True)

    with right:
        st.markdown("**Official Food-101 pool**")
        st.markdown(
            "- 101 classes, 1,000 images per class in the original release\n"
            "- 75,750 official training images, 25,250 official test images\n"
            "- The official test split was evaluated exactly once and is consumed\n"
            "- The training pool was split 90/10 into train (68,175) and validation (7,575)"
        )
        st.markdown("**Balance**")
        st.markdown(
            f"- {data.dataset.per_class['train'][data.dataset.classes[0]]} train, "
            f"{data.dataset.per_class['val'][data.dataset.classes[0]]} validation and "
            f"{data.dataset.per_class['test'][data.dataset.classes[0]]} test images per class\n"
            "- No class is empty; no relpath appears in more than one split\n"
            "- Class order in every evaluation artefact matches this manifest"
        )


def _preprocessing_section(data: DashboardData) -> None:
    layout.section(
        "Preprocessing and augmentation",
        "Values read from the frozen config_resolved.json (identical for all six runs).",
    )
    cfg = data.runs["E1"].config
    d = cfg["data"]
    rrc = d["train_transform"]["random_resized_crop"]
    jit = d["train_transform"]["color_jitter"]
    st.markdown(
        "**Split construction.** Seed 42; the official Food-101 train pool (75,750 images) is "
        "split 90/10 per class into train (68,175) and validation (7,575); the official test "
        "split (25,250) is held out. Zero overlap between the three partitions."
    )
    st.markdown("**Train transform (in order).** `convert('RGB')` → "
                f"`RandomResizedCrop({d['image_size']}, scale={tuple(rrc['scale'])}, "
                f"ratio={tuple(rrc['ratio'])})` → `RandomHorizontalFlip({d['train_transform']['horizontal_flip']})` → "
                f"`ColorJitter(brightness={jit['brightness']}, contrast={jit['contrast']}, "
                f"saturation={jit['saturation']}, hue={jit['hue']})` → `ToTensor()` → "
                f"`Normalize(mean={d['normalize']['mean']}, std={d['normalize']['std']})`.")
    st.markdown("**Eval transform (val and test, identical, deterministic).** `convert('RGB')` → "
                f"`Resize({d['eval_resize_short']})` → `CenterCrop({d['image_size']})` → `ToTensor()` → "
                f"`Normalize(mean={d['normalize']['mean']}, std={d['normalize']['std']})`.")
    protocol = pd.DataFrame(
        [
            ("Optimizer", str(cfg["optim"]["name"])),
            ("Weight decay", str(cfg["optim"]["weight_decay"])),
            ("Head learning rate", str(cfg["optim"]["head_lr"])),
            ("Backbone learning rate (fine-tune only)", str(cfg["optim"]["backbone_lr"])),
            ("Scheduler", f"{cfg['optim']['scheduler']['name']} (factor {cfg['optim']['scheduler']['factor']}, patience {cfg['optim']['scheduler']['patience']}, min_lr {cfg['optim']['scheduler']['min_lr']})"),
            ("Early stopping", f"patience {cfg['train']['early_stopping']['patience']} on {cfg['train']['early_stopping']['monitor']}, restore_best={cfg['train']['early_stopping']['restore_best']}"),
            ("Precision", str(cfg["train"]["precision"])),
            ("Batch size", str(cfg["data"]["loader"]["batch_size"])),
            ("Dropout", str(cfg["model"]["dropout"])),
            ("Seed", str(cfg["seed"])),
            ("Loss", f"{cfg['train']['loss']['name']} (label_smoothing={cfg['train']['loss']['label_smoothing']})"),
        ],
        columns=["Item", "Value"],
    )
    tbl.show_table(protocol, hide_index=True)


def _architecture_section(data: DashboardData) -> None:
    layout.section(
        "Architectures",
        "Parameter counts are read from each run's recorded model.json.",
    )
    columns = st.columns(len(ARCHITECTURES), gap="medium")
    for column, architecture in zip(columns, ARCHITECTURES):
        representative = next(
            run for run in data.runs.values() if run.spec.architecture == architecture
        )
        params = representative.model_info["params"]
        with column, st.container(border=True):
            st.markdown(f"**{architecture}**")
            st.caption(representative.spec.description)
            st.metric("Total parameters", f"{params['total']:,}", border=False)
            st.caption(
                f"Trainable {params['trainable']:,} · frozen {params['frozen']:,} · "
                f"level {params['level']}"
            )


def _configurations(data: DashboardData) -> None:
    layout.section("Experiment matrix", "Six frozen configurations and their completed runs.")
    rows = []
    for run in data.runs.values():
        experiment = run.config["experiment"]
        init = "ImageNet-1k" if experiment.get("init") == "imagenet_v1" else "Random"
        rows.append(
            {
                "Experiment": run.spec.label,
                "Architecture": run.spec.architecture,
                "Initialisation": init,
                "Mode": run.spec.mode_title,
                "Level": run.spec.level,
                "Epoch budget": int(run.config["train"]["max_epochs"]),
                "Epochs run": run.epochs,
                "Best epoch": run.best_epoch,
                "Early stop": "Yes" if run.stopped_early else "No",
                "Config hash": str(run.config["_hash"])[:8],
            }
        )
    tbl.show_table(pd.DataFrame(rows), hide_index=True)


def _methodology() -> None:
    layout.section("Methodology")
    st.markdown(
        "1. **Frozen protocol.** Every run uses the same manifest, 128 px inputs, batch size 64, "
        "AdamW, ReduceLROnPlateau on validation loss and a fixed seed (42).\n"
        "2. **Model selection.** The best checkpoint is the epoch with the lowest validation loss. "
        "Early stopping restores that checkpoint; the final epoch may differ.\n"
        "3. **Single test pass.** The consumed test split was evaluated once per model, after all "
        "training finished. Those stored outputs are the only source of test metrics here.\n"
        "4. **Reporting.** Top-1 is the primary accuracy measure; Top-5 and macro-F1 are reported "
        "alongside per-class precision/recall so class imbalance effects stay visible."
    )


def _optional_sections(data: DashboardData) -> None:
    with st.expander("Training-split sample images", expanded=False):
        st.caption(
            "One image per selected class, read only from manifest rows with split = train. "
            "No test image is opened or decoded by this dashboard."
        )
        items = sample_grid()
        if not items:
            st.info("The training-split sample grid could not be built.")
            return
        missing = [item for item in items if not item["exists"]]
        available = [item for item in items if item["exists"]]
        for start in range(0, len(available), 4):
            columns = st.columns(4, gap="small")
            for column, item in zip(columns, available[start : start + 4]):
                with column:
                    st.image(
                        str(item["path"]),
                        caption=f"{item['class'].replace('_', ' ')} · train",
                        width="stretch",
                    )
        if missing:
            st.caption(f"{len(missing)} sample image(s) were not found on disk and are omitted.")

    with st.expander("Image resolution profile (measured)", expanded=False):
        profile = resolution_profile()
        if not profile:
            st.info("docs/dataset_dimensions.csv is not available.")
            return
        layout.metric_row(
            [
                ("Decoded images", f"{profile['n']:,}", "Rows with ok = 1 in dataset_dimensions.csv."),
                ("Median short side", f"{profile['short_median']:.0f} px", "Measured, not estimated."),
                ("Portrait share", f"{profile['portrait_share'] * 100:.1f}%", "Height greater than width."),
                ("Short side < 300 px", f"{profile['below_300_share'] * 100:.1f}%", "Share of all decoded images."),
            ]
        )
        st.plotly_chart(
            charts.resolution_histogram(profile["short_side"]),
            config={"displayModeBar": False},
        )
        st.caption(
            "The pipeline resizes the short side to 147 px and crops to 128 px, so images below "
            "roughly 147 px are upscaled. The profile is descriptive of the dataset, not of any result."
        )


def render() -> None:
    data = dashboard_data()
    layout.page_header(
        "Food-101 · Phase 2",
        "Six experiments, one frozen protocol",
        "A read-only review of the completed Food-101 study: three architectures, six official "
        "configurations, validation-based model selection and one authorised test evaluation.",
    )
    _kpis(data)
    layout.dashed_rule()
    _best_model(data)
    layout.dashed_rule()
    _dataset_section(data)
    layout.dashed_rule()
    _preprocessing_section(data)
    layout.dashed_rule()
    _architecture_section(data)
    layout.dashed_rule()
    _configurations(data)
    layout.dashed_rule()
    _methodology()
    layout.dashed_rule()
    _optional_sections(data)
