"""Static configuration for the read-only Food-101 dashboard.

Every experiment is pinned by its official run-directory name. The loaders verify
that the files exist and that the recorded hashes and metrics are internally
consistent; nothing here is derived from training or inference at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_ROOT = Path(__file__).resolve().parent
CACHE_DIR = DASHBOARD_ROOT / ".cache"

RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
EVAL_DIR = PROJECT_ROOT / "outputs" / "eval" / "test"
MONITOR_DIR = PROJECT_ROOT / "outputs" / "monitors"
QUEUE_LOG = PROJECT_ROOT / "outputs" / "queue" / "queue.log"
SPLITS_CSV = PROJECT_ROOT / "data" / "splits" / "splits.csv"
DIMENSIONS_CSV = PROJECT_ROOT / "docs" / "dataset_dimensions.csv"
STYLE_CSS = DASHBOARD_ROOT / "assets" / "style.css"

# Fallback dataset root; the authoritative value is ``data.root`` inside each
# frozen ``config_resolved.json``.
DEFAULT_DATASET_ROOT = Path(r"D:\datasets\food-101")

# --------------------------------------------------------------------------- #
# Dataset constants (verified against data/splits/splits.csv)
# --------------------------------------------------------------------------- #

N_CLASSES = 101
N_IMAGES = 101_000
N_TRAIN = 68_175
N_VAL = 7_575
N_TEST = 25_250
N_TRAIN_POOL = 75_750

EXPECTED_PER_CLASS = {"train": 675, "val": 75, "test": 250}

# --------------------------------------------------------------------------- #
# Artefact schemas
# --------------------------------------------------------------------------- #

RUN_FILES = (
    "metrics.csv",
    "summary.json",
    "config_resolved.json",
    "model.json",
    "run_settings.json",
)

TEST_FILES = ("eval_test.json", "eval_test.cm.npy")

REQUIRED_METRIC_COLUMNS = (
    "epoch",
    "global_step",
    "train_loss",
    "train_top1",
    "train_secs",
    "train_img_s",
    "val_loss",
    "val_top1",
    "val_top5",
    "val_macro_f1",
    "val_secs",
    "epoch_secs",
    "lr_head",
    "best_val_loss",
    "improved",
    "epochs_without_improvement",
    "peak_alloc_mib",
    "peak_reserved_mib",
    "gpu_max_temp_c",
    "gpu_check_samples",
)

OPTIONAL_METRIC_COLUMNS = (
    "lr_backbone",
    "ram_used_gib",
    "ram_total_gib",
    "disk_free_gib",
)

MONITOR_COLUMNS = (
    "timestamp",
    "elapsed_s",
    "temperature_c",
    "utilization_pct",
    "memory_used_mib",
    "memory_total_mib",
    "power_w",
    "clock_mhz",
)

# --------------------------------------------------------------------------- #
# Experiment registry
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ExperimentSpec:
    """One official experiment, pinned by run directory."""

    key: str
    label: str
    title: str
    run_dir: str
    architecture: str
    initialization: str
    mode: str
    level: str
    colour: str
    description: str
    url_path: str

    @property
    def run_path(self) -> Path:
        return RUNS_DIR / self.run_dir

    @property
    def eval_path(self) -> Path:
        return EVAL_DIR / self.key

    @property
    def monitor_path(self) -> Path:
        """High-frequency monitor file; E1 keeps it inside its run directory."""
        outside = MONITOR_DIR / f"{self.key}_monitor.csv"
        if outside.exists():
            return outside
        return self.run_path / "monitor_system.csv"

    @property
    def format_name(self) -> str:
        family = {
            "Custom CNN": "Custom CNN",
            "MobileNetV2": "MobileNetV2",
            "EfficientNetB0": "EfficientNetB0",
        }.get(self.architecture, self.architecture)
        return f"{family} · {self.mode_title}"

    @property
    def mode_title(self) -> str:
        return {
            "scratch": "from scratch",
            "frozen": "frozen backbone",
            "finetune": f"fine-tuned {self.level}" if self.level != "L0" else "fine-tuned",
        }.get(self.mode, self.mode)


EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        key="E1",
        label="E1",
        title="E1 · Custom CNN, from scratch",
        run_dir="E1_scratch_L0_20261117-223600_b441dc05",
        architecture="Custom CNN",
        initialization="random",
        mode="scratch",
        level="L0",
        colour="#6366F1",
        description="Compact three-block convolutional network trained from random initialisation.",
        url_path="overview",
    ),
    ExperimentSpec(
        key="E2",
        label="E2",
        title="E2 · MobileNetV2, from scratch",
        run_dir="E2_scratch_L0_20261118-012258_b519db3e",
        architecture="MobileNetV2",
        initialization="random",
        mode="scratch",
        level="L0",
        colour="#0891B2",
        description="MobileNetV2 with random initialisation, trained end-to-end.",
        url_path="training",
    ),
    ExperimentSpec(
        key="E3",
        label="E3",
        title="E3 · MobileNetV2, frozen backbone",
        run_dir="E3_frozen_L0_20261118-033459_63bf0c67",
        architecture="MobileNetV2",
        initialization="imagenet_v1",
        mode="frozen",
        level="L0",
        colour="#059669",
        description="ImageNet-pretrained MobileNetV2 with the backbone frozen; only the head trains.",
        url_path="comparison",
    ),
    ExperimentSpec(
        key="E4_L3",
        label="E4_L3",
        title="E4_L3 · MobileNetV2, fine-tuned (L3)",
        run_dir="E4_finetune_L3_20261118-073016_abb4744f",
        architecture="MobileNetV2",
        initialization="imagenet_v1",
        mode="finetune",
        level="L3",
        colour="#D97706",
        description="Full MobileNetV2 fine-tuning with separate AdamW groups for backbone and head.",
        url_path="evaluation",
    ),
    ExperimentSpec(
        key="E5",
        label="E5",
        title="E5 · EfficientNetB0, frozen backbone",
        run_dir="E5_frozen_L0_20261118-082659_1fcb6b1d",
        architecture="EfficientNetB0",
        initialization="imagenet_v1",
        mode="frozen",
        level="L0",
        colour="#DC2626",
        description="ImageNet-pretrained EfficientNetB0 with the backbone frozen; only the head trains.",
        url_path="resources",
    ),
    ExperimentSpec(
        key="E6_L3",
        label="E6_L3",
        title="E6_L3 · EfficientNetB0, fine-tuned (L3)",
        run_dir="E6_finetune_L3_20261118-093917_d6dc9adc",
        architecture="EfficientNetB0",
        initialization="imagenet_v1",
        mode="finetune",
        level="L3",
        colour="#7C3AED",
        description="Full EfficientNetB0 fine-tuning; the best validation loss of the six experiments.",
        url_path="resources",
    ),
)

EXPERIMENT_BY_KEY: dict[str, ExperimentSpec] = {spec.key: spec for spec in EXPERIMENTS}

ARCHITECTURES: tuple[str, ...] = ("Custom CNN", "MobileNetV2", "EfficientNetB0")

# --------------------------------------------------------------------------- #
# Design tokens
# --------------------------------------------------------------------------- #

FONT_STACK = '"Segoe UI", "Inter", system-ui, -apple-system, sans-serif'
MONO_STACK = '"Cascadia Mono", "Consolas", monospace'

TEXT = "#111827"
TEXT_MUTED = "#6B7280"
GRID = "#EEF0F3"
BORDER = "#E5E7EB"
SURFACE = "#FFFFFF"
BACKGROUND = "#F7F8FA"
ACCENT = "#2563EB"

COLOUR_GOOD = "#059669"
COLOUR_WARN = "#D97706"
COLOUR_BAD = "#DC2626"
COLOUR_NEUTRAL = "#6B7280"

PLOTLY_CONFIG = {
    "displayModeBar": False,
    "responsive": True,
    "scrollZoom": False,
}

NOT_RECORDED = "Not recorded"

# --------------------------------------------------------------------------- #
# Official report values used only by the consistency tests
# --------------------------------------------------------------------------- #

#: Authoritative test metrics transcribed from ``docs/FINAL_EVALUATION_REPORT.md``.
REPORT_TEST_METRICS: dict[str, dict[str, float]] = {
    "E1": {"loss": 1.151234, "top1": 0.694416, "top5": 0.900436, "macro_f1": 0.692479},
    "E2": {"loss": 1.145279, "top1": 0.695485, "top5": 0.905109, "macro_f1": 0.694086},
    "E3": {"loss": 1.586038, "top1": 0.586178, "top5": 0.834376, "macro_f1": 0.579422},
    "E4_L3": {"loss": 1.087235, "top1": 0.708594, "top5": 0.912436, "macro_f1": 0.708212},
    "E5": {"loss": 1.379807, "top1": 0.633941, "top5": 0.867960, "macro_f1": 0.630789},
    "E6_L3": {"loss": 0.917208, "top1": 0.751881, "top5": 0.928752, "macro_f1": 0.751653},
}

#: Report rounding tolerance for the values above (six decimals).
REPORT_TOLERANCE = 5e-7

#: Config hashes recorded in each frozen ``config_resolved.json``. They are
#: pinned here so a silently replaced run directory is detected at load time.
EXPECTED_CONFIG_HASHES: dict[str, str] = {
    "E1": "b441dc0579b967b7ce61247624dcd0cf1c0dcbb80967db9640854fdac090032a",
    "E2": "b519db3e5a383b08548338cd378733d9dd64c387df21c5aa287bdaee6898e76f",
    "E3": "63bf0c675b530d4a5ca78195cf3bc837638f637dea900cf7452895607dd469f3",
    "E4_L3": "abb4744fc9d98bbe8794178e1afbc4c1e6d2d823a23ac0b37c3f8fdf7c8cf70a",
    "E5": "1fcb6b1dfd70743592638e86f9708566bba1cbd6d3f8722110889b77f614e87c",
    "E6_L3": "d6dc9adc2210e163e6acca9919f464e6ba2907e66cee261969f5f52dbb2771ae",
}

#: Training split used by the optional sample grid.
SAMPLE_IMAGE_COUNT = 8
