"""Page - Models (architectures and training strategies).

Native Streamlit widgets only: no embedded images, no iframes, no HTML
injection. Every diagram is a row of bordered cards (st.columns +
st.container(border=True)), which Streamlit sizes itself and cannot clip.
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from ..components import layout
from ..config import DASHBOARD_ROOT, NOT_RECORDED
from ..data.cache import dashboard_data


DATA_DIR = DASHBOARD_ROOT / "assets" / "figures"


def _read_json(name: str) -> dict:
    path = DATA_DIR / name
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _cards(cards: list[tuple[str, list[str]]], per_row: int) -> None:
    """Render bordered cards; each card is a title plus short caption lines."""
    for start in range(0, len(cards), per_row):
        chunk = cards[start:start + per_row]
        for column, (title, lines) in zip(st.columns(len(chunk)), chunk):
            with column:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    for line in lines:
                        st.caption(line)


def _param_text(params: dict, key: str) -> str:
    value = params.get(key)
    return f"{int(value):,}" if value is not None else NOT_RECORDED


def _params_frame(params: dict) -> pd.DataFrame:
    rows = [
        {"component": "Backbone", "parameters": _param_text(params, "backbone_total")},
        {"component": "Head (Dropout + Linear)", "parameters": _param_text(params, "head_total")},
        {"component": "Total", "parameters": _param_text(params, "total")},
    ]
    return pd.DataFrame(rows)


def _levels_frame(info: dict) -> pd.DataFrame:
    return pd.DataFrame(info["levels"])[["level", "slice", "trainable"]]


# --------------------------------------------------------------------------- #
# Custom CNN
# --------------------------------------------------------------------------- #


def _e1_tab() -> None:
    data = _read_json("e1_layers.json")
    total = int(data.get("total", 0))
    layers = data.get("layers", [])
    by_name = {row["layer"]: row for row in layers}

    def conv_count(stage: str) -> int:
        return sum(
            1 for name, row in by_name.items()
            if name.startswith(f"{stage}.") and row["type"].startswith("Conv2d")
        )

    def out_channels(name: str) -> str:
        return str(by_name[name]["channels"]).split("->")[-1]

    st.markdown(
        "A compact convolutional network built by the `CustomCNN` constructor: a stride-2 "
        f"stem, four stages with {conv_count('stage1')}/{conv_count('stage2')}/"
        f"{conv_count('stage3')}/{conv_count('stage4')} convolution blocks, max-pooling after "
        "stages 1-3, global average pooling, Dropout and one Linear layer to 101 classes. "
        f"Total parameters: **{total:,}** (summed from the real constructor)."
    )

    rows = [
        ("Input", ["128×128×3", "→ Stem"]),
        (
            "Stem",
            [
                f"Conv {by_name['stem']['kernel']} stride {by_name['stem']['stride']}, "
                f"{out_channels('stem')} ch, "
                f"{by_name['stem']['output_shape'][-2]}×{by_name['stem']['output_shape'][-1]}",
                "→ Stage 1",
            ],
        ),
        (
            "Stage 1",
            [
                f"Conv {by_name['stage1.conv']['kernel']} {out_channels('stage1.conv')} ch + MaxPool, "
                f"{by_name['stage1.pool']['output_shape'][-2]}×{by_name['stage1.pool']['output_shape'][-1]}",
                "→ Stage 2",
            ],
        ),
        (
            "Stage 2",
            [
                f"2× Conv {by_name['stage2.conv1']['kernel']} {out_channels('stage2.conv1')} ch + MaxPool, "
                f"{by_name['stage2.pool']['output_shape'][-2]}×{by_name['stage2.pool']['output_shape'][-1]}",
                "→ Stage 3",
            ],
        ),
        (
            "Stage 3",
            [
                f"2× Conv {by_name['stage3.conv1']['kernel']} {out_channels('stage3.conv1')} ch + MaxPool, "
                f"{by_name['stage3.pool']['output_shape'][-2]}×{by_name['stage3.pool']['output_shape'][-1]}",
                "→ Stage 4",
            ],
        ),
        (
            "Stage 4",
            [
                f"2× Conv {by_name['stage4.conv1']['kernel']} {out_channels('stage4.conv1')} ch, "
                f"{by_name['stage4.conv2']['output_shape'][-2]}×{by_name['stage4.conv2']['output_shape'][-1]}",
                "→ Global average pooling",
            ],
        ),
        (
            "Global average pooling",
            [
                f"{by_name['stage4.conv2']['output_shape'][-2]}×"
                f"{by_name['stage4.conv2']['output_shape'][-1]} → 1×1",
                "→ Dropout",
            ],
        ),
        ("Dropout", [f"p = {by_name['dropout']['type'].split('(')[1].rstrip(')')}", "→ Linear"]),
        ("Linear", [f"{by_name['fc']['channels'].replace('->', ' → ')}", "→ logits"]),
    ]
    _cards(rows, per_row=5)

    table = []
    for row in layers:
        table.append({
            "layer": row["layer"],
            "type": row["type"],
            "kernel": row["kernel"],
            "stride": str(row["stride"]),
            "in → out": row["channels"],
            "output shape": "×".join(str(v) for v in row["output_shape"]),
            "params": f"{int(row['params']):,}",
        })
    table.append({
        "layer": "total", "type": "—", "kernel": "—", "stride": "—", "in → out": "—",
        "output shape": "—", "params": f"{total:,}",
    })
    st.dataframe(pd.DataFrame(table), width="stretch", height=600, hide_index=True)
    st.caption(
        "Each conv = Conv2d (bias=False) + BatchNorm2d + ReLU. The total row is the sum of "
        f"the constructor's parameters: {total:,}."
    )


# --------------------------------------------------------------------------- #
# torchvision backbones
# --------------------------------------------------------------------------- #


def _backbone_char_tab(family: str) -> None:
    info = _read_json("architecture_info.json").get(family, {})
    if not info:
        st.warning("Static architecture data is missing. Run dashboard/tools/make_figures.py.")
        return

    runs = [r for r in dashboard_data().runs.values() if r.spec.architecture ==
            ("MobileNetV2" if family == "mobilenet_v2" else "EfficientNetB0")]
    params = runs[0].model_info["params"] if runs else {}
    num_modules = info["num_feature_modules"]
    dropout = info["head"]["dropout"]

    if family == "mobilenet_v2":
        st.markdown(
            f"Architecture: torchvision MobileNetV2 with **{num_modules} feature modules** "
            f"(1 stem conv, {info['num_inverted_residual_blocks']} inverted-residual blocks in "
            f"{info['num_stage_groups']} stage groups, 1 final 1×1 conv). "
            "E2 is trained from random initialisation; E3 (frozen backbone) and E4_L3 "
            "(full fine-tune) start from ImageNet-1k weights "
            f"(`{info['weights']}`). The classifier is replaced with Dropout({dropout}) + "
            f"Linear({info['head']['in_features']}, {info['head']['out_features']}). "
            f"Backbone parameters: {_param_text(params, 'backbone_total')}; head: "
            f"{_param_text(params, 'head_total')}; total: {_param_text(params, 'total')}. "
            "BatchNorm runs in eval mode for the pretrained runs (frozen running statistics); "
            "scratch (E2) keeps BatchNorm in training mode."
        )
    else:
        st.markdown(
            f"Architecture: torchvision EfficientNetB0 with **{num_modules} feature modules** "
            f"(1 stem conv, {info['num_stage_groups']} MBConv stages, 1 final 1×1 conv), built "
            f"with stochastic depth {info['stochastic_depth']:.1f}. E5 (frozen backbone) and "
            "E6_L3 (full fine-tune) start from ImageNet-1k weights "
            f"(`{info['weights']}`). The classifier is replaced with Dropout({dropout}) + "
            f"Linear({info['head']['in_features']}, {info['head']['out_features']}). "
            f"Backbone parameters: {_param_text(params, 'backbone_total')}; head: "
            f"{_param_text(params, 'head_total')}; total: {_param_text(params, 'total')}. "
            "BatchNorm runs in eval mode for the pretrained runs."
        )

    cards: list[tuple[str, list[str]]] = []
    stem = info["stem"]
    cards.append((
        "Stem conv",
        [f"Conv {stem['kernel']}×{stem['kernel']}, stride {stem['stride']}",
         f"{stem['channels']} ch, {stem['size']}×{stem['size']}"],
    ))
    for number, stage in enumerate(info["stages"], start=1):
        cards.append((
            f"Stage {number}",
            [f"{stage['repeats']}× {stage['block']}, t={stage['expand']}",
             f"k{stage['kernel']}×{stage['kernel']}, {stage['channels']} ch, "
             f"{stage['size']}×{stage['size']}, stride {stage['stride']}"],
        ))
    final = info["final_conv"]
    cards.append((
        f"Final {final['kernel']}×{final['kernel']} conv",
        [f"{final['channels']} ch", f"{final['size']}×{final['size']}"],
    ))
    cards.append((
        "Global average pooling",
        [f"{info['pool']['channels']} ch", f"{info['pool']['size']}×{info['pool']['size']}"],
    ))
    cards.append(("Dropout", [f"p = {dropout}", "→ Linear"]))
    cards.append((
        "Linear",
        [f"{info['head']['in_features']} → {info['head']['out_features']}", "→ logits"],
    ))
    _cards(cards, per_row=4)

    stage_rows = [
        {
            "index range": stage["index_range"],
            "block": stage["block"],
            "repeats": stage["repeats"],
            "expansion": stage["expand"],
            "kernel": f"{stage['kernel']}×{stage['kernel']}",
            "channels": stage["channels"],
            "spatial": f"{stage['size']}×{stage['size']}",
            "stride": stage["stride"],
        }
        for stage in info["stages"]
    ]
    st.dataframe(pd.DataFrame(stage_rows), width="stretch", hide_index=True)
    st.caption(
        f"Feature-module indices of `{info['constructor']}`; repeats, expansion, kernel, "
        "channels and spatial size are read from the model on a 128×128 input."
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Parameters** (from `model.json`)")
        st.dataframe(_params_frame(params), width="stretch", hide_index=True)
    with right:
        st.markdown("**Fine-tune levels** (feature slices from the factory)")
        st.dataframe(_levels_frame(info), width="stretch", hide_index=True)


def _mobilenet_tab() -> None:
    _backbone_char_tab("mobilenet_v2")


def _efficientnet_tab() -> None:
    _backbone_char_tab("efficientnet_b0")


# --------------------------------------------------------------------------- #
# Training strategies
# --------------------------------------------------------------------------- #


def _strategies_tab() -> None:
    data = dashboard_data()
    head_lr = float(data.runs["E2"].config["optim"]["head_lr"])
    backbone_lr = float(data.runs["E4_L3"].config["optim"]["backbone_lr"])
    head_params = int(data.runs["E3"].model_info["params"]["head_trainable"])

    rows = [
        {
            "strategy": "From scratch",
            "experiments": "E1, E2",
            "initialisation": "Random",
            "trainable parts": "All layers",
            "learning rates applied": f"Head {head_lr:.0e} (single group)",
            "BatchNorm": "Training mode",
        },
        {
            "strategy": "Frozen backbone",
            "experiments": "E3, E5",
            "initialisation": "ImageNet-1k",
            "trainable parts": f"Head only ({head_params:,} params)",
            "learning rates applied": f"Head {head_lr:.0e}; backbone not trained",
            "BatchNorm": "Eval mode (running statistics frozen)",
        },
        {
            "strategy": "Fine-tune L3",
            "experiments": "E4_L3, E6_L3",
            "initialisation": "ImageNet-1k",
            "trainable parts": "All layers",
            "learning rates applied": f"Head {head_lr:.0e}; backbone {backbone_lr:.0e}",
            "BatchNorm": "Eval mode",
        },
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    details = [
        ("From scratch", [
            "E1, E2",
            "Random initialisation",
            "All layers trainable",
            f"Single AdamW group at {head_lr:.0e}",
        ]),
        ("Frozen backbone", [
            "E3, E5",
            "ImageNet-1k initialisation",
            f"Head only ({head_params:,} params)",
            f"Head {head_lr:.0e}; backbone frozen",
        ]),
        ("Fine-tune L3", [
            "E4_L3, E6_L3",
            "ImageNet-1k initialisation",
            "All layers trainable",
            f"Head {head_lr:.0e}; backbone {backbone_lr:.0e}",
        ]),
    ]
    _cards(details, per_row=3)

    st.caption(
        "Learning rates are the recorded `optim.head_lr` / `optim.backbone_lr` values. "
        "`model.json` `bn_report` is a build-time snapshot, not the runtime BatchNorm state; "
        "the runtime policy is the one stated above."
    )


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def _pipeline_tab() -> None:
    data = dashboard_data()
    cfg = data.runs["E2"].config
    counts = data.dataset.counts
    size = int(cfg["data"]["image_size"])
    resize = int(cfg["data"]["eval_resize_short"])
    seed = int(cfg["seed"])
    optim = cfg["optim"]
    early = cfg["train"]["early_stopping"]
    normalize = cfg["data"]["normalize"]
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    normalisation = (
        "ImageNet normalisation"
        if normalize["mean"] == imagenet_mean and normalize["std"] == imagenet_std
        else f"normalisation mean {normalize['mean']}, std {normalize['std']}"
    )
    transforms = cfg["data"]["train_transform"]
    train_tf = (
        f"random resized crop {size}, horizontal flip {transforms['horizontal_flip']:g}, "
        "colour jitter"
    )
    test_n = int(data.tests["E6_L3"].n)
    monitor = "validation loss" if early["monitor"] == "val_loss" else early["monitor"]

    steps = [
        ("Food-101",
         f"{data.dataset.total:,} images, {len(data.dataset.classes)} classes."),
        ("Stratified split",
         f"seed {seed}: {counts['train']:,} train / {counts['val']:,} val / "
         f"{counts['test']:,} test."),
        ("Preprocessing",
         f"train: {train_tf}; eval: resize {resize}, centre crop {size}; {normalisation}."),
        ("Training",
         f"{optim['name']}, {optim['scheduler']['name']}, early stopping patience "
         f"{early['patience']} on {monitor}."),
        ("Validation",
         f"best checkpoint selected by {monitor}."),
        ("Single test pass",
         f"{test_n:,} images, once per model."),
        ("Comparison",
         f"{len(data.runs)} experiments, tables and charts."),
    ]
    st.markdown(
        "\n".join(f"{number}. **{title}** — {detail}"
                  for number, (title, detail) in enumerate(steps, start=1))
    )
    st.caption(
        "Split sizes are read from `data/splits/splits.csv`; seed, transforms, optimizer, "
        "scheduler and early stopping are read from `config_resolved.json`."
    )


def render() -> None:
    layout.page_header(
        "Models",
        "Architectures and training strategies",
        "The three architectures and how each experiment trains them. Cards and tables are "
        "native Streamlit widgets; parameters come from model.json and the static JSON "
        "extracted once from the real constructors (CPU).",
    )
    tabs = st.tabs([
        "Custom CNN (E1)",
        "MobileNetV2 (E2-E4)",
        "EfficientNetB0 (E5-E6)",
        "Training strategies",
        "Pipeline",
    ])
    with tabs[0]:
        _e1_tab()
    with tabs[1]:
        _mobilenet_tab()
    with tabs[2]:
        _efficientnet_tab()
    with tabs[3]:
        _strategies_tab()
    with tabs[4]:
        _pipeline_tab()
