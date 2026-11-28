"""Extract static model facts for the dashboard Models page.

Run from the project root:

    .\\.venv\\Scripts\\python.exe dashboard\\tools\\make_figures.py

Imports torch on CPU only to read layer shapes, stage composition and parameter
counts from the real constructors. Writes JSON into dashboard/assets/figures/.
The dashboard reads only that JSON; it never imports torch. No SVG is produced:
the Models page is built from native Streamlit widgets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch  # CPU only  # noqa: E402
import torchvision  # noqa: E402

from food101.models.factories import UNFREEZE_SLICES  # noqa: E402

OUT = ROOT / "dashboard" / "assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INPUT_SIZE = 128
NUM_CLASSES = 101


def _convs(module) -> list[torch.nn.Conv2d]:
    return [m for m in module.modules() if isinstance(m, torch.nn.Conv2d)]


def _forward_sizes(features) -> list[int]:
    """Spatial size after each feature module for a 128x128 input."""
    x = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    sizes = []
    with torch.no_grad():
        for module in features:
            x = module(x)
            sizes.append(int(x.shape[-1]))
    return sizes


def _levels(family: str, n_modules: int) -> list[dict]:
    slices = UNFREEZE_SLICES[family]
    levels = [{
        "level": "L0",
        "slice": "-",
        "modules": 0,
        "trainable": "head only",
    }]
    for level in ("L1", "L2", "L3"):
        start, stop = slices[level]
        if stop != n_modules:
            raise ValueError(f"{family} {level} slice {start}:{stop} does not reach {n_modules}")
        count = stop - start
        levels.append({
            "level": level,
            "slice": f"features[{start}:{stop}]",
            "modules": count,
            "trainable": (f"all {n_modules} modules" if start == 0 else f"last {count} modules"),
        })
    return levels


def mobilenet_v2_info() -> dict:
    model = torchvision.models.mobilenet_v2(weights=None)
    features = model.features
    sizes = _forward_sizes(features)
    n = len(features)

    stem_mod = features[0]
    stem = {
        "index": 0,
        "kernel": int(stem_mod[0].kernel_size[0]),
        "stride": int(stem_mod[0].stride[0]),
        "channels": int(stem_mod[0].out_channels),
        "size": sizes[0],
    }

    stages = []
    index = 1
    stage_no = 0
    while index < n - 1:
        block = features[index]
        convs = _convs(block)
        out_channels = int(convs[-1].out_channels)
        start = index
        while index + 1 < n - 1 and int(_convs(features[index + 1])[-1].out_channels) == out_channels:
            index += 1
        stage_no += 1
        depthwise = [c for c in convs if c.groups > 1]
        expand = int(convs[0].out_channels // convs[0].in_channels) if convs[0].in_channels else 1
        stages.append({
            "index_range": str(start) if start == index else f"{start}-{index}",
            "block": "Inverted residual",
            "repeats": index - start + 1,
            "expand": expand,
            "kernel": int(depthwise[0].kernel_size[0]) if depthwise else 1,
            "channels": out_channels,
            "stride": int(block.stride),
            "size": sizes[index],
        })
        index += 1

    final_mod = features[n - 1]
    final_conv = {
        "index": n - 1,
        "kernel": int(final_mod[0].kernel_size[0]),
        "channels": int(final_mod[0].out_channels),
        "size": sizes[n - 1],
    }
    head = model.classifier
    return {
        "family": "mobilenet_v2",
        "constructor": "torchvision.models.mobilenet_v2",
        "weights": "MobileNet_V2_Weights.IMAGENET1K_V1",
        "num_feature_modules": n,
        "num_inverted_residual_blocks": sum(s["repeats"] for s in stages),
        "num_stage_groups": len(stages),
        "input_size": INPUT_SIZE,
        "stem": stem,
        "stages": stages,
        "final_conv": final_conv,
        "pool": {"channels": final_conv["channels"], "size": 1},
        "head": {
            "dropout": float(head[0].p),
            "in_features": int(head[1].in_features),
            "out_features": NUM_CLASSES,
        },
        "levels": _levels("mobilenet_v2", n),
    }


def efficientnet_b0_info() -> dict:
    model = torchvision.models.efficientnet_b0(weights=None, stochastic_depth_prob=0.0)
    features = model.features
    sizes = _forward_sizes(features)
    n = len(features)

    stem_mod = features[0]
    stem = {
        "index": 0,
        "kernel": int(stem_mod[0].kernel_size[0]),
        "stride": int(stem_mod[0].stride[0]),
        "channels": int(stem_mod[0].out_channels),
        "size": sizes[0],
    }

    stages = []
    for i in range(1, n - 1):
        group = features[i]
        blocks = list(group)
        first = blocks[0]
        convs = _convs(first)
        depthwise = [c for c in convs if c.groups > 1]
        expand = int(convs[0].out_channels // convs[0].in_channels)
        inner = _convs(group)
        out_channels = int(inner[-1].out_channels)
        stages.append({
            "index_range": str(i),
            "block": f"MBConv{expand}",
            "repeats": len(blocks),
            "expand": expand,
            "kernel": int(depthwise[0].kernel_size[0]) if depthwise else 1,
            "channels": out_channels,
            "stride": int(depthwise[0].stride[0]) if depthwise else 1,
            "size": sizes[i],
        })

    final_mod = features[n - 1]
    final_conv = {
        "index": n - 1,
        "kernel": int(final_mod[0].kernel_size[0]),
        "channels": int(final_mod[0].out_channels),
        "size": sizes[n - 1],
    }
    head = model.classifier
    return {
        "family": "efficientnet_b0",
        "constructor": "torchvision.models.efficientnet_b0(stochastic_depth_prob=0.0)",
        "weights": "EfficientNet_B0_Weights.IMAGENET1K_V1",
        "num_feature_modules": n,
        "num_stage_groups": len(stages),
        "input_size": INPUT_SIZE,
        "stochastic_depth": 0.0,
        "stem": stem,
        "stages": stages,
        "final_conv": final_conv,
        "pool": {"channels": final_conv["channels"], "size": 1},
        "head": {
            "dropout": float(head[0].p),
            "in_features": int(head[1].in_features),
            "out_features": NUM_CLASSES,
        },
        "levels": _levels("efficientnet_b0", n),
    }


# ---------- E1 layer table ----------
from food101.models.e1 import CustomCNN  # noqa: E402

model = CustomCNN(num_classes=NUM_CLASSES, dropout=0.2)
model.eval()
rows: list[dict] = []


def add(layer, typ, kernel, stride, io, shape, params):
    rows.append({
        "layer": layer, "type": typ, "kernel": kernel, "stride": stride,
        "channels": io, "output_shape": [int(x) for x in shape], "params": params,
    })


x = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
s = model.stem(x); add("stem", "Conv2d+BN+ReLU", "3x3", 2, "3->32", s.shape[1:], 864 + 64); x = s
s = model.stage1[0](x); add("stage1.conv", "Conv2d+BN+ReLU", "3x3", 1, "32->32", s.shape[1:], 9216 + 64); x = s
x = model.stage1[1](x); add("stage1.pool", "MaxPool2d", "2x2", 2, "32->32", x.shape[1:], 0)
s = model.stage2[0](x); add("stage2.conv1", "Conv2d+BN+ReLU", "3x3", 1, "32->64", s.shape[1:], 18432 + 128); x = s
s = model.stage2[1](x); add("stage2.conv2", "Conv2d+BN+ReLU", "3x3", 1, "64->64", s.shape[1:], 36864 + 128); x = s
x = model.stage2[2](x); add("stage2.pool", "MaxPool2d", "2x2", 2, "64->64", x.shape[1:], 0)
s = model.stage3[0](x); add("stage3.conv1", "Conv2d+BN+ReLU", "3x3", 1, "64->128", s.shape[1:], 73728 + 256); x = s
s = model.stage3[1](x); add("stage3.conv2", "Conv2d+BN+ReLU", "3x3", 1, "128->128", s.shape[1:], 147456 + 256); x = s
x = model.stage3[2](x); add("stage3.pool", "MaxPool2d", "2x2", 2, "128->128", x.shape[1:], 0)
s = model.stage4[0](x); add("stage4.conv1", "Conv2d+BN+ReLU", "3x3", 1, "128->256", s.shape[1:], 294912 + 512); x = s
s = model.stage4[1](x); add("stage4.conv2", "Conv2d+BN+ReLU", "3x3", 1, "256->256", s.shape[1:], 589824 + 512); x = s
g = model.gap(x); add("gap", "AdaptiveAvgPool2d", "-", "-", "256->256", g.shape[1:], 0)
add("dropout", "Dropout(0.2)", "-", "-", "256->256", (256,), 0)
add("fc", "Linear", "-", "-", "256->101", (101,), 256 * 101 + 101)

total = sum(r["params"] for r in rows)
assert total == 1199173, f"E1 total {total} != 1199173"
(OUT / "e1_layers.json").write_text(
    json.dumps({"total": total, "layers": rows}, indent=2), encoding="utf-8"
)

info = {
    "mobilenet_v2": mobilenet_v2_info(),
    "efficientnet_b0": efficientnet_b0_info(),
}
(OUT / "architecture_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

print("done")
print("E1 total params:", total)
print("MobileNetV2 feature modules:", info["mobilenet_v2"]["num_feature_modules"])
print("EfficientNetB0 feature modules:", info["efficientnet_b0"]["num_feature_modules"])
