"""Image transforms for training and evaluation (owner decision D5).

Train:
    convert("RGB")
    -> RandomResizedCrop(128, scale=(0.6, 1.0), ratio=(3/4, 4/3))
    -> RandomHorizontalFlip(0.5)
    -> ColorJitter(mild)
    -> ToTensor()
    -> Normalize(ImageNet mean/std)

Evaluation (used identically for validation and for the final test pass):
    convert("RGB")
    -> Resize(shorter side = 147, aspect ratio preserved)
    -> CenterCrop(128)
    -> ToTensor()
    -> Normalize(ImageNet mean/std)

The values are read from the YAML config, whose guard rails reject anything that
differs from the approved decisions.
"""

from __future__ import annotations

from torchvision import transforms as T

# Mild color jitter: the handoff asks for "mild color jitter" without numbers.
# These are the documented Phase 1 implementation values, kept in the YAML so
# they can be reviewed without touching code.
JITTER_KEYS = ("brightness", "contrast", "saturation", "hue")


def build_train_transform(cfg: dict) -> T.Compose:
    d = cfg["data"]
    size = int(d["image_size"])
    tt = d["train_transform"]
    rrc = tt["random_resized_crop"]
    jit = tt["color_jitter"]

    jitter = None
    if jit and any(float(jit.get(k, 0.0)) > 0 for k in JITTER_KEYS):
        jitter = T.ColorJitter(
            brightness=float(jit.get("brightness", 0.0)),
            contrast=float(jit.get("contrast", 0.0)),
            saturation=float(jit.get("saturation", 0.0)),
            hue=float(jit.get("hue", 0.0)),
        )

    ops = [
        T.RandomResizedCrop(
            size,
            scale=tuple(float(x) for x in rrc["scale"]),
            ratio=tuple(float(x) for x in rrc["ratio"]),
            interpolation=T.InterpolationMode.BILINEAR,
            antialias=True,
        ),
        T.RandomHorizontalFlip(p=float(tt["horizontal_flip"])),
    ]
    if jitter is not None:
        ops.append(jitter)
    ops += [T.ToTensor(), T.Normalize(mean=d["normalize"]["mean"], std=d["normalize"]["std"])]
    return T.Compose(ops)


def build_eval_transform(cfg: dict) -> T.Compose:
    d = cfg["data"]
    size = int(d["image_size"])
    short = int(d["eval_resize_short"])
    return T.Compose([
        T.Resize(short, interpolation=T.InterpolationMode.BILINEAR, antialias=True),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(mean=d["normalize"]["mean"], std=d["normalize"]["std"]),
    ])


def describe(cfg: dict) -> dict:
    """Machine-readable description stored with every run."""
    d = cfg["data"]
    return {
        "image_size": d["image_size"],
        "eval_resize_short": d["eval_resize_short"],
        "train": {
            "convert": "RGB",
            "random_resized_crop": d["train_transform"]["random_resized_crop"],
            "horizontal_flip": d["train_transform"]["horizontal_flip"],
            "color_jitter": d["train_transform"]["color_jitter"],
            "to_tensor": True,
            "normalize": d["normalize"],
        },
        "eval": {
            "convert": "RGB",
            "resize_short": d["eval_resize_short"],
            "center_crop": d["image_size"],
            "to_tensor": True,
            "normalize": d["normalize"],
        },
    }
