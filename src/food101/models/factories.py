"""Model factories, freezing policy and BatchNorm policy (CP4 / D1-D5).

Hard rules implemented here:
* explicit ``IMAGENET1K_V1`` weight enums -- never ``DEFAULT`` (G4.3, G4.4);
* EfficientNetB0 stochastic depth disabled (p = 0.0) (G4.4);
* shared classifier head H1: Dropout(0.2) + Linear(1280, 101) (G4.1/G4.2);
* pretrained backbones keep BatchNorm running statistics frozen: BN modules are
  forced to eval() after every ``model.train()`` (G4.5);
* fine-tuning levels are torchvision feature slices, not vague layer counts:
    MobileNetV2    L1 = features[17:19]  L2 = features[14:19]  L3 = all
    EfficientNetB0 L1 = features[7:9]    L2 = features[6:9]    L3 = all
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from torchvision.models import EfficientNet_B0_Weights, MobileNet_V2_Weights

from .e1 import CustomCNN

# Exact CP4 stage slices for the fine-tuning levels L1-L3.
UNFREEZE_SLICES = {
    "mobilenet_v2": {"L1": (17, 19), "L2": (14, 19), "L3": (0, 19)},
    "efficientnet_b0": {"L1": (7, 9), "L2": (6, 9), "L3": (0, 9)},
}

WEIGHTS = {
    "mobilenet_v2": MobileNet_V2_Weights.IMAGENET1K_V1,
    "efficientnet_b0": EfficientNet_B0_Weights.IMAGENET1K_V1,
}


def build_model(cfg: dict) -> nn.Module:
    family = cfg["experiment"]["family"]
    dropout = float(cfg["model"]["dropout"])
    num_classes = int(cfg["data"]["num_classes"])
    pretrained = cfg["experiment"]["init"] == "imagenet_v1"

    if family == "e1":
        model = CustomCNN(num_classes=num_classes, dropout=dropout)
    elif family == "mobilenet_v2":
        weights = WEIGHTS[family] if pretrained else None
        model = torchvision.models.mobilenet_v2(weights=weights)
        # features[0:19] is the whole backbone; the torchvision forward already
        # routes features -> avgpool -> classifier, so replacing the classifier
        # with H1 leaves the validated backbone untouched.
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout), nn.Linear(1280, num_classes))
    elif family == "efficientnet_b0":
        # Build with stochastic depth disabled, then load the V1 weights.
        model = torchvision.models.efficientnet_b0(
            weights=None,
            stochastic_depth_prob=float(cfg["model"]["stochastic_depth"]),
        )
        if pretrained:
            state = WEIGHTS[family].get_state_dict(progress=False)
            model.load_state_dict(state, strict=True)
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout), nn.Linear(1280, num_classes))
    else:  # pragma: no cover - resolve_config already rejects unknown families
        raise ValueError(f"unknown family: {family}")

    configure_trainable(model, cfg)
    return model


def is_pretrained(cfg: dict) -> bool:
    return cfg["experiment"]["init"] == "imagenet_v1"


def head_module(model: nn.Module) -> nn.Module:
    if hasattr(model, "classifier"):
        return model.classifier
    return model.fc


def unfrozen_modules(model: nn.Module, family: str, level: str) -> list[nn.Module]:
    if level == "L0":
        return []
    start, stop = UNFREEZE_SLICES[family][level]
    return list(model.features)[start:stop]


def configure_trainable(model: nn.Module, cfg: dict) -> None:
    """Set requires_grad exactly as the validated BN/fine-tuning policy says."""
    for p in model.parameters():
        p.requires_grad = True

    if not is_pretrained(cfg):
        return

    for p in model.features.parameters():
        p.requires_grad = False
    for module in unfrozen_modules(model, cfg["experiment"]["family"],
                                   cfg["experiment"]["level"]):
        for p in module.parameters():
            p.requires_grad = True
    for p in head_module(model).parameters():
        p.requires_grad = True


def apply_bn_policy(model: nn.Module, pretrained: bool) -> None:
    """Keep pretrained BatchNorm in eval mode (running stats frozen)."""
    if not pretrained:
        return
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()


def set_train_mode(model: nn.Module, pretrained: bool) -> None:
    """model.train() followed by re-applying the frozen BN policy."""
    model.train()
    apply_bn_policy(model, pretrained)


def bn_report(model: nn.Module) -> dict:
    total = training = 0
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
            total += 1
            training += int(m.training)
    return {"bn_modules": total, "bn_in_training_mode": training}


def param_report(model: nn.Module, cfg: dict) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_total = backbone_trainable = 0
    if hasattr(model, "features"):
        backbone_total = sum(p.numel() for p in model.features.parameters())
        backbone_trainable = sum(p.numel() for p in model.features.parameters()
                                 if p.requires_grad)
    head_total = sum(p.numel() for p in head_module(model).parameters())
    head_trainable = sum(p.numel() for p in head_module(model).parameters()
                         if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "backbone_total": backbone_total,
        "backbone_trainable": backbone_trainable,
        "head_total": head_total,
        "head_trainable": head_trainable,
        "level": cfg["experiment"]["level"],
    }


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    opt_cfg = cfg["optim"]
    wd = float(opt_cfg["weight_decay"])
    head_lr = float(opt_cfg["head_lr"])
    backbone_lr = float(opt_cfg["backbone_lr"])

    all_trainable = [p for p in model.parameters() if p.requires_grad]

    # Two groups only for the fine-tuning experiments, where the backbone and the
    # head have different learning rates (CP6).  Every other case (scratch, frozen,
    # and E1 which has no ``features`` trunk) uses a single group at the head LR.
    if cfg["experiment"]["mode"] == "finetune" and hasattr(model, "features"):
        backbone_params = [p for p in model.features.parameters() if p.requires_grad]
        head_params = [p for p in head_module(model).parameters() if p.requires_grad]
        groups = [
            {"params": backbone_params, "lr": backbone_lr, "name": "backbone"},
            {"params": head_params, "lr": head_lr, "name": "head"},
        ]
    else:
        groups = [{"params": all_trainable, "lr": head_lr, "name": "all"}]

    covered = sum(p.numel() for g in groups for p in g["params"])
    expected = sum(p.numel() for p in all_trainable)
    if covered != expected:
        raise RuntimeError(
            f"optimizer covers {covered} trainable parameters, model has {expected}")
    return torch.optim.AdamW(groups, weight_decay=wd)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict):
    s = cfg["optim"]["scheduler"]
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=float(s["factor"]),
        patience=int(s["patience"]), min_lr=float(s["min_lr"]),
    )


def weights_provenance(cfg: dict) -> dict:
    """Explicit record of which pretrained weights were used, with a file hash."""
    family = cfg["experiment"]["family"]
    if cfg["experiment"]["init"] != "imagenet_v1":
        return {"enum": None, "url": None, "sha256": None, "note": "random init"}
    enum = WEIGHTS[family]
    url = enum.url
    hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
    path = hub_dir / Path(url).name
    digest = None
    if path.exists():
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
    return {
        "enum": f"{type(enum).__name__}.{enum.name}",
        "value": str(enum),
        "url": url,
        "file": str(path),
        "sha256": digest,
    }
