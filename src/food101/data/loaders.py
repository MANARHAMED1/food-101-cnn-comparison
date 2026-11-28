"""DataLoader construction with the Phase 0-selected worker policy.

0.D/0.E evidence: w=4 is the throughput sweet spot on this 6C/12T CPU, worker
spawn costs 8-26 s per pool, and pin_memory+non_blocking gains +5.2 %.  Hence
persistent_workers=True pays that start-up once per run rather than once per
epoch (gap G5).
"""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader


def _worker_init(worker_id: int) -> None:
    # DataLoader seeds torch per worker; derive python/numpy seeds from it so
    # augmentation is reproducible but different across workers and epochs.
    base = torch.initial_seed() % (2 ** 32)
    random.seed(base)
    np.random.seed(base % (2 ** 32))


def make_loader(dataset, loader_cfg: dict, *, shuffle: bool,
                seed: int, epoch: int | None = None) -> DataLoader:
    num_workers = int(loader_cfg["num_workers"])
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(int(seed) + (0 if epoch is None else int(epoch)))
    kwargs = dict(
        batch_size=int(loader_cfg["batch_size"]),
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=bool(loader_cfg["pin_memory"]),
        drop_last=bool(loader_cfg["drop_last"]),
        worker_init_fn=_worker_init,
        generator=generator,
    )
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(loader_cfg["persistent_workers"])
        kwargs["prefetch_factor"] = int(loader_cfg["prefetch_factor"])
    return DataLoader(dataset, **kwargs)
