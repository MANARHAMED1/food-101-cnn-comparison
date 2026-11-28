"""Food-101 experiment framework (E1-E6).

Modules
-------
config      : YAML loading, defaults, and guard rails for approved constants
data        : split manifest, transforms, dataset, DataLoader factory
models      : E1 custom CNN, MobileNetV2 / EfficientNetB0 factories, freezing
training    : train/validate loops, checkpointing, scheduler and early stopping
evaluation  : metrics (top-1, top-5, macro F1, per-class P/R, confusion matrix)
utils       : seeding, run directories, environment metadata, logging
"""

__version__ = "1.0.0"
