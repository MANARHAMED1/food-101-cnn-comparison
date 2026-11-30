# Food-101 CNN Comparison - Complete Project Documentation

**Project:** Food-101 image classification with PyTorch
**Study:** six official experiments across three architectures (E1-E6)
**Repository:** `https://github.com/MANARHAMED1/food-101-cnn-comparison`
**Documented snapshot:** `main`, commit `62728c1`
**Documentation date:** 2026-11-30
**Audience:** Data Engineering student with basic deep-learning knowledge

---

## About this document

This is the single reference for the whole project: what was built, why it was
built that way, how it runs, what was measured, and what remains uncertain. It is
written from the implementation and from the recorded artefacts, not from earlier
summaries. Where an earlier report contained an error, the correction in
`docs/ERRATA.md` is used.

The project contains four supporting documents:

| Document | Use it for |
|---|---|
| `docs/PROJECT_DIRECTORY_MAP.md` | Every directory and file, and what is committed vs local-only |
| `docs/EXECUTION_GUIDE.md` | Copy-paste PowerShell commands with verified arguments |
| `docs/DEEP_LEARNING_GLOSSARY.md` | Plain-language definitions and a learning path |
| `docs/PROJECT_ARCHITECTURE.md` | Mermaid diagrams of components, data flow and execution |

### Evidence labels used in this report

| Label | Meaning |
|---|---|
| **Verified** | Read directly from source code, configuration or a recorded artefact |
| **Measured** | A number produced by an experiment or benchmark and stored in `docs/` or `outputs/` |
| **Design intent** | A deliberate choice documented in code comments or the handoff, not a measured outcome |
| **Hypothesis** | A plausible explanation that the project did **not** prove |
| **Limitation** | A known gap that constrains how results may be interpreted |

No result in this document was invented or rounded up. Metric values are copied
from `outputs/eval/test/<EXP>/eval_test.json`; training values are copied from
each run's `summary.json` and `metrics.csv`. When a number is derived by
arithmetic, it is labelled as such.

---

## Table of contents

1. [Project overview and objectives](#chapter-1-project-overview-and-objectives)
2. [Dataset and preprocessing](#chapter-2-dataset-and-preprocessing)
3. [Model architectures](#chapter-3-model-architectures)
4. [Deep-learning foundations used by this project](#chapter-4-deep-learning-foundations-used-by-this-project)
5. [The six experiments](#chapter-5-the-six-experiments)
6. [Training lifecycle](#chapter-6-training-lifecycle)
7. [Phase 0 benchmarking and hardware decisions](#chapter-7-phase-0-benchmarking-and-hardware-decisions)
8. [Execution commands](#chapter-8-execution-commands)
9. [Testing and verification](#chapter-9-testing-and-verification)
10. [Results](#chapter-10-results)
11. [Reproducibility and troubleshooting](#chapter-11-reproducibility-and-troubleshooting)
12. [File inventory](#chapter-12-file-inventory)
13. [Glossary and learning guide](#chapter-13-glossary-and-learning-guide)

---

# Chapter 1: Project overview and objectives

## 1.1 The problem

Food-101 is a fine-grained image-classification dataset: 101 food categories,
1,000 photographs per category. Many classes are visually similar (for example
different cakes, pasta dishes or seafood plates), so a model must learn texture,
ingredients, plating and context rather than one obvious object shape.

The project asks a practical engineering question:

> On a 4 GB laptop GPU, how much accuracy can three representative CNN
> architectures reach on Food-101 when they are trained from scratch, with a
> frozen pretrained backbone, or with full fine-tuning - and what does each
> strategy cost in time, memory and engineering complexity?

## 1.2 The six official experiments

| ID | Architecture | Initialisation | Training strategy | Official? |
|---|---|---|---|---|
| E1 | Custom CNN (8 convolutions) | Random | From scratch | Yes |
| E2 | MobileNetV2 | Random | From scratch | Yes |
| E3 | MobileNetV2 | ImageNet-1k | Frozen backbone, head only | Yes |
| E4_L3 | MobileNetV2 | ImageNet-1k | Full fine-tune (L3) | Yes |
| E5 | EfficientNetB0 | ImageNet-1k | Frozen backbone, head only | Yes |
| E6_L3 | EfficientNetB0 | ImageNet-1k | Full fine-tune (L3) | Yes |

Four additional YAML files (`E4_L1`, `E4_L2`, `E6_L1`, `E6_L2`) implement partial
fine-tuning levels. They are verified code but **not part of the official study**.
`scripts/train.py` refuses to train them unless `--allow-nonofficial` is passed.

## 1.3 What the project produced

| Deliverable | Location | Status |
|---|---|---|
| Reproducible training pipeline | `src/food101/`, `scripts/train.py` | Verified in code |
| Frozen split manifest | `data/splits/splits.csv` | 101,000 rows, SHA-256 pinned |
| Six trained runs | `outputs/runs/<RUN>/` | Local-only, complete |
| One authorised test evaluation per model | `outputs/eval/test/<EXP>/` | Local-only, complete |
| Read-only Streamlit dashboard | `dashboard/` | 7 pages, 50 tests |
| Phase 0 and audit reports | `docs/` | Committed Markdown |
| Public repository | GitHub, `main` at `62728c1` | 146 tracked files |

## 1.4 Headline result

**Verified from `outputs/eval/test/E6_L3/eval_test.json`:** EfficientNetB0 with
full fine-tuning (E6_L3) reached **75.19% Top-1**, **92.88% Top-5**, macro-F1
**75.17%** and test loss **0.9172** on the 25,250-image official test split.

The full ranking on every metric is:

```
E6_L3 > E4_L3 > E2 > E1 > E5 > E3
```

## 1.5 Constraints that shaped the design

| Constraint | Measured value | Consequence |
|---|---|---|
| GPU | NVIDIA GTX 1650 Mobile, 4,096 MiB, compute capability 7.5 | No Tensor Cores; small VRAM |
| Practical tensor budget | About 2.8 GiB after driver/context overhead | Batch 64 at 128 px, FP32 |
| CPU | Intel i7-9750H, 6 cores / 12 threads | 4 DataLoader workers chosen |
| RAM | 16 GiB installed, 15.854 GiB visible | No full in-RAM image cache |
| Storage | Single NVMe SSD, about 48 GiB free during training | JPEG streaming, no dataset copy |
| Driver | 512.78, CUDA 11.6 ceiling | PyTorch cu118 wheels |
| Time budget | One overnight queue | 30-50 epochs per model, 128 px |

The complete rationale is in Chapter 7.

## 1.6 How to read the project

A useful reading order for a newcomer:

1. Chapter 2 for the data and the split.
2. Chapter 4 for the vocabulary, if any term is unfamiliar.
3. Chapter 3 for the three networks.
4. Chapter 5 for what each experiment changes.
5. Chapter 6 for what happens during one run.
6. Chapter 10 for the results.
7. Chapter 11 before trying to reproduce anything.

---

# Chapter 2: Dataset and preprocessing

## 2.1 Food-101 at a glance

| Property | Value | Source |
|---|---:|---|
| Classes | 101 | `meta/classes.txt` |
| Images | 101,000 | 101 classes x 1,000 |
| Official train pool | 75,750 | `meta/train.txt` |
| Official test set | 25,250 | `meta/test.txt` |
| Image format | JPEG | full decode of all files |
| Median resolution | 512 x 512 | `docs/dataset_dimensions.csv` |
| Distinct resolutions | 464 | measured |
| Corrupt files | 0 | full decode |
| Grayscale files | 3 | measured |

The three grayscale files are:

```
images/bread_pudding/1375816.jpg
images/lasagna/3787908.jpg
images/steak/1340977.jpg
```

They matter because a raw `ToTensor()` on a single-channel image returns shape
`(1, H, W)`, which would crash a batch expecting `(3, H, W)`. The dataset class
therefore always calls `Image.open(...).convert("RGB")` before the transform
(`src/food101/data/dataset.py`).

## 2.2 Why the dataset was inspected before writing the pipeline

A missing class, a truncated JPEG or a mismatched label index can waste hours of
GPU time and silently invalidate a comparison. Phase 0 therefore checked:

- the archive listing before extraction;
- every JPEG by full decode, not just by opening the header;
- folder names against `classes.txt`;
- official train/test lists against files on disk;
- overlap between splits;
- image dimensions and aspect ratios.

The results are recorded in `docs/DATASET_INSPECTION.md`. The archive was
4,996,278,331 bytes and byte-exact against the server's `Content-Length`.
Extraction produced 101,008 files (101,000 images plus 8 metadata/licence files)
in 4.769 GiB.

## 2.3 The split protocol

The official Food-101 test set is preserved untouched and used **once**, after all
training and model selection are finished. The official training pool is divided
90/10 into train and validation, stratified per class.

### Procedure (verified in `src/food101/data/splits.py`)

1. Read `meta/classes.txt`; its line order defines label indices 0-100.
2. Read `meta/test.txt`; those 25,250 ids become the test split.
3. Read `meta/train.txt`; those 75,750 ids form the pool.
4. For each class, in sorted class order:
   - sort the class ids;
   - shuffle them with `random.Random(42)`;
   - `n_val = round(0.10 * 750) = 75`;
   - first 75 ids -> validation;
   - remaining 675 ids -> training.
5. Emit one row per image on disk, sorted by id:
   `relpath,class,label,split`.

### Resulting sizes

| Split | Images | Per class | Purpose |
|---|---:|---:|---|
| Train | 68,175 | 675 | Parameter updates |
| Validation | 7,575 | 75 | Checkpoint selection and early stopping |
| Test | 25,250 | 250 | One final held-out estimate |

Manifest SHA-256:

```
3897ff22099fe5ec2af5dbaa47263574f2119727cb19029c4dd4b0517b288fe2
```

This hash is pinned in `src/food101/data/splits.py` (`EXPECTED_SHA256`) and
checked by the dashboard loader.

### Why 90/10 and not 80/20?

The validation split is used only to choose an epoch and stop training. A 10%
holdout (7,575 images) is large enough for a stable validation loss while leaving
675 images per class for learning. A larger validation split would reduce the
training set, which matters more on a small GPU budget.

### Leakage

The project verified **identifier-level** leakage: no `relpath` appears in two
splits, all 101,000 files are covered exactly once, and the official train/test
boundary is respected. It did **not** run perceptual hashing, so near-duplicate
photos across the official boundary may exist. This is a documented limitation of
Food-101, not a defect introduced by this project.

## 2.4 The dataset class

`src/food101/data/dataset.py` defines `Food101Dataset`:

```python
class Food101Dataset(Dataset):
    def __init__(self, records: list[dict], root: str | Path, transform,
                 with_path: bool = False):
        ...
    def __getitem__(self, index: int):
        rec = self.records[index]
        path = self.root / rec["relpath"]
        with Image.open(path) as im:
            image = im.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
        if self.with_path:
            return image, rec["label"], rec["relpath"]
        return image, rec["label"]
```

Design choices:

- **Lazy JPEG reading.** No cache. Phase 0 showed JPEG decode is cheap relative to
  GPU time at 128 px, and a full uint8 cache would not fit comfortably in RAM.
- **Always RGB.** Handles the three grayscale files.
- **Records, not folder scans.** The manifest is the single source of truth, so
  train/validation/test membership cannot drift.

## 2.5 Training transform

Implemented in `src/food101/data/transforms.py` and driven by the YAML config:

```
convert("RGB")
-> RandomResizedCrop(128, scale=(0.6, 1.0), ratio=(0.75, 4/3), bilinear, antialias)
-> RandomHorizontalFlip(p=0.5)
-> ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)
-> ToTensor()
-> Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

Why each operation exists:

| Operation | Purpose |
|---|---|
| RandomResizedCrop | Scale/translation invariance; forces the model to use object parts |
| Horizontal flip | Cheap geometric augmentation; food is roughly mirror-symmetric |
| Mild colour jitter | Lighting and white-balance variation between photos |
| ImageNet normalisation | Keeps inputs in the range expected by pretrained weights |

The crop scale `(0.6, 1.0)` means the model may see as little as 60% of the image
area. This is aggressive enough to regularise a small dataset but not so
aggressive that the food is usually cut away.

## 2.6 Evaluation transform

Used identically for validation and test:

```
convert("RGB")
-> Resize(shorter side = 147, bilinear, antialias)
-> CenterCrop(128)
-> ToTensor()
-> Normalize(ImageNet mean/std)
```

Why 147? With the standard 0.875 crop ratio, `ceil(128 / 0.875) = 147`. Resizing
the short side to 147 and centre-cropping 128 preserves the aspect ratio and
avoids the distortion that a direct resize to 128 x 128 would introduce. An
earlier report said 146; `docs/ERRATA.md` corrects it to 147, and the code and
config enforce 147.

## 2.7 DataLoader policy

`src/food101/data/loaders.py` builds the loaders with:

| Setting | Value | Reason |
|---|---:|---|
| `batch_size` | 64 | Phase 0 throughput/memory sweet spot |
| `num_workers` | 4 | Best throughput on 6C/12T |
| `pin_memory` | True | +4.4% with a real GPU consumer |
| `non_blocking` | True (in the loop) | +0.8% on top |
| `persistent_workers` | True | Avoid the per-epoch worker-pool spawn (about 8-9 s) |
| `prefetch_factor` | 2 | Default pipelining |
| `drop_last` | False | Keep all samples; final batch may be smaller |

The shuffle generator is seeded from the run seed. Worker processes derive Python
and NumPy seeds from PyTorch's per-worker seed, so augmentation is reproducible
but different across workers.

**Documented limitation:** with `persistent_workers=True`, PyTorch does not
re-seed map-style dataset workers when an epoch iterator is recreated. A resumed
run therefore sees the same sample order but a different augmentation stream than
an uninterrupted run. The project measured this effect in the smoke protocol and
kept the approved setting; it is not a defect, but it means bit-exact resume is
not guaranteed.

## 2.8 Input tensor shape

One batch has shape `(64, 3, 128, 128)` in FP32. After the model, logits have
shape `(64, 101)`. The target is an integer tensor of shape `(64,)` with values
0-100.

---

# Chapter 3: Model architectures

## 3.1 Common classifier head

MobileNetV2 and EfficientNetB0 both end with a 1,280-dimensional feature vector.
The project replaces the original 1,000-class ImageNet classifier with a shared
head:

```python
nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(1280, 101),
)
```

Parameter count of the head:

```
1280 * 101 + 101 = 129,381
```

Dropout 0.2 is a regulariser: during training it randomly zeroes 20% of the
features, which prevents the classifier from relying on one activation. It is
disabled at evaluation time.

## 3.2 E1: Custom CNN

`src/food101/models/e1.py` defines `CustomCNN`. It is deliberately small and
fully specified rather than borrowed from a library.

### Layer structure

| Stage | Operation | Output shape (N, C, H, W) |
|---|---|---|
| Input | RGB image | (N, 3, 128, 128) |
| Stem | Conv 3x3, stride 2, 32 ch + BN + ReLU | (N, 32, 64, 64) |
| Stage 1 | Conv 3x3, 32 ch + BN + ReLU, MaxPool 2x2 | (N, 32, 32, 32) |
| Stage 2 | 2x [Conv 3x3, 64 ch + BN + ReLU], MaxPool 2x2 | (N, 64, 16, 16) |
| Stage 3 | 2x [Conv 3x3, 128 ch + BN + ReLU], MaxPool 2x2 | (N, 128, 8, 8) |
| Stage 4 | 2x [Conv 3x3, 256 ch + BN + ReLU], no pool | (N, 256, 8, 8) |
| GAP | Adaptive average pool to 1x1 | (N, 256, 1, 1) |
| Flatten | | (N, 256) |
| Dropout | p = 0.2 | (N, 256) |
| Linear | 256 -> 101 | (N, 101) |

Eight convolutions in total: 1 stem + 1 + 2 + 2 + 2.

### Why these choices

- **Stride-2 stem** halves the spatial size immediately, which saves compute on a
  small GPU.
- **No convolution bias** because each convolution is followed by BatchNorm. BN
  subtracts the mean, so a bias would be redundant.
- **Max pooling after stages 1-3** grows the receptive field and reduces memory.
- **Global average pooling** replaces a large flatten layer. It has no parameters
  and makes the classifier independent of the exact spatial size.
- **Kaiming normal initialisation** (`fan_out`, ReLU) is appropriate for stacks of
  convolutions with ReLU.

### Parameter derivation

| Component | Calculation | Parameters |
|---|---|---:|
| Stem conv | 3 x 32 x 3 x 3 | 864 |
| Stem BN | 2 x 32 | 64 |
| Stage 1 conv | 32 x 32 x 3 x 3 | 9,216 |
| Stage 1 BN | 2 x 32 | 64 |
| Stage 2 convs | 32x64x9 + 64x64x9 | 55,296 |
| Stage 2 BN | 2 x (64 + 64) | 256 |
| Stage 3 convs | 64x128x9 + 128x128x9 | 221,184 |
| Stage 3 BN | 2 x (128 + 128) | 512 |
| Stage 4 convs | 128x256x9 + 256x256x9 | 884,736 |
| Stage 4 BN | 2 x (256 + 256) | 1,024 |
| Linear | 256 x 101 + 101 | 25,957 |
| **Total** | | **1,199,173** |

This matches `outputs/runs/E1_.../model.json` and the Phase 0 measurement exactly.

## 3.3 E2-E4: MobileNetV2

Built with `torchvision.models.mobilenet_v2`. The feature extractor has 19
modules:

- module 0: 3x3 stride-2 stem, 32 channels;
- modules 1-17: 17 inverted-residual blocks in 7 stage groups;
- module 18: 1x1 convolution to 1,280 channels.

At 128 px the spatial sizes are 64 -> 64 -> 32 -> 16 -> 8 -> 8 -> 4 -> 4, then
global average pooling to 1x1.

### Inverted residual block in one paragraph

A normal residual block compresses channels, applies a 3x3 convolution, then
expands. MobileNetV2 inverts this: it first expands the channels (expansion
factor `t`, usually 6), applies a depthwise 3x3 convolution (one filter per input
channel, very cheap), then projects back to a smaller number of channels with a
1x1 convolution. A residual connection is added when the shape is unchanged.
This gives a good accuracy/compute trade-off for mobile hardware.

### Parameter split

| Component | Parameters |
|---|---:|
| Backbone (`features`) | 2,223,872 |
| Head (`classifier`) | 129,381 |
| **Total** | **2,353,253** |

### Fine-tuning slices

`src/food101/models/factories.py` defines exact slices, not vague "last N layers":

| Level | Slice | Modules | Meaning |
|---|---|---|---|
| L0 | none | 0 | Head only; backbone frozen |
| L1 | `features[17:19]` | 2 | Last inverted block + final 1x1 conv |
| L2 | `features[14:19]` | 5 | Last two stage groups + final conv |
| L3 | `features[0:19]` | 19 | Whole backbone |

Only L3 is used by the official experiments E4_L3 and E6_L3.

## 3.4 E5-E6: EfficientNetB0

Built with:

```python
torchvision.models.efficientnet_b0(
    weights=None,
    stochastic_depth_prob=0.0,
)
```

then ImageNet V1 weights are loaded explicitly when the experiment is pretrained.

The feature extractor has 9 modules:

- module 0: 3x3 stride-2 stem, 32 channels;
- modules 1-7: 7 MBConv stage groups;
- module 8: 1x1 convolution to 1,280 channels.

At 128 px the spatial path is 64 -> 64 -> 32 -> 16 -> 8 -> 8 -> 4 -> 4, then
global average pooling.

### MBConv in one paragraph

An MBConv block expands channels with a 1x1 convolution, applies a depthwise
convolution (3x3 or 5x5), applies squeeze-and-excitation (a small attention
mechanism that rescales channels), then projects back with a 1x1 convolution. A
residual connection is used when input and output shapes match. EfficientNetB0
balances depth, width and resolution with a compound scaling rule.

### Why stochastic depth is 0.0

Stochastic depth randomly drops entire residual branches during training. It is a
strong regulariser designed for very large datasets. At 128 px and 68k training
images, the project disables it (`p = 0.0`) so the model does not lose capacity.
The guard rail in `config.py` rejects any other value.

### Parameter split

| Component | Parameters |
|---|---:|
| Backbone (`features`) | 4,007,548 |
| Head (`classifier`) | 129,381 |
| **Total** | **4,136,929** |

E6_L3 is therefore 1.76x larger than MobileNetV2.

## 3.5 Freezing and trainability

`configure_trainable` in `factories.py` implements one rule:

1. Start with every parameter trainable.
2. If the model is not pretrained, stop.
3. If pretrained, freeze every backbone parameter.
4. Re-enable the modules in the selected fine-tuning slice.
5. Always enable the head.

For L0 (frozen), only the 129,381 head parameters train. For L3 (full fine-tune),
all parameters train, but the backbone uses a smaller learning rate.

## 3.6 BatchNorm policy

BatchNorm normalises activations using a running mean and variance. Those
statistics are estimated during training. If a pretrained backbone is fine-tuned
on a small new dataset, updating the running statistics can destroy the useful
ImageNet statistics, especially with batch size 64 and a different image
distribution.

The project therefore keeps **all BatchNorm modules in eval mode for every
pretrained run**, including full fine-tuning:

```python
def apply_bn_policy(model, pretrained):
    if not pretrained:
        return
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()
```

`set_train_mode` calls `model.train()` and then re-applies this policy. The
training loop also re-applies it after every optimizer step, so no code path can
accidentally leave a pretrained BN layer in training mode.

At L3 the affine parameters (`weight`, `bias`) still receive gradients; only the
running mean/variance are frozen. This is a conservative choice: it may slightly
reduce fine-tuning accuracy compared with updating the statistics, but it makes
the comparison cleaner and avoids a known failure mode on small datasets.

## 3.7 Optimizer parameter groups

`build_optimizer` creates:

- **one group** for scratch, frozen and E1 runs, all at the head learning rate
  `1e-3`;
- **two groups** only for fine-tuning runs with a `features` trunk:
  - backbone at `1e-4`;
  - head at `1e-3`.

The function checks that the union of the groups covers every trainable parameter
and raises `RuntimeError` otherwise. This prevents a silent bug where some
parameters never update.

## 3.8 Architecture comparison

| Property | E1 Custom CNN | MobileNetV2 | EfficientNetB0 |
|---|---:|---:|---:|
| Total parameters | 1,199,173 | 2,353,253 | 4,136,929 |
| Backbone/trunk parameters | 1,173,216 (convolutional trunk) | 2,223,872 | 4,007,548 |
| Head parameters | 25,957 (Linear 256->101) | 129,381 | 129,381 |
| Pretrained option | No | Yes | Yes |
| Depthwise separable conv | No | Yes | Yes |
| Attention (squeeze-excite) | No | No | Yes |
| Stochastic depth | No | No | Disabled (0.0) |
| BN policy | Training mode | Frozen when pretrained | Frozen when pretrained |

---

# Chapter 4: Deep-learning foundations used by this project

This chapter explains the concepts that appear in the code. Each definition is
followed by a concrete project example.

## 4.1 Image classification as a function

A classifier is a function `f(image) -> probability vector`. For Food-101 the
vector has 101 entries. The predicted class is the index with the largest entry.

Training adjusts the function's parameters so that the correct class receives a
high probability.

## 4.2 Convolution

A convolution slides a small filter (here 3x3) over the image and computes a dot
product at each position. Early filters detect edges and colours; deeper filters
detect textures and object parts.

In E1 the first convolution maps 3 RGB channels to 32 feature maps. Each feature
map is a filtered version of the image.

## 4.3 BatchNorm

BatchNorm normalises each channel across the batch:

```
y = gamma * (x - mean_batch) / sqrt(var_batch + eps) + beta
```

It stabilises training and allows higher learning rates. At inference it uses
running statistics instead of batch statistics.

The project's frozen-BN policy is explained in Section 3.6.

## 4.4 ReLU

`ReLU(x) = max(0, x)`. It introduces non-linearity; without it, stacked
convolutions would collapse into one linear operation. E1 uses `ReLU(inplace=True)`
to save memory.

## 4.5 Pooling and global average pooling

Max pooling takes the maximum in each small window, reducing spatial size.
Global average pooling averages each channel over the whole feature map.

E1's stage 4 output is `256 x 8 x 8`. GAP turns it into `256 x 1 x 1`, then a
flatten to 256 values. This is why the classifier is a single `Linear(256, 101)`.

## 4.6 Dropout

During training, dropout randomly sets a fraction of activations to zero. This
prevents co-adaptation and acts as an ensemble of subnetworks. At evaluation it
is disabled.

The project uses `p = 0.2` before the final linear layer in all three
architectures.

## 4.7 Logits, softmax and cross-entropy

The network outputs **logits** (unnormalised scores). Softmax converts them to
probabilities:

```
p_i = exp(z_i) / sum_j exp(z_j)
```

Cross-entropy loss is:

```
L = -log(p_correct)
```

It penalises confident wrong predictions heavily. The project uses
`nn.CrossEntropyLoss` with `label_smoothing=0.0`; PyTorch applies softmax
internally, so the model returns logits, not probabilities.

## 4.8 Backpropagation and the optimizer

Backpropagation computes the gradient of the loss with respect to every
parameter. The optimizer updates the parameters.

The project uses **AdamW**:

- Adam maintains a moving average of gradients (first moment) and squared
  gradients (second moment), giving each parameter an adaptive step size;
- AdamW decouples weight decay from the gradient update, which is the correct
  formulation for regularisation.

Settings: weight decay `1e-4`, head learning rate `1e-3`, backbone `1e-4` when
fine-tuning.

## 4.9 Learning-rate scheduling

`ReduceLROnPlateau` reduces the learning rate when validation loss stops
improving:

- factor `0.1`;
- patience `3` epochs;
- minimum learning rate `1e-6`;
- mode `min` because lower loss is better.

Example from E1 (`train.log`): the learning rate was `1e-3` for epochs 1-25,
`1e-4` for epochs 26-38 and `1e-5` for epochs 39-50. The run ended before
reaching `min_lr=1e-6`.

## 4.10 Early stopping and checkpoint selection

The project monitors **validation loss**, not accuracy:

- patience `8` epochs;
- `restore_best=True`;
- best checkpoint = lowest validation loss.

Why loss rather than Top-1? Loss measures calibration as well as ranking. A model
can become more accurate but more over-confident, so its loss rises while Top-1
also rises. E6 is the clearest example: validation Top-1 peaked at epoch 10
(0.7302) but validation loss was worse than at epoch 4, so epoch 4 was selected.

## 4.11 Transfer learning and fine-tuning

**Transfer learning** means starting from weights trained on another dataset
(ImageNet). The pretrained features already detect edges, textures and object
parts, so the model needs less data and time.

Three strategies appear in this project:

| Strategy | What trains | What stays fixed |
|---|---|---|
| From scratch | Everything | Nothing |
| Frozen backbone | Head only | Backbone weights and BN statistics |
| Full fine-tune (L3) | Everything | BN running statistics |

The frozen strategy is cheap but can underfit a new domain. Full fine-tuning is
more accurate but overfits faster. The results in Chapter 10 show exactly this
trade-off.

## 4.12 Metrics

### Top-1 accuracy

Fraction of images whose highest-probability class is correct.

### Top-5 accuracy

Fraction of images where the correct class is among the five highest
probabilities. It is useful when classes are visually similar.

### Macro-F1

For each class:

```
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 * precision * recall / (precision + recall)
```

Macro-F1 averages F1 over all 101 classes with equal weight. Unlike plain
accuracy, it does not let a few large classes dominate. Food-101 is balanced, so
macro-F1 and accuracy are close; the small gap is still informative.

### Confusion matrix

A 101 x 101 table where entry `(i, j)` counts images whose true class is `i` and
predicted class is `j`. The diagonal is correct predictions. The project stores
the matrix as JSON and as `.npy`.

## 4.13 Seeds and determinism

`seed_all(42)` seeds Python, NumPy, PyTorch and CUDA. It also sets:

```python
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = False
```

`benchmark=False` keeps the same algorithm choice as the Phase 0 benchmarks.
`deterministic=False` allows cuDNN to use non-deterministic algorithms, which is
faster. The project therefore does **not** promise bit-exact repeatability across
runs; it promises a fixed protocol.

## 4.14 Precision

FP32 means 32-bit floating point. AMP (automatic mixed precision) would use FP16
for some operations. Phase 0 measured AMP as **slower** on this GPU because it has
no Tensor Cores, so the project uses FP32 everywhere. The guard rail rejects any
other precision.

---

# Chapter 5: The six experiments

Each experiment changes one or two factors while keeping the protocol fixed:
same manifest, 128 px, batch 64, FP32, seed 42, AdamW, ReduceLROnPlateau,
early-stopping rule and evaluation transform. This is what makes the comparison
meaningful.

## 5.1 E1 - Custom CNN from scratch

**Config:** `configs/E1.yaml`
**Run:** `outputs/runs/E1_scratch_L0_20261117-223600_b441dc05`
**Config hash:** `b441dc0579b967b7ce61247624dcd0cf1c0dcbb80967db9640854fdac090032a`

| Item | Value |
|---|---|
| Family | `e1` |
| Initialisation | Random |
| Mode | Scratch |
| Trainable | All 1,199,173 parameters |
| BatchNorm | Training mode |
| Learning rate | 1e-3, single AdamW group |
| Epoch budget | 50 |
| Epochs run | 50 |
| Best epoch | 46 |
| Early stop | No |

**Purpose:** provide a small, fully controlled baseline that does not depend on
torchvision. If E1 were close to the pretrained models, the value of pretraining
would be questionable. It reached 69.44% test Top-1.

**Interpretation:** a compact CNN trained from scratch is surprisingly strong at
128 px. It beats the frozen pretrained MobileNetV2 (E3) by 10.82 pp and is
statistically indistinguishable from MobileNetV2 trained from scratch (E2).

## 5.2 E2 - MobileNetV2 from scratch

**Config:** `configs/E2.yaml`
**Run:** `outputs/runs/E2_scratch_L0_20261118-012258_b519db3e`
**Config hash:** `b519db3e5a383b08548338cd378733d9dd64c387df21c5aa287bdaee6898e76f`

| Item | Value |
|---|---|
| Family | `mobilenet_v2` |
| Initialisation | Random |
| Mode | Scratch |
| Trainable | All 2,353,253 parameters |
| BatchNorm | Training mode |
| Learning rate | 1e-3, single AdamW group |
| Epoch budget | 50 |
| Epochs run | 45 |
| Best epoch | 37 |
| Early stop | Yes, at epoch 45 |

**Purpose:** test whether a modern efficient architecture helps when it cannot
use pretrained features.

**Interpretation:** E2 matches E1 almost exactly (+0.11 pp Top-1). Architecture
alone does not help at this data scale; pretraining and fine-tuning do. E2
overfits moderately (train Top-1 0.7935 vs validation 0.6461 at the final epoch).

## 5.3 E3 - MobileNetV2 with a frozen ImageNet backbone

**Config:** `configs/E3.yaml`
**Run:** `outputs/runs/E3_frozen_L0_20261118-033459_63bf0c67`
**Config hash:** `63bf0c675b530d4a5ca78195cf3bc837638f637dea900cf7452895607dd469f3`

| Item | Value |
|---|---|
| Family | `mobilenet_v2` |
| Initialisation | ImageNet-1k (`IMAGENET1K_V1`) |
| Mode | Frozen |
| Trainable | Head only, 129,381 parameters |
| BatchNorm | Eval mode, running statistics frozen |
| Learning rate | 1e-3, single AdamW group |
| Epoch budget | 30 |
| Epochs run | 30 |
| Best epoch | 27 |
| Early stop | No |

**Purpose:** measure how far generic ImageNet features transfer to 101
fine-grained food classes without adaptation.

**Interpretation:** this is the weakest model (58.62% Top-1). ImageNet features
encode generic objects, not the subtle differences between food classes. The head
can only reweight frozen features. This result motivates fine-tuning.

**Operational note:** epoch 23 took 10,044 s (about 2.8 h) instead of the normal
~2 min. The GPU stayed at or below 82 degC, there was no OOM or traceback, and
training recovered in epoch 24. The cause was not identified; it is recorded as a
transient stall, not a training failure.

## 5.4 E4_L3 - MobileNetV2 full fine-tune

**Config:** `configs/E4_L3.yaml`
**Run:** `outputs/runs/E4_finetune_L3_20261118-073016_abb4744f`
**Config hash:** `abb4744fc9d98bbe8794178e1afbc4c1e6d2d823a23ac0b37c3f8fdf7c8cf70a`

| Item | Value |
|---|---|
| Family | `mobilenet_v2` |
| Initialisation | ImageNet-1k |
| Mode | Fine-tune |
| Level | L3 (whole backbone) |
| Trainable | All 2,353,253 parameters |
| BatchNorm | Eval mode, running statistics frozen |
| Learning rates | Head 1e-3, backbone 1e-4 (two AdamW groups) |
| Epoch budget | 30 |
| Epochs run | 19 |
| Best epoch | 11 |
| Early stop | Yes, at epoch 19 |

**Purpose:** adapt the pretrained features to food. This is the standard
transfer-learning recipe: small backbone learning rate, larger head learning
rate.

**Interpretation:** E4 improves on frozen E3 by **+12.24 pp Top-1**. It is the
second-best model overall. It overfits significantly after epoch 11: training loss
keeps falling while validation loss rises, which is why early stopping restores
epoch 11.

## 5.5 E5 - EfficientNetB0 with a frozen ImageNet backbone

**Config:** `configs/E5.yaml`
**Run:** `outputs/runs/E5_frozen_L0_20261118-082659_1fcb6b1d`
**Config hash:** `1fcb6b1dfd70743592638e86f9708566bba1cbd6d3f8722110889b77f614e87c`

| Item | Value |
|---|---|
| Family | `efficientnet_b0` |
| Initialisation | ImageNet-1k (`IMAGENET1K_V1`) |
| Mode | Frozen |
| Trainable | Head only, 129,381 parameters |
| BatchNorm | Eval mode |
| Stochastic depth | 0.0 |
| Learning rate | 1e-3, single AdamW group |
| Epoch budget | 30 |
| Epochs run | 30 |
| Best epoch | 30 (final epoch) |
| Early stop | No |

**Purpose:** repeat the frozen-backbone test with a stronger, larger pretrained
backbone.

**Interpretation:** E5 (63.39%) beats frozen MobileNetV2 E3 (58.62%) by 4.77 pp,
so a better backbone helps even when frozen. It is still 11.80 pp behind its
fine-tuned counterpart E6_L3. E5 had not plateaued at epoch 30: its best epoch was
the final one, so the 30-epoch budget limited it.

## 5.6 E6_L3 - EfficientNetB0 full fine-tune

**Config:** `configs/E6_L3.yaml`
**Run:** `outputs/runs/E6_finetune_L3_20261118-093917_d6dc9adc`
**Config hash:** `d6dc9adc2210e163e6acca9919f464e6ba2907e66cee261969f5f52dbb2771ae`

| Item | Value |
|---|---|
| Family | `efficientnet_b0` |
| Initialisation | ImageNet-1k |
| Mode | Fine-tune |
| Level | L3 (whole backbone) |
| Trainable | All 4,136,929 parameters |
| BatchNorm | Eval mode |
| Stochastic depth | 0.0 |
| Learning rates | Head 1e-3, backbone 1e-4 |
| Epoch budget | 30 |
| Epochs run | 12 |
| Best epoch | 4 |
| Early stop | Yes, at epoch 12 |

**Purpose:** test the strongest available combination on this hardware: the best
pretrained backbone plus full adaptation.

**Interpretation:** E6 is the best model on every test metric (75.19% Top-1). It
improves on frozen E5 by **+11.80 pp** and on E4_L3 by **+4.33 pp**. It also
overfits fastest: the best validation loss occurs at epoch 4, after which training
loss falls to 0.19 while validation loss rises. The project selected epoch 4 by
the frozen rule and did not use the higher-accuracy epoch 10.

## 5.7 What the six experiments isolate

| Comparison | Difference isolated | Observed effect (test Top-1) |
|---|---|---|
| E1 vs E2 | Architecture, both scratch | +0.11 pp (no meaningful difference) |
| E3 vs E4_L3 | Frozen vs full fine-tune, MobileNetV2 | +12.24 pp |
| E5 vs E6_L3 | Frozen vs full fine-tune, EfficientNetB0 | +11.80 pp |
| E3 vs E5 | MobileNetV2 vs EfficientNetB0, both frozen | +4.77 pp |
| E4_L3 vs E6_L3 | MobileNetV2 vs EfficientNetB0, both fine-tuned | +4.33 pp |
| E2 vs E4_L3 | Scratch vs fine-tune, MobileNetV2 | +1.31 pp |

The last row is important: fine-tuning a pretrained MobileNetV2 only beats
training it from scratch by 1.31 pp at 128 px. Pretraining helps, but on this
dataset and resolution the gap is smaller than the gap between frozen and
fine-tuned.

---

# Chapter 6: Training lifecycle

This chapter follows one run from command line to final summary. The entry point
is `scripts/train.py`; the loop is `src/food101/training/engine.py`.

## 6.1 End-to-end flow

```mermaid
flowchart TD
    A[scripts/train.py --config] --> B[load_config]
    B --> C{Config valid and official?}
    C -- no --> R1[Exit 5 unless --allow-nonofficial]
    C -- yes --> D[AC power check]
    D --> E[seed_all 42]
    E --> F{Resume?}
    F -- no --> G[create_run_dir]
    F -- yes --> H[derive run dir and verify config hash]
    G --> I[write config_resolved.json, env.json]
    H --> I
    I --> J[load manifest and build datasets]
    J --> K[build model and optimizer]
    K --> L[write model.json]
    L --> M[Thermal pre-flight]
    M --> N[fit loop]
    N --> O[last.pt every epoch; best.pt on improvement]
    O --> P{Early stop or budget end?}
    P -- no --> N
    P -- yes --> Q[restore best.pt]
    Q --> S[write summary.json]
```

## 6.2 Configuration loading and guard rails

`load_config` performs four steps:

1. read YAML with `yaml.safe_load`;
2. deep-merge with `DEFAULTS`;
3. derive fields (max epochs, weights enum, experiment name);
4. validate every approved constant.

The guard is intentionally strict. A typo in a YAML file cannot silently change
the experimental design. Examples of rejected values:

- image size other than 128;
- batch size other than 64;
- precision other than FP32;
- gradient accumulation other than 1;
- dropout other than 0.2;
- stochastic depth other than 0.0;
- scheduler other than `ReduceLROnPlateau(factor=0.1, patience=3, min_lr=1e-6)`;
- early-stopping patience other than 8;
- a config flagged official whose family/mode/level does not match
  `OFFICIAL_SIGNATURES`.

## 6.3 Run directory and metadata

A new run gets a directory:

```
outputs/runs/<ID>_<mode>_<level>_<YYYYmmdd-HHMMSS>_<hash8>/
```

Example:

```
E6_finetune_L3_20261118-093917_d6dc9adc/
```

Contents written at start:

| File | Content |
|---|---|
| `config_resolved.json` | Fully resolved config plus `_source` and `_hash` |
| `env.json` | Hostname, platform, Python, torch, torchvision, CUDA, GPU properties |
| `model.json` | Parameter report, BN report, weights provenance |
| `run_settings.json` | Smoke flags, limits, thermal threshold, resume flag |
| `train.log` | Append-only human-readable log |

Then during training:

| File | Content |
|---|---|
| `metrics.csv` | One row per epoch |
| `checkpoints/best.pt` + `.json` | Best validation-loss state |
| `checkpoints/last.pt` + `.json` | Most recent completed epoch |
| `summary.json` | Final summary |
| `thermal_stop.json` | Only if a thermal stop occurred |
| `resume_events.jsonl` | Only if the run was resumed |

## 6.4 Seeding

`seed_all(42)` seeds Python, NumPy, PyTorch and CUDA. It disables
`cudnn.benchmark` to match the benchmark environment and leaves
`cudnn.deterministic=False` for speed.

The DataLoader shuffle generator is seeded separately. With
`persistent_workers=True`, worker augmentation streams are not re-seeded per
epoch; this is documented as a reproducibility limitation.

## 6.5 The training loop

For each epoch:

1. Reset CUDA peak-memory statistics when CUDA is available.
2. Thermal check at epoch start.
3. `train_one_epoch`:
   - set model to train mode, then re-apply frozen-BN policy if pretrained;
   - for each batch: move to device with `non_blocking=True`, zero gradients,
     forward, cross-entropy, backward, optimizer step;
   - re-apply BN policy after every step for pretrained models;
   - accumulate loss weighted by batch size and Top-1 hits;
   - sample the thermal watchdog every `check_every=100` steps;
   - return loss, Top-1, sample count, seconds and images/s.
4. `evaluate` on validation:
   - `model.eval()`, `torch.no_grad()`;
   - accumulate loss, Top-1, Top-5;
   - optionally build the confusion matrix and macro-F1.
5. `scheduler.step(val_loss)`.
6. Compare validation loss with the best so far.
7. Build a metrics row and append it to `metrics.csv`.
8. Save `last.pt`; save `best.pt` if improved.
9. Stop if `epochs_without_improvement >= 8`.

At the end, restore `best.pt` into the model and write `summary.json`.

## 6.6 Metrics row

Every epoch writes:

| Column | Meaning |
|---|---|
| `epoch` | 1-based epoch number |
| `global_step` | Optimizer steps since run start; monotonic across resumes |
| `train_loss` | Mean training loss |
| `train_top1` | Training Top-1 |
| `train_secs` | Training pass seconds |
| `train_img_s` | Training images/s |
| `val_loss` | Validation loss |
| `val_top1` | Validation Top-1 |
| `val_top5` | Validation Top-5 |
| `val_macro_f1` | Validation macro-F1 |
| `val_secs` | Validation pass seconds |
| `epoch_secs` | Train + validation seconds |
| `lr_head` | Head learning rate after scheduler step |
| `lr_backbone` | Backbone learning rate, blank for single-group runs |
| `best_val_loss` | Best validation loss so far |
| `improved` | 1 if this epoch improved |
| `epochs_without_improvement` | Early-stopping counter |
| `peak_alloc_mib` | Peak allocated VRAM |
| `peak_reserved_mib` | Peak reserved VRAM |
| `gpu_max_temp_c` | Maximum GPU temperature seen by the watchdog |
| `gpu_check_samples` | Number of thermal samples |
| `ram_used_gib`, `ram_total_gib`, `disk_free_gib` | System resources (E2-E6; E1 partially) |

E1 started before the RAM/disk columns were added, so its `metrics.csv` header
has no `ram_used_gib`, `ram_total_gib` or `disk_free_gib` columns at all. The
scientific audit treats this as a cosmetic artefact difference, not a protocol
difference.

## 6.7 Checkpoints and resume

A checkpoint contains:

```python
{
    "model": state_dict,
    "optimizer": state_dict,
    "scheduler": state_dict,
    "epoch": int,
    "global_step": int,
    "best_val_loss": float,
    "rng": {python, numpy, torch, cuda},
    "train_loader_generator": ByteTensor,
}
```

A JSON sidecar contains epoch, global step, best loss, experiment, config hash and
history.

Resume rules:

- the checkpoint must live in `<run>/checkpoints/`;
- the sidecar must exist;
- the config hash must match the current config;
- `train.log` and `metrics.csv` are appended, not duplicated;
- `config_resolved.json` and `model.json` are not rewritten;
- a `resume_events.jsonl` entry is appended;
- epoch, global step, best loss, optimizer, scheduler and RNG are restored.

Known limitation: because persistent workers are not re-seeded, the augmentation
stream differs after a resume. The sample order is preserved, but the run is not
bit-identical to an uninterrupted run.

## 6.8 Thermal guard

The watchdog is `ThermalMonitor` in `src/food101/utils/thermal.py`:

- samples `nvidia-smi` for temperature, utilisation, memory, power and clock;
- checks at every epoch start and every 100 optimizer steps;
- threshold 94 degC;
- raises `ThermalStop` when reached.

`train.py` catches `ThermalStop`:

- writes `thermal_stop.json`;
- prints the exact resume command;
- exits with code 4.

Because only completed epochs are checkpointed, the in-flight epoch is discarded.
This is deliberate: it keeps resume semantics exact instead of inventing
partial-epoch state.

## 6.9 Exit codes

| Code | Meaning |
|---:|---|
| 0 | Success |
| 2 | Battery power and `--allow-battery` not passed |
| 3 | Checkpoint missing, sidecar missing, or config hash mismatch |
| 4 | Thermal stop |
| 5 | Non-official config without `--allow-nonofficial` |
| 130 | Keyboard interrupt |

## 6.10 Final summary

`summary.json` contains:

| Field | Meaning |
|---|---|
| `best_val_loss` | Minimum validation loss |
| `epochs_run` | Number of epochs completed |
| `global_step` | Total optimizer steps |
| `stopped_early` | Whether patience triggered |
| `history` | Full per-epoch rows |
| `thermal` | Threshold, max temperature, sample count, last sample |

---

# Chapter 7: Phase 0 benchmarking and hardware decisions

Phase 0 answered one question before any model was trained: *what can this
machine actually do?* Every later design choice depends on the answer.

## 7.1 Hardware

| Component | Measured value |
|---|---|
| Machine | ASUS ROG Strix G531GT |
| CPU | Intel Core i7-9750H, 6 cores / 12 threads, 2.60 GHz |
| RAM | 16.000 GiB installed, 15.854 GiB visible |
| GPU | NVIDIA GTX 1650 Mobile, 4,096 MiB, compute capability 7.5 |
| Tensor Cores | None (TU117) |
| Storage | 1 NVMe SSD, 476.9 GB |
| OS | Windows 11 Home 23H2, build 22631 |
| Driver | 512.78 (CUDA 11.6 ceiling) |

## 7.2 The CUDA recovery

The first environment installed `torch 2.12.1+cu126` and
`torchvision 0.27.1+cu126`. `torch.cuda.is_available()` returned `False` because
driver 512.78 supports CUDA 11.6 and the cu126 wheel requires a newer driver.

The fix was to install the CUDA 11.8 wheels into the project virtual environment:

```
torch 2.7.1+cu118
torchvision 0.22.1+cu118
cuDNN 90100
```

The driver was not changed. The full sequence is in `docs/CUDA_RECOVERY.md`.

## 7.3 Dataset ingestion findings

| Check | Result |
|---|---|
| Archive size | 4,996,278,331 bytes |
| Archive entries | 101,112 |
| Images | 101,000 |
| Corrupt files | 0 |
| Grayscale files | 3 |
| Classes | 101, exactly 1,000 images each |
| Official train/test overlap | 0 |
| Extraction time | 71.8 s |
| Extracted size | 4.769 GiB |
| Full decode time | 156.4 s at 646 images/s |

These numbers justified JPEG streaming rather than a full in-RAM cache.

## 7.4 GPU benchmark matrix B1-B8

The benchmark measured 27 synthetic cases plus real-data variants. Key results:

| Finding | Measurement |
|---|---|
| AMP vs FP32 speed | AMP was **slower** in every case: 0.41-0.73x (mean 0.64x) |
| AMP vs FP32 memory | 0.28-0.59x (mean 0.53x) |
| MobileNetV2 scratch 128 px | 454.6 img/s at batch 64 FP32 |
| EfficientNetB0 fine-tune 128 px | 330.2 img/s at batch 32; 344.3 at batch 64 |
| E1 128 px | 1,028.6 img/s at batch 64 |
| Frozen backbones | 1,346-1,712 img/s; never the bottleneck |
| Matrix OOM events | 0 of 27 |

### Why AMP was rejected

The GTX 1650 Mobile has no Tensor Cores. FP16 therefore does not accelerate
matrix multiplication; autocast only adds cast/scale/unscale overhead. Power draw
also fell (38-46 W vs 50-54 W), confirming less useful work per second.

### Practical memory ceiling

Across all cases, driver-reported memory minus PyTorch reserved memory was a
near-constant **1,194-1,259 MiB**. That is CUDA context, cuBLAS/cuDNN handles and
WDDM overhead. The usable tensor budget is therefore about **2.8 GiB**, not 4 GiB.

### Batch-size choice

Throughput saturated early:

| Model | Resolution | Saturation batch | Gain beyond |
|---|---:|---:|---|
| MobileNetV2 scratch | 128 | 64 | +1.2% at 96, 0% at 128 |
| EfficientNetB0 fine-tune | 128 | 48-64 | +5.6% from 48 to 64 |
| E1 | 128 | 64 | +5.2% at 256 |
| EfficientNetB0 frozen | 160 | 64 | +2.1% at 256 |

Batch 64 at 128 px was chosen: it is the throughput knee, fits comfortably in
FP32, and gives 1,066 optimizer updates per epoch.

### DataLoader choice

With a real GPU consumer, `pin_memory=True` gave +4.4% and adding
`non_blocking=True` gave +5.2% total. Four workers were the best throughput on
this 6C/12T CPU.

### Cache decision

A cache matters only when the GPU step is faster than JPEG decoding. At 128 px,
MobileNetV2 scratch lost 34% of its synthetic throughput with JPEG streaming,
while a memmap lost only 6.5%; at 160 px JPEG and memmap were indistinguishable
(94.2% vs 94.5%). Because the chosen configurations are at or below the point
where the pipeline is the bottleneck, the project streams JPEGs and avoids a
4.6-7.2 GiB cache.

## 7.5 Sustained-load test (Task 0.F)

Configuration: EfficientNetB0 full fine-tune, 160 px, batch 32, FP32, synthetic
tensors resident on the GPU, 1,089 s measured, 36 windows of 30 s.

| Metric | Result |
|---|---|
| Mean throughput, whole run | 207.52 img/s |
| Mean throughput, steady state | 205.84 img/s |
| Late/early throughput | 0.9672 (-3.28%) |
| Temperature | min 54 degC, mean 81.8 degC, max 87 degC |
| Samples at or above 94 degC | 0 of 1,079 |
| Power | mean 49.4 W, window means 47.7-49.8 W |
| Hardware throttle flags | None |
| Software thermal slowdown | Appeared only at 85-87 degC in the last 27% |
| OOM / errors | 0 |

Interpretation: the GPU is primarily **power-bound** at about 50 W, then settles
at its 87 degC design ceiling. The throughput cost is small (-3.3%) and
stabilises. The 94 degC stop threshold was never approached, which is why it is a
conservative safety limit rather than a normal operating point.

## 7.6 Decisions that followed

| Decision | Evidence |
|---|---|
| 128 px input | 224 px reached 98.4% of the card at batch 32; 128 px leaves headroom |
| Batch 64 | Throughput knee and memory fit |
| FP32 | AMP slower on this GPU |
| 4 DataLoader workers, persistent | Best throughput, avoids per-epoch spawn |
| JPEG streaming, no cache | Pipeline not the bottleneck at 128 px |
| 94 degC stop threshold | 0.F measured a stable 87 degC plateau; 94 degC is a conservative stop above it |
| Frozen BN for pretrained runs | Preserves ImageNet statistics on a small target dataset |
| One seed (42) | Time budget; no seed-variance study |

---

# Chapter 8: Execution commands

This is a summary. `docs/EXECUTION_GUIDE.md` contains the full verified command
reference, including argument tables and expected outputs.

## 8.1 Environment

```powershell
cd D:\projet_dl
.\.venv\Scripts\Activate.ps1
python --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Expected: Python 3.12.0, torch 2.7.1+cu118, `True`.

## 8.2 Configuration dry run

```powershell
python scripts/train.py --config configs/E1.yaml --dry-run
```

This loads the config, validates the guard rails, builds the datasets and model,
writes the run metadata, and exits without training. It is the safest first check.

## 8.3 Train an official experiment

```powershell
python scripts/train.py --config configs/E1.yaml
```

Only `E1`, `E2`, `E3`, `E4_L3`, `E5`, `E6_L3` are accepted without
`--allow-nonofficial`.

## 8.4 Resume an interrupted run

```powershell
python scripts/train.py --config configs/E1.yaml `
  --resume outputs\runs\<RUN>\checkpoints\last.pt
```

The checkpoint must be inside `<RUN>\checkpoints\`, and its config hash must match.

## 8.5 Smoke test

```powershell
python scripts/train.py --config configs/E1.yaml --smoke --epochs 1
```

Defaults: 2,000 training images, 500 validation images, 1 epoch. A smoke run is
labelled `[SMOKE RUN - not a result]` and must never be reported as a result.

## 8.6 Evaluate on validation

```powershell
python scripts/evaluate.py --config configs/E6_L3.yaml `
  --checkpoint outputs\runs\<RUN>\checkpoints\best.pt --split val
```

Writes `eval_val.json`, `eval_val.cm.npy` and `predictions_val.csv` next to the
checkpoint, or to `--output-dir`.

## 8.7 Evaluate on test (once)

```powershell
python scripts/evaluate.py --config configs/E6_L3.yaml `
  --checkpoint outputs\runs\<RUN>\checkpoints\best.pt `
  --split test --confirm-final-test
```

Without `--confirm-final-test`, the script refuses with exit code 2. The official
test split has already been consumed; do not re-run this for model selection.

## 8.8 Run the sequential queue

```powershell
python scripts\run_queue.py --start E2
```

The queue runs E2 -> E3 -> E4_L3 -> E5 -> E6_L3 with pre-flight checks, cooldown,
a 1 Hz monitor and a watcher. It stops on failure and never retries or resumes.

## 8.9 Standalone monitor

```powershell
python scripts\monitor_gpu.py --interval 2 --duration 3600 `
  --out outputs\monitors\manual.csv
```

Writes GPU temperature, utilisation, memory, power, clock, RAM and free disk.

## 8.10 Verification suite

```powershell
python scripts\verify_phase1.py
```

Runs sections S0-S19. `--sections S1,S6` runs a subset; `--skip-memory` skips the
direct GPU memory measurements; `--json-out PATH` writes a machine-readable
report.

## 8.11 Dashboard

```powershell
python -m streamlit run dashboard\app.py
```

Opens `http://localhost:8501`. The dashboard reads recorded artefacts only; it
does not import torch or run inference.

## 8.12 Tests

```powershell
python -m unittest discover -s dashboard\tests -v
```

Expected: 50 tests passing.

---

# Chapter 9: Testing and verification

## 9.1 Two test layers

| Layer | What it checks | Where |
|---|---|---|
| Pipeline verification | Data, transforms, models, optimizers, checkpoints, resume, thermal, metrics | `scripts/verify_phase1.py` |
| Dashboard tests | Loaders, metrics reconstruction, read-only guarantee, view rendering | `dashboard/tests/` |

## 9.2 Pipeline verification sections

`scripts/verify_phase1.py` defines 20 sections:

| Section | Check |
|---|---|
| S0 | Environment and device state |
| S1 | Split manifest hash and deterministic reproduction |
| S2 | Label mapping class name <-> integer |
| S3 | Transform shapes, dtypes, ranges, geometry, determinism |
| S4 | Dataset reader and grayscale handling |
| S5 | DataLoader batch integrity and reproducibility |
| S6 | All ten model configurations: parameters, heads, forward pass |
| S7 | Pretrained-weight selection is explicit and verifiable |
| S8 | Frozen vs trainable parameters per level |
| S9 | Pretrained BatchNorm running statistics stay frozen |
| S10 | Optimizer construction, parameter groups, learning rates |
| S11 | ReduceLROnPlateau configuration and behaviour |
| S12 | Direct GPU peak-memory measurement (FP32, 128 px) |
| S13 | Checkpoint save, load and exact resume equivalence |
| S14 | Configuration guard rails, positive and negative tests |
| S15 | Metric implementations against hand-computed values |
| S16 | Resume reuses the run directory and restores full state |
| S17 | Six official configurations; L3 is the full backbone |
| S18 | Thermal monitoring: 94 degC stop threshold and clean exit |
| S19 | Metrics, evaluation outputs and predictions for the dashboard |

The recorded report is `docs/phase1_verification.json`; the human summary is
`docs/PHASE1_IMPLEMENTATION_REPORT.md`.

## 9.3 Dashboard tests

The suite contains **50 tests**:

| File | Tests | Focus |
|---|---:|---|
| `test_loaders.py` | 18 | Artefact schemas, hashes, metric consistency |
| `test_metrics.py` | 10 | Confusion matrix -> metrics reconstruction |
| `test_readonly.py` | 6 | No torch import; protected tree unchanged |
| `test_views.py` | 16 | Native rendering of Models page and pages |

The read-only tests are important: they snapshot the protected trees
(`outputs/`, `docs/`, `configs/`, `data/`), render the dashboard, then compare the
snapshots. Any write would fail the test.

A Streamlit `AppTest` smoke run renders all seven pages with zero exceptions. Two
intentional warnings appear on the Performance & resources page when optional
monitor columns are absent; they are expected.

## 9.4 Scientific audit

`docs/SCIENTIFIC_AUDIT_REPORT.md` independently checked:

- all six run directories and artefact sets;
- config hashes against the approved values;
- checkpoint epochs and best validation losses;
- monotonic global-step counters;
- absence of NaN/Inf;
- absence of thermal stops and resumes;
- test-set non-access before the authorised pass.

It found no integrity failure. It flagged three operational issues: the E3 epoch
23 stall, the E4 orchestrator false-stop (fixed), and E6's early peak.

## 9.5 Final evaluation verification

`docs/FINAL_EVALUATION_REPORT.md` records:

- six exit codes 0;
- 25,250 images per model;
- no retry, no OOM, no thermal event;
- config and checkpoint hashes unchanged before/after;
- macro-F1 recomputed independently from `predictions_test.csv` and matching
  `eval_test.json` to within 1e-9.

---

# Chapter 10: Results

## 10.1 Test results (primary comparison)

Official test split, 25,250 images, one pass per model, deterministic eval
transform, FP32, batch 64, `shuffle=False`.

| Rank | Exp | Test loss | Test Top-1 | Test Top-5 | Test Macro-F1 |
|---:|---|---:|---:|---:|---:|
| 1 | **E6_L3** | **0.917208** | **0.751881** | **0.928752** | **0.751653** |
| 2 | E4_L3 | 1.087235 | 0.708594 | 0.912436 | 0.708212 |
| 3 | E2 | 1.145279 | 0.695485 | 0.905109 | 0.694086 |
| 4 | E1 | 1.151234 | 0.694416 | 0.900436 | 0.692479 |
| 5 | E5 | 1.379807 | 0.633941 | 0.867960 | 0.630789 |
| 6 | E3 | 1.586038 | 0.586178 | 0.834376 | 0.579422 |

The ranking is identical on all four metrics.

### Percentage view

| Exp | Top-1 | Top-5 | Macro-F1 |
|---|---:|---:|---:|
| E1 | 69.44% | 90.04% | 69.25% |
| E2 | 69.55% | 90.51% | 69.41% |
| E3 | 58.62% | 83.44% | 57.94% |
| E4_L3 | 70.86% | 91.24% | 70.82% |
| E5 | 63.39% | 86.80% | 63.08% |
| E6_L3 | **75.19%** | **92.88%** | **75.17%** |

## 10.2 What the numbers mean

- **E6_L3 leads E4_L3** by +4.33 pp Top-1, +1.63 pp Top-5, +4.34 pp macro-F1 and
  -0.170 loss.
- **E4_L3 leads E5** by +7.47 pp Top-1. Full fine-tuning of a smaller backbone
  beats a frozen larger backbone.
- **E1 and E2 are statistically indistinguishable.** The difference is 0.11 pp
  Top-1 and 0.16 pp macro-F1. The approximate 95% binomial confidence interval for
  Top-1 at n = 25,250 is about +/-0.55 pp, so a 0.11 pp gap is noise.
- **Macro-F1 tracks Top-1 closely** for every model (at most 0.68 pp below),
  indicating balanced per-class performance rather than a few dominant classes.
- **Frozen pretrained models are the weakest.** E3 (58.62%) and E5 (63.39%) show
  that generic ImageNet features do not transfer well to 101 fine-grained food
  classes without adaptation.

## 10.3 Validation results (reference only)

Validation was used for checkpoint selection and early stopping, so it is **not**
a held-out final estimate.

| Exp | Selected epoch | Val loss | Val Top-1 | Val Top-5 | Val Macro-F1 |
|---|---:|---:|---:|---:|---:|
| E1 | 46 | 1.447699 | 0.635380 | 0.856370 | 0.632674 |
| E2 | 37 | 1.444243 | 0.643564 | 0.867195 | 0.641165 |
| E3 | 27 | 1.869577 | 0.535710 | 0.786139 | 0.528089 |
| E4_L3 | 11 | 1.356433 | 0.656766 | 0.872871 | 0.656333 |
| E5 | 30 | 1.641992 | 0.588911 | 0.823366 | 0.584653 |
| E6_L3 | 4 | 1.181263 | 0.698086 | 0.896370 | 0.697771 |

## 10.4 Test vs validation shift

| Exp | Delta loss | Delta Top-1 (pp) | Delta Top-5 (pp) | Delta Macro-F1 (pp) |
|---|---:|---:|---:|---:|
| E1 | -0.2965 | +5.90 | +4.41 | +5.98 |
| E2 | -0.2990 | +5.19 | +3.79 | +5.29 |
| E3 | -0.2835 | +5.05 | +4.82 | +5.13 |
| E4_L3 | -0.2692 | +5.18 | +3.96 | +5.19 |
| E5 | -0.2622 | +4.50 | +4.46 | +4.61 |
| E6_L3 | -0.2641 | +5.38 | +3.24 | +5.39 |

Every model scores 4.5-6.0 pp higher on test than on validation, with lower test
loss. The shift is systematic, not model-specific.

**Verified split composition:** validation is a disjoint stratified holdout from
the official train pool; test is exactly the official test set; there is zero
identifier overlap.

**Hypothesis (not proven):** Food-101 training images contain more label noise
than test images. A validation set drawn from train would then be intrinsically
harder than the official test set, producing a uniform positive shift. The
project did not measure label noise, so this remains an explanation to test, not a
finding. It does not invalidate the comparison because all six models used the
same manifest, transform and selection rule, and the test pass happened once
after selection was frozen.

## 10.5 Training dynamics

| Exp | Budget | Epochs run | Best epoch | Early stop | Overfitting at final epoch (train - val Top-1) |
|---|---:|---:|---:|---|---:|
| E1 | 50 | 50 | 46 | No | 0.075 |
| E2 | 50 | 45 | 37 | Yes | 0.147 |
| E3 | 30 | 30 | 27 | No | -0.002 |
| E4_L3 | 30 | 19 | 11 | Yes | 0.203 |
| E5 | 30 | 30 | 30 | No | 0.044 |
| E6_L3 | 30 | 12 | 4 | Yes | 0.218 |

Observations:

- **E1, E2:** smooth improvement, then plateau and mild degradation.
- **E3, E5:** validation tracks training closely; no overfitting signature.
  E5 was still improving at epoch 30 (best = final epoch).
- **E4, E6:** training loss falls well below validation loss after the best
  epoch; clear overfitting. E6 peaks very early (epoch 4).

## 10.6 Learning-rate reductions

`ReduceLROnPlateau` fired at:

| Exp | Epochs |
|---|---|
| E1 | 25, 38, 50 |
| E2 | 36, 41, 45 |
| E3 | 8 |
| E4_L3 | 15, 19 |
| E5 | 11, 23 |
| E6_L3 | 8, 12 |

The pattern is consistent with the scheduler configuration and the validation
curves.

## 10.7 Resource use and duration

| Exp | Epochs run | Training seconds (sum `epoch_secs`) | Peak reserved VRAM | Peak GPU temp |
|---|---:|---:|---:|---:|
| E1 | 50 | 8,741.6 | 1,054 MiB | 88 degC |
| E2 | 45 | 7,897.7 | 1,812 MiB | 87 degC |
| E3 | 30 | 14,105.3 | 320 MiB | 82 degC |
| E4_L3 | 19 | 3,331.1 | 1,812 MiB | 87 degC |
| E5 | 30 | 4,321.1 | 424 MiB | 83 degC |
| E6_L3 | 12 | 2,624.1 | 2,042 MiB | 87 degC |
| **All six** | | **41,021.0 s (11 h 23 m 41 s)** | | |
| **E2-E6 queue** | | **32,279.4 s (8 h 58 m)** | | |

Queue wall clock for E2-E6: 9 h 0 m 22 s. E1 was trained separately before the
queue. Peak system RAM: 12.99 GiB (E3 monitor). Minimum free disk: 47.84 GiB
(E6).

E3's total includes the 10,044 s epoch 23 stall; without it, the training time
would be roughly 4,061 s. The project reports the measured total, not a corrected
one.

## 10.8 Final test evaluation cost

| Exp | Inference time | Throughput | Peak reserved |
|---|---:|---:|---:|
| E1 | 113.1 s | 223 img/s | 220 MiB |
| E2 | 62.9 s | 402 img/s | 354 MiB |
| E3 | 63.9 s | 395 img/s | 330 MiB |
| E4_L3 | 64.9 s | 389 img/s | 354 MiB |
| E5 | 65.0 s | 389 img/s | 446 MiB |
| E6_L3 | 64.0 s | 395 img/s | 420 MiB |

E1's longer first pass is GPU/loader warm-up on the first invocation, not a model
difference. Total test phase wall clock: 9 min 46 s.

## 10.9 E6 epoch 4 vs epoch 10

E6 is the only model where the highest-validation-Top-1 epoch differs materially
from the lowest-validation-loss epoch:

| Epoch | Val loss | Val Top-1 | Selected? |
|---:|---:|---:|---|
| 4 | 1.181263 | 0.698086 | Yes |
| 10 | 1.2927 | 0.7302 | No, diagnostic only |

The frozen rule is minimum validation loss. Epoch 10 was not selected and was not
evaluated on test. This is a deliberate scientific choice: changing the rule after
seeing the curve would invalidate the pre-registered protocol.

## 10.10 What cannot be concluded

- **No seed variance.** One seed per experiment. Small differences cannot be
  interpreted as meaningful from a single run; the 0.11 pp Top-1 gap between E1
  and E2 is inside the approximate binomial confidence interval, but a formal
  seed-variance study was not performed.
- **No multi-resolution comparison.** All results are at 128 px, so they are not
  directly comparable to 224 px Food-101 benchmarks.
- **No test-time augmentation, ensembles or multi-crop evaluation.**
- **No near-duplicate audit.** Identifier-level leakage is zero, but perceptual
  near-duplicates were not checked.
- **No causal explanation for the test/validation shift.** The label-noise
  hypothesis is plausible but unmeasured.

---

# Chapter 11: Reproducibility and troubleshooting

## 11.1 What is pinned

| Item | Value |
|---|---|
| Python | 3.12.0 |
| torch | 2.7.1+cu118 |
| torchvision | 0.22.1+cu118 |
| CUDA | 11.8 |
| cuDNN | 90100 |
| numpy | 2.5.4 |
| pandas | 3.0.3 |
| streamlit | 1.67.0 |
| Seed | 42 |
| Split manifest SHA-256 | `3897ff22...288fe2` |
| Config hashes | Six values in `dashboard/config.py` |
| Checkpoint hashes | Six pairs in `docs/FINAL_EVALUATION_REPORT.md` |

`requirements.txt` contains the full environment. For a different CUDA driver,
install matching PyTorch wheels first; the rest of the requirements are
driver-independent.

## 11.2 Reproducing the study from scratch

1. Clone the repository.
2. Create a Python 3.12 virtual environment.
3. Install `requirements.txt` with the cu118 index.
4. Download Food-101 and place images at `<root>/images/<class>/<id>.jpg`.
5. Point `data.root` in the config (or the `DEFAULTS` value) at that root.
6. Verify the manifest hash:
   ```powershell
   (Get-FileHash data\splits\splits.csv -Algorithm SHA256).Hash.ToLower()
   ```
   It must equal `3897ff22...288fe2`.
7. Run `python scripts/train.py --config configs/E1.yaml --dry-run`.
8. Train E1, then run `scripts/run_queue.py` for E2-E6.
9. Evaluate each `best.pt` on validation, then once on test with
   `--confirm-final-test`.
10. Launch the dashboard and compare with the recorded numbers.

Training all six runs took about 11.4 hours on the reference laptop: 2.4 h for E1
plus 9.0 h for the E2-E6 queue. A different GPU will change timings but not the
protocol.

## 11.3 Common problems

### `torch.cuda.is_available()` is False

Cause: PyTorch wheel built for a newer CUDA than the driver supports.

Check:

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda)"
nvidia-smi
```

Fix: install the cu118 wheels (or the wheel matching your driver). Do not change
the driver unless you intend to.

### `REFUSED: ... is not one of the six official experiments`

Cause: trying to train `E4_L1`, `E4_L2`, `E6_L1` or `E6_L2` without the override.

Fix: use an official config, or pass `--allow-nonofficial` for an ablation and
label the result as non-official.

### `REFUSED: the official test set may only be evaluated once`

Cause: `--split test` without `--confirm-final-test`.

Fix: evaluate validation first. Only pass the confirmation when the protocol is
frozen and you accept that the test set is consumed.

### `REFUSED: the checkpoint was produced by a different config`

Cause: resuming with a config whose hash differs from the checkpoint's.

Fix: use the original config file. Do not edit the YAML to "make it match".

### Thermal stop (exit code 4)

Cause: GPU reached 94 degC.

Fix: let the machine cool, then resume from `checkpoints/last.pt`. The in-flight
epoch was discarded by design. Check `thermal_stop.json` for the temperature and
location.

### `CUDA out of memory`

Cause: batch or resolution too large, or another process using the GPU.

Fix: close other GPU applications; use the approved batch 64 at 128 px; do not
raise the batch without re-running the Phase 0 probes.

### Dashboard says an artefact is missing

Cause: `outputs/` is not committed. A fresh clone has no runs or evaluation
files.

Fix: copy the recorded `outputs/` tree into the project, or use the architecture
tabs, which read committed JSON and work without `outputs/`.

### Dashboard integrity error

Cause: a config hash, checkpoint hash or metric does not match the recorded value.

Fix: do not edit artefacts. Restore the original file from a backup. The
dashboard deliberately refuses to guess or repair.

### E3-style epoch stall

Symptom: one epoch takes hours, GPU temperature normal, no error.

What happened: a transient data-loader or driver stall. Training recovered on the
next epoch. The project did not identify the root cause. If it recurs, check disk
health, Windows event logs and DataLoader worker state; do not kill the run
immediately if the GPU is healthy and the checkpoint from the previous epoch
exists.

## 11.4 Known limitations

| Limitation | Consequence |
|---|---|
| One seed (42) | No seed-variance estimate; small differences are not significant |
| One hardware setup | Timings are not portable |
| 128 px | Not comparable to 224 px benchmarks |
| Frozen BN for pretrained runs | Conservative; may slightly reduce fine-tuning accuracy |
| Single test pass | Cannot re-evaluate without invalidating the protocol |
| No near-duplicate audit | Possible small inflation from perceptual duplicates |
| No AMP | Slower than necessary on GPUs with Tensor Cores, but correct for this GPU |
| Persistent-worker resume | Augmentation stream differs after a resume |
| E1 artefact columns | E1 `metrics.csv` lacks RAM/disk columns entirely |
| E3 stall | Inflates E3 duration by 10,044 s; cause unknown |
| E5 no plateau | 30-epoch budget may have limited frozen EfficientNetB0 |

## 11.5 What to do before extending the study

1. Decide whether to run multiple seeds (the single biggest scientific gap).
2. Decide whether to test 160 px or 224 px, and re-run the memory probes first.
3. Decide whether to update BatchNorm statistics during fine-tuning (an ablation).
4. Decide whether to audit near-duplicates with perceptual hashing.
5. Do not touch the consumed test split for model selection.

---

# Chapter 12: File inventory

This is a summary. `docs/PROJECT_DIRECTORY_MAP.md` lists every file.

## 12.1 Top-level layout

```text
D:\projet_dl\
├── configs\                 10 YAML experiment definitions
├── src\food101\             Library: config, data, models, training, utils
├── scripts\                 train, evaluate, queue, monitor, verification
├── dashboard\               Read-only Streamlit app, tests, static JSON
├── data\splits\             Canonical split manifest (committed)
├── docs\                    Reports, evidence CSVs, figures, this document
├── outputs\                 Local-only runs, evaluation, monitors, queue logs
├── reports\                 Standalone HTML audit report
├── food101_claude_code_handoff\  Design notes and decision register
├── .venv\                   Local Python environment (not committed)
├── requirements.txt
└── README.md
```

## 12.2 Source modules

| File | Responsibility |
|---|---|
| `src/food101/config.py` | YAML loading, defaults, validation, guard rails, hashing |
| `src/food101/data/dataset.py` | `Food101Dataset`, lazy JPEG, RGB conversion |
| `src/food101/data/splits.py` | Manifest construction, reproduction, loading, hashing |
| `src/food101/data/transforms.py` | Train and evaluation transforms |
| `src/food101/data/loaders.py` | DataLoader policy and worker seeding |
| `src/food101/models/e1.py` | `CustomCNN` |
| `src/food101/models/factories.py` | Model factories, freezing, BN policy, optimizer, scheduler, provenance |
| `src/food101/training/engine.py` | Train/validation loops, fit, metrics row, thermal integration |
| `src/food101/training/checkpoint.py` | Save, load, restore, RNG state |
| `src/food101/evaluation/metrics.py` | Confusion matrix, macro metrics, Top-k |
| `src/food101/utils/runctx.py` | Seeding, run directories, env metadata, CSV/log |
| `src/food101/utils/thermal.py` | GPU/RAM/disk sampling and thermal guard |

## 12.3 Scripts

| File | Responsibility |
|---|---|
| `scripts/train.py` | Train one config, guards, resume, thermal, summary |
| `scripts/evaluate.py` | Validation/test evaluation and prediction CSV |
| `scripts/run_queue.py` | Sequential six-run queue with safety checks |
| `scripts/monitor_gpu.py` | Standalone 1 Hz GPU/RAM/disk CSV logger |
| `scripts/verify_phase1.py` | S0-S19 verification suite |
| `scripts/post_e1_checks.py` | Post-E1 integrity checks |
| `scripts/_audit_collect.py` | Audit data collection helper |
| `scripts/_postrestart_check.py` | Post-restart environment check |

## 12.4 Configs

| File | Official | Purpose |
|---|---|---|
| `E1.yaml` | Yes | Custom CNN, scratch |
| `E2.yaml` | Yes | MobileNetV2, scratch |
| `E3.yaml` | Yes | MobileNetV2, frozen |
| `E4_L3.yaml` | Yes | MobileNetV2, full fine-tune |
| `E5.yaml` | Yes | EfficientNetB0, frozen |
| `E6_L3.yaml` | Yes | EfficientNetB0, full fine-tune |
| `E4_L1.yaml` | No | MobileNetV2, partial fine-tune L1 |
| `E4_L2.yaml` | No | MobileNetV2, partial fine-tune L2 |
| `E6_L1.yaml` | No | EfficientNetB0, partial fine-tune L1 |
| `E6_L2.yaml` | No | EfficientNetB0, partial fine-tune L2 |

## 12.5 Dashboard

| Path | Responsibility |
|---|---|
| `dashboard/app.py` | Entry point, page navigation, data-integrity gate |
| `dashboard/config.py` | Paths, experiment registry, hashes, constants |
| `dashboard/data/loader.py` | Read-only loaders with schema/invariant validation |
| `dashboard/data/cache.py` | In-memory cache keyed by artefact mtime/size |
| `dashboard/data/integrity.py` | SHA-256 snapshots and checkpoint verification |
| `dashboard/data/metrics_ref.py` | Independent metric reconstruction |
| `dashboard/data/models.py` | Immutable data containers |
| `dashboard/views/*.py` | Seven pages |
| `dashboard/components/*.py` | Layout, charts, tables |
| `dashboard/assets/figures/*.json` | Static architecture data |
| `dashboard/tools/make_figures.py` | Extracts architecture JSON from real constructors |
| `dashboard/tools/snapshot.py` | Renders page snapshots for review |
| `dashboard/tests/*.py` | 50 tests |
| `dashboard/README.md`, `dashboard/requirements.txt` | Dashboard-specific notes and dependencies |

## 12.6 Docs and evidence

| File | Content |
|---|---|
| `docs/DATASET_INSPECTION.md` | Full dataset audit |
| `docs/DATA_INGESTION.md` | Loader/caching benchmark |
| `docs/HARDWARE_INSPECTION.md` | Machine audit |
| `docs/CUDA_RECOVERY.md` | Driver/wheel recovery |
| `docs/GPU_PERFORMANCE_REPORT.md` | B1-B8 benchmarks |
| `docs/GPU_STABILITY_REPORT.md` | Sustained-load test |
| `docs/PHASE0_REVIEW.md` | Phase 0 decision review |
| `docs/PHASE1_IMPLEMENTATION_REPORT.md` | Pipeline verification summary |
| `docs/FINAL_EVALUATION_REPORT.md` | Final test results |
| `docs/SCIENTIFIC_AUDIT_REPORT.md` | Independent audit |
| `docs/E6_SCIENTIFIC_REVIEW.md` | Focused E6 review |
| `docs/PRE_EVALUATION_REPORT.md` | Pre-test protocol checks |
| `docs/ERRATA.md` | Corrections to earlier reports |
| `docs/CHANGE_LOG.md` | Chronological project log |
| `docs/phase1_verification.json` | Machine-readable verification report |
| `docs/QUEUE_FINAL_REPORT.json` | Queue results and hashes |
| `docs/splits.csv` | Phase 0 canonical manifest |
| `docs/dataset_dimensions.csv` | 101,000-row image metadata |
| `docs/*.csv` | Benchmark and monitor evidence |

## 12.7 Local-only outputs

`outputs/` is not committed because it is large and contains absolute paths.

| Path | Content |
|---|---|
| `outputs/runs/<RUN>/` | Six official runs plus exploratory/smoke runs |
| `outputs/eval/test/<EXP>/` | Test metrics, confusion matrix, predictions, integrity |
| `outputs/monitors/` | 1 Hz monitor CSVs |
| `outputs/queue/` | Queue log and status |
| `outputs/checks/` | Verification artefacts |

## 12.8 Committed vs local-only

| Committed | Local-only |
|---|---|
| Source, configs, scripts, dashboard, tests | `.venv/` |
| Split manifest, docs, static JSON | Food-101 images |
| README, requirements | `outputs/` runs and evaluations |
| Handoff documents | PDFs embedding local paths |
| | Monitor CSVs in `outputs/` |

The public repository snapshot has **146 tracked files**: 58 docs, 35 dashboard,
18 src, 11 handoff, 10 configs, 8 scripts, 1 each for requirements, `.gitignore`,
reports, `.streamlit`, README and data manifest.

---

# Chapter 13: Glossary and learning guide

The full glossary is in `docs/DEEP_LEARNING_GLOSSARY.md`. This chapter is the
short version and a suggested learning path.

## 13.1 Ten terms to know first

| Term | One-sentence definition | Project example |
|---|---|---|
| Epoch | One full pass over the training set | E1 ran 50 epochs |
| Batch | A group of samples processed together | 64 images at 128 x 128 |
| Logit | Raw model score before softmax | Shape `(64, 101)` |
| Loss | A number the optimizer minimises | Cross-entropy 0.9172 for E6 test |
| Gradient | Direction and size of loss change per parameter | Computed by backpropagation |
| Learning rate | Step size for parameter updates | 1e-3 head, 1e-4 backbone |
| Overfitting | Learning training data but not generalising | E6 train Top-1 0.94 vs val 0.70 |
| Fine-tuning | Continuing training of pretrained weights | E4_L3, E6_L3 |
| Frozen backbone | Keeping pretrained features fixed | E3, E5 |
| Checkpoint | Saved model and optimizer state | `best.pt`, `last.pt` |

## 13.2 Reading path for a Data Engineering student

**Week 1 - data and evaluation**

1. Read Chapter 2 and `docs/DATASET_INSPECTION.md`.
2. Open `data/splits/splits.csv` and count rows per split.
3. Read `src/food101/data/dataset.py` and `transforms.py`.
4. Explain why the three grayscale images would crash a naive pipeline.

**Week 2 - model basics**

1. Read Chapter 3 and Chapter 4.
2. Draw the E1 tensor shapes from 128 x 128 x 3 to 101 logits.
3. Compute the E1 parameter count by hand and compare with 1,199,173.
4. Explain the difference between a normal residual block and an inverted
   residual block.

**Week 3 - training**

1. Read Chapter 6 and `src/food101/training/engine.py`.
2. Trace one epoch: forward, loss, backward, step, validation, scheduler,
   checkpoint.
3. Explain why the best checkpoint is chosen by validation loss, not final epoch.
4. Explain why BatchNorm is frozen for pretrained runs.

**Week 4 - experiments and evidence**

1. Read Chapter 5 and Chapter 10.
2. Reproduce the ranking table from `eval_test.json` files.
3. Compute the E4 vs E3 and E6 vs E5 differences.
4. Explain why E1 and E2 are statistically indistinguishable.

**Week 5 - engineering**

1. Read Chapter 7 and Chapter 11.
2. Run the dry-run command and inspect the generated run directory.
3. Run the dashboard tests.
4. Explain the guard rails and the test-set protection.

## 13.3 Exercises with expected answers

1. **Why 147 and not 128 for evaluation resize?**
   Because centre-cropping 128 from a 147 short side preserves the 0.875 crop
   ratio and avoids aspect-ratio distortion.

2. **Why does E1 have no `features` attribute?**
   `CustomCNN` is a custom module with `stem`, `stage1`-`stage4`, `gap`,
   `dropout`, `fc`. It is not a torchvision backbone, so the fine-tuning slice
   logic does not apply; E1 is always scratch/L0.

3. **Why does E6 use two optimizer groups?**
   Full fine-tuning needs a smaller learning rate for pretrained backbone
   parameters (1e-4) and a larger one for the new head (1e-3).

4. **Why is E3 weaker than E2?**
   E3's backbone is frozen ImageNet features; E2's backbone is trained on Food-101.
   Generic features transfer poorly to fine-grained food classes, so a frozen
   backbone underfits.

5. **Why does test accuracy exceed validation accuracy for every model?**
   The validation set is drawn from the official train pool, which is hypothesised
   to contain more label noise than the official test set. The project did not
   prove this; it is a documented hypothesis.

6. **Why can the dashboard not be used to re-run a model?**
   It never imports torch, never instantiates a model and never reads test images.
   It only displays recorded artefacts, which keeps the test protocol intact.

## 13.4 Where to look when something is unclear

| Question | File |
|---|---|
| What value is approved? | `src/food101/config.py` |
| How is a model built? | `src/food101/models/factories.py` |
| How is E1 defined? | `src/food101/models/e1.py` |
| How does training work? | `src/food101/training/engine.py` |
| How is a run resumed? | `scripts/train.py`, `training/checkpoint.py` |
| How is test protected? | `scripts/evaluate.py` |
| What was measured? | `docs/*_REPORT.md`, `docs/*.csv` |
| What is the final result? | `docs/FINAL_EVALUATION_REPORT.md` |
| How does the dashboard read data? | `dashboard/data/loader.py` |
| What changed over time? | `docs/CHANGE_LOG.md` |

---

## Document status

This document describes the project as of commit `62728c1` plus the local
artefacts present on 2026-11-30. It does not modify code, configs, checkpoints,
datasets or results. All metric values are copied from recorded artefacts. All
limitations are stated explicitly. Where the project made a design choice that
could be improved, the choice is described as a trade-off, not as a defect.

For commands, see `docs/EXECUTION_GUIDE.md`.
For the file tree, see `docs/PROJECT_DIRECTORY_MAP.md`.
For diagrams, see `docs/PROJECT_ARCHITECTURE.md`.
For definitions, see `docs/DEEP_LEARNING_GLOSSARY.md`.
