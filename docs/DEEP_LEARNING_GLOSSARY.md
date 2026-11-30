# Deep-Learning Glossary and Learning Guide

**Project:** Food-101 CNN comparison (E1-E6)
**Audience:** Data Engineering student with basic deep-learning knowledge
**Documented snapshot:** `main`, commit `62728c1`
**Guide date:** 2026-11-30

Every definition below is tied to a concrete place in this project. The goal is
not to replace a textbook; it is to let you read the code, the reports and the
dashboard without guessing what a term means here.

---

## 1. How to use this glossary

- Read Section 2 first if you are new to computer vision.
- Use Sections 3-8 as a reference while reading the code.
- Use Section 9 as a five-week study plan.
- Use Section 10 to test yourself.

Terms are grouped by topic, not alphabetically. A short index is at the end.

---

## 2. Data terms

### Dataset

A collection of examples used to train and evaluate a model. Here the dataset is
**Food-101**: 101 food classes, 1,000 images per class, 101,000 images total.

### Class

One of the 101 categories, such as `pizza`, `sushi` or `steak`. The class list
comes from `meta/classes.txt`; its line order defines the integer label.

### Label

The integer that identifies the correct class for an image. In this project
labels are `0`-`100`, assigned by the order of `meta/classes.txt`. The manifest
stores both the class name and the integer.

### Split

A partition of the data used for a specific purpose:

| Split | Images | Purpose in this project |
|---|---:|---|
| Train | 68,175 | parameter updates |
| Validation | 7,575 | checkpoint selection and early stopping |
| Test | 25,250 | one final held-out estimate |

The official Food-101 test set is preserved untouched. The official training
pool is divided 90/10 into train and validation, stratified per class.

### Stratified split

A split that keeps the class proportions the same in every part. Here each class
contributes 675 training images, 75 validation images and 250 test images. This
prevents a class from being absent or over-represented in validation.

### Manifest

A file that lists every image and its split. Here it is
`data/splits/splits.csv` with columns:

```text
relpath, class, label, split
```

The manifest is the single source of truth. The dataset class never scans folders
to decide membership, so the split cannot drift between runs.

### Data leakage

Any situation where information from validation or test influences training.
Identifier-level leakage is zero here: no `relpath` appears in two splits and all
101,000 files are covered once. Perceptual near-duplicates across the official
train/test boundary were **not** audited; that remains a documented limitation.

### Augmentation

Synthetic variation applied to training images so the model generalises better.
This project uses:

- `RandomResizedCrop(128, scale=(0.6, 1.0))`;
- horizontal flip with probability 0.5;
- mild colour jitter;
- ImageNet normalisation.

Validation and test use a deterministic resize/centre-crop instead.

### Normalisation

Rescaling pixel values to a standard range. The project uses the ImageNet mean
and standard deviation:

```text
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

This matters because pretrained weights expect inputs in that distribution.

### RGB conversion

Every image is converted to three-channel RGB before the transform. This is
mandatory because three Food-101 files are single-channel (`mode 'L'`):
`bread_pudding/1375816.jpg`, `lasagna/3787908.jpg`, `steak/1340977.jpg`.

---

## 3. Tensors and basic building blocks

### Tensor

A multi-dimensional array. A batch of images here has shape `(64, 3, 128, 128)`:
64 images, 3 colour channels, 128 pixels high, 128 wide.

### Parameter

A value the model learns. Convolution kernels, BatchNorm scales, and linear
weights are parameters. E1 has 1,199,173; MobileNetV2 has 2,353,253;
EfficientNetB0 has 4,136,929.

### Layer

A differentiable operation that maps one tensor to another. Examples:
convolution, BatchNorm, ReLU, pooling, dropout, linear.

### Convolution

A small filter slides over the image and computes a dot product at every
position. A 3x3 convolution has 9 weights per input-output channel pair. Early
layers detect edges and colours; deeper layers detect textures and object parts.

### Kernel, stride, padding

- **Kernel**: the filter size, for example 3x3.
- **Stride**: how far the filter moves each step. Stride 2 halves the spatial
  size.
- **Padding**: pixels added around the border to control output size.

E1's stem is a 3x3 convolution with stride 2, which turns 128x128 into 64x64.

### Channel and feature map

A channel is one slice of a tensor. A convolution produces one feature map per
output channel. E1's stem maps 3 input channels to 32 output channels.

### Receptive field

The region of the input that can influence one output value. Stacking
convolutions and pooling grows the receptive field, so deep features can depend
on large parts of the image.

### BatchNorm

Normalises each channel across the batch:

```text
y = gamma * (x - mean_batch) / sqrt(var_batch + eps) + beta
```

It stabilises training and allows higher learning rates. At inference it uses
running statistics instead of batch statistics.

**Project-specific:** for every pretrained run, BatchNorm modules are forced to
`eval()` so their running mean/variance stay frozen. The affine parameters
(`gamma`, `beta`) still train during fine-tuning. This is implemented in
`apply_bn_policy` in `src/food101/models/factories.py`.

### ReLU

`ReLU(x) = max(0, x)`. It adds non-linearity. Without it, stacked convolutions
would collapse into one linear operation.

### Pooling

A downsampling operation. Max pooling takes the maximum in each window. Global
average pooling (GAP) averages each channel over the whole spatial extent.

E1 uses max pooling after stages 1-3 and GAP before the classifier. GAP turns a
`256 x 8 x 8` tensor into `256 x 1 x 1`, then a flatten to 256 values.

### Dropout

During training, randomly sets a fraction of activations to zero. This prevents
the model from relying on one feature and acts like an ensemble of subnetworks.
At evaluation it is disabled.

This project uses `Dropout(p=0.2)` before the final linear layer in all three
architectures.

### Logits

Raw, unnormalised model scores. The model returns logits of shape `(N, 101)`,
not probabilities.

### Softmax

Converts logits to probabilities:

```text
p_i = exp(z_i) / sum_j exp(z_j)
```

`nn.CrossEntropyLoss` applies softmax internally, so the training code passes
logits directly.

### Cross-entropy loss

```text
L = -log(p_correct)
```

It penalises confident wrong predictions heavily. The project uses
`label_smoothing=0.0`.

---

## 4. Training terms

### Epoch

One full pass over the training set. E1 ran 50 epochs; E6_L3 stopped after 12.

### Batch

A group of samples processed together. Here the batch size is 64. One training
epoch therefore has `ceil(68,175 / 64) = 1,066` optimizer steps.

### Step / iteration

One optimizer update. `global_step` in `metrics.csv` counts these across the
whole run and is monotonic across resumes.

### Gradient

The derivative of the loss with respect to a parameter. Backpropagation computes
it; the optimizer uses it to update the parameter.

### Backpropagation

The chain rule applied backwards through the network. It produces gradients for
every parameter.

### Optimizer

The algorithm that turns gradients into parameter updates.

### Adam

An optimizer that keeps a moving average of gradients (first moment) and squared
gradients (second moment), giving each parameter an adaptive step size.

### AdamW

Adam with **decoupled** weight decay. Weight decay is applied directly to the
parameters instead of being folded into the gradient. This is the correct
formulation for regularisation.

This project uses AdamW with weight decay `1e-4`.

### Learning rate

The step size for parameter updates. The project uses:

| Run type | Head LR | Backbone LR |
|---|---:|---:|
| Scratch / frozen | `1e-3` | - |
| Full fine-tune (L3) | `1e-3` | `1e-4` |

### Learning-rate scheduler

A rule that changes the learning rate during training. This project uses
`ReduceLROnPlateau`:

| Setting | Value |
|---|---:|
| factor | 0.1 |
| patience | 3 epochs |
| min_lr | `1e-6` |
| mode | `min` (lower validation loss is better) |

Example from E1: the logged learning rate was `1e-3` for epochs 1-25, `1e-4` for
epochs 26-38 and `1e-5` for epochs 39-50; the run ended before reaching
`min_lr=1e-6`.

### Overfitting

Learning the training data too well, including its noise, so validation
performance stops improving or degrades. E6 is the clearest case: training Top-1
reached 0.9429 while validation Top-1 was 0.7253 at the final epoch.

### Underfitting

The model is too weak or too constrained to learn the training data. A frozen
backbone can underfit a new domain because its features cannot adapt.

### Regularisation

Any technique that limits overfitting: weight decay, dropout, augmentation,
early stopping. This project uses all four.

### Early stopping

Stop training when a monitored metric stops improving. This project monitors
**validation loss** with patience 8 and restores the best checkpoint.

### Checkpoint

A saved snapshot of model and training state. `best.pt` is the lowest-validation-
loss epoch; `last.pt` is the most recent completed epoch. Each has a JSON
sidecar with epoch, global step, best loss, config hash and history.

### Resume

Continue training from a checkpoint. The project restores model, optimizer,
scheduler, epoch, global step, best loss, RNG state and train-loader generator
state. Because persistent workers are not re-seeded, the augmentation stream is
not bit-identical to an uninterrupted run.

### Seed

A number that initialises random generators. This project uses seed 42 for
Python, NumPy, PyTorch, CUDA and the DataLoader shuffle generator.

### Determinism

Whether repeated runs produce identical results. This project sets
`cudnn.benchmark = False` and `cudnn.deterministic = False`. It promises a fixed
protocol, not bit-exact repeatability.

---

## 5. Architecture terms

### CNN

Convolutional neural network. A stack of convolutions, non-linearities, pooling
and a classifier. E1 is a hand-written CNN with eight convolutions.

### Residual connection

A shortcut that adds the block input to its output:

```text
y = F(x) + x
```

It makes deep networks easier to optimise because gradients can flow through the
shortcut.

### Inverted residual block

MobileNetV2's block. A normal residual block compresses, convolves, then expands.
The inverted block expands first, applies a cheap depthwise convolution, then
projects back. A residual connection is added when the shape is unchanged.

### Depthwise separable convolution

A depthwise convolution (one filter per input channel) followed by a 1x1 pointwise
convolution. It is much cheaper than a full convolution and is the core of
MobileNetV2.

### MBConv

EfficientNet's mobile inverted bottleneck block. It expands channels with a 1x1
convolution, applies a depthwise convolution, applies squeeze-and-excitation,
then projects back with a 1x1 convolution.

### Squeeze-and-excitation (SE)

A small attention mechanism. It pools each channel, learns a per-channel weight,
and rescales the channels. EfficientNetB0 uses SE; MobileNetV2 does not.

### Compound scaling

EfficientNet scales depth, width and input resolution together with a fixed
ratio instead of scaling only one dimension. EfficientNetB0 is the base variant.

### Stochastic depth

Randomly drops entire residual branches during training. It is a strong
regulariser for very large datasets. This project sets it to `0.0` because the
dataset and resolution are small; the guard rail rejects other values.

### Transfer learning

Starting from weights trained on another dataset (ImageNet-1k). The pretrained
features already detect edges, textures and object parts, so less data and time
are needed.

### Frozen backbone

Keep the pretrained feature extractor fixed and train only the classifier head.
E3 and E5 use this strategy. It is cheap but can underfit a new domain.

### Fine-tuning

Continue training some or all pretrained weights on the new dataset. This project
defines exact torchvision slices:

| Level | MobileNetV2 | EfficientNetB0 | Meaning |
|---|---|---|---|
| L0 | none | none | head only, backbone frozen |
| L1 | `features[17:19]` | `features[7:9]` | last block(s) + final 1x1 |
| L2 | `features[14:19]` | `features[6:9]` | last two stage groups + final 1x1 |
| L3 | `features[0:19]` | `features[0:9]` | whole backbone |

Only L3 is used by the official experiments E4_L3 and E6_L3.

### Classifier head

The final layers that map features to class scores. MobileNetV2 and
EfficientNetB0 share:

```python
nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(1280, 101),
)
```

This head has `1280 * 101 + 101 = 129,381` parameters.

### Parameter count

The number of learnable scalars. It is not the same as memory or compute, but it
is a useful size indicator:

| Model | Backbone | Head | Total |
|---|---:|---:|---:|
| E1 Custom CNN | 1,173,216 (convolutional trunk) | 25,957 | 1,199,173 |
| MobileNetV2 | 2,223,872 | 129,381 | 2,353,253 |
| EfficientNetB0 | 4,007,548 | 129,381 | 4,136,929 |

---

## 6. Evaluation terms

### Accuracy

The fraction of predictions that are correct. For balanced Food-101, accuracy is
a reasonable headline metric.

### Top-1 accuracy

The correct class is the highest-probability prediction.

### Top-5 accuracy

The correct class is among the five highest-probability predictions. It is useful
when classes are visually similar, because a model can be "almost right".

### Precision

```text
precision = TP / (TP + FP)
```

Of the images predicted as class `c`, how many truly are class `c`.

### Recall

```text
recall = TP / (TP + FN)
```

Of the images that truly are class `c`, how many were found.

### F1 score

```text
F1 = 2 * precision * recall / (precision + recall)
```

The harmonic mean of precision and recall. It is low if either one is low.

### Macro-F1

Compute F1 for each of the 101 classes, then average with equal weight. Unlike
plain accuracy, a few large classes cannot dominate. Food-101 is balanced, so
macro-F1 and accuracy are close; the small gap is still informative.

### Confusion matrix

A 101x101 table where entry `(i, j)` counts images whose true class is `i` and
predicted class is `j`. The diagonal is correct predictions. The project stores
it as JSON and as `.npy`.

### Loss versus metric

Loss is what the optimizer minimises. A metric is what humans interpret. They can
move in different directions: E6's validation Top-1 peaked at epoch 10
(0.7302) but validation loss was better at epoch 4 (1.1813 vs 1.2927). The
pre-registered rule selects the lowest validation loss, so epoch 4 was used.

### Calibration

How well predicted probabilities match observed frequencies. A model can become
more accurate but more over-confident, which raises loss while Top-1 improves.
This is one reason the project selects checkpoints by loss, not accuracy.

### Held-out test set

Data never used for training or model selection. Here it is the official 25,250-
image Food-101 test split, evaluated once per model after the protocol was frozen.

---

## 7. Hardware and performance terms

### GPU

Graphics processing unit. This project uses an NVIDIA GTX 1650 Mobile with
4,096 MiB of VRAM and compute capability 7.5.

### VRAM

GPU memory. Two numbers matter:

- **allocated**: memory used by tensors;
- **reserved**: memory held by PyTorch's caching allocator.

Peak reserved is the safer planning number. E6 peaked at 2,042 MiB during
training.

### CUDA

NVIDIA's GPU compute platform. The project uses CUDA 11.8 wheels
(`torch 2.7.1+cu118`).

### cuDNN

NVIDIA's deep-learning library for convolutions and related operations. The
project reports cuDNN 90100.

### Driver

The system software that exposes the GPU. The reference machine has driver
512.78, which supports CUDA 11.6. The cu118 wheels work because CUDA 11.x
binaries are compatible with an 11.6 driver.

### Compute capability

The GPU architecture version. GTX 1650 Mobile is 7.5 (Turing, TU117).

### Tensor Cores

Specialised matrix-multiply units for FP16/BF16. The GTX 1650 Mobile does **not**
have them, which is why automatic mixed precision (AMP) is slower here.

### FP32 and FP16

- **FP32**: 32-bit floating point, the project default.
- **FP16**: 16-bit floating point, used by AMP.

AMP was measured at 0.41-0.73x the FP32 speed on this GPU, so the project keeps
FP32 everywhere.

### Throughput

Images processed per second. Examples from the Phase 0 benchmarks:

| Case | Throughput |
|---|---:|
| MobileNetV2 scratch, 128 px, batch 64 | 454.6 img/s |
| EfficientNetB0 fine-tune, 128 px, batch 64 | 344.3 img/s |
| E1, 128 px, batch 64 | 1,028.6 img/s |
| Frozen backbones | 1,346-1,712 img/s |

### OOM

Out of memory. It happens when a batch or model does not fit in VRAM. The project
chose batch 64 at 128 px after measuring the OOM boundary. The benchmark matrix
had zero OOM events; the batch probes had three, all caught cleanly.

### Thermal throttling

The GPU reduces clocks when it gets hot. The sustained test measured a stable
86-87 degC plateau, a 3.28% throughput decline, and no hardware throttle flags.
The project uses a conservative 94 degC stop threshold.

### Power limit

The maximum board power. The GTX 1650 Mobile settles near 50 W. The sustained
test found the GPU is primarily power-bound, then thermally limited at its
design ceiling.

### WDDM

The Windows display driver model. It adds memory overhead and can spill VRAM to
shared system RAM. The project budgets about 2.8 GiB of usable tensor memory,
not the full 4 GiB.

---

## 8. Project-specific terms

### E1-E6

The six official experiments:

| ID | Architecture | Strategy |
|---|---|---|
| E1 | Custom CNN | scratch |
| E2 | MobileNetV2 | scratch |
| E3 | MobileNetV2 | frozen backbone |
| E4_L3 | MobileNetV2 | full fine-tune |
| E5 | EfficientNetB0 | frozen backbone |
| E6_L3 | EfficientNetB0 | full fine-tune |

### L0-L3

Fine-tuning levels. L0 is head-only; L3 is the whole backbone. Only L3 is
official for E4 and E6. L1/L2 configs exist but require `--allow-nonofficial`.

### Config hash

A SHA-256 of the resolved configuration. It identifies the experiment definition
and is checked on resume. The six official hashes are pinned in
`dashboard/config.py`.

### Run directory

`outputs/runs/<ID>_<mode>_<level>_<timestamp>_<hash8>/`. It contains the resolved
config, environment, model report, metrics, checkpoints and summary.

### `summary.json`

The final training summary: best validation loss, epochs run, global step,
early-stop flag, full history and thermal summary.

### `eval_test.json`

The final test result: loss, Top-1, Top-5, macro-F1, per-class metrics,
confusion matrix, environment and checkpoint metadata. It is produced once per
model.

### Thermal stop

A safety stop when the GPU reaches the threshold (94 degC). The in-flight epoch
is discarded by design; only completed epochs are checkpointed. The run exits
with code 4 and writes `thermal_stop.json`.

### Queue

`scripts/run_queue.py` runs E2 -> E3 -> E4_L3 -> E5 -> E6_L3 sequentially with
pre-flight checks, cooldown, a monitor and a watcher. It never retries or resumes
automatically.

### Smoke run

A tiny run (`--smoke`) used to check the pipeline. It is labelled
`[SMOKE RUN - not a result]` and must never be reported as a study result.

---

## 9. Five-week learning path

### Week 1 - data and evaluation

1. Read Chapter 2 of `docs/PROJECT_COMPLETE_DOCUMENTATION.md`.
2. Read `docs/DATASET_INSPECTION.md`.
3. Open `data/splits/splits.csv` and count rows per split.
4. Read `src/food101/data/dataset.py` and `transforms.py`.
5. Explain why the three grayscale images would crash a naive pipeline.

### Week 2 - model basics

1. Read Chapters 3 and 4 of the main report.
2. Draw the E1 tensor shapes from `(3, 128, 128)` to `(101,)`.
3. Compute the E1 parameter count by hand and compare with 1,199,173.
4. Explain the difference between a normal residual block and an inverted
   residual block.
5. Explain what global average pooling replaces.

### Week 3 - training

1. Read Chapter 6 and `src/food101/training/engine.py`.
2. Trace one epoch: forward, loss, backward, step, validation, scheduler,
   checkpoint.
3. Explain why the best checkpoint is chosen by validation loss, not final epoch.
4. Explain why BatchNorm is frozen for pretrained runs.
5. Explain what `ReduceLROnPlateau` does and when it fired in E1.

### Week 4 - experiments and evidence

1. Read Chapters 5 and 10.
2. Reproduce the ranking table from `eval_test.json` files.
3. Compute the E4 vs E3 and E6 vs E5 differences.
4. Explain why E1 and E2 are statistically indistinguishable.
5. Explain the test-versus-validation shift and why it is a hypothesis, not a
   proven cause.

### Week 5 - engineering

1. Read Chapters 7 and 11.
2. Run the dry-run command and inspect the generated run directory.
3. Run the dashboard tests.
4. Explain the guard rails and the one-time test-set protection.
5. Read `docs/GPU_PERFORMANCE_REPORT.md` and explain why AMP was rejected.

---

## 10. Self-test

### 10.1 Short questions

1. Why is the evaluation resize 147 and not 128?
2. Why does E1 have no `features` attribute?
3. Why does E6 use two optimizer groups?
4. Why is E3 weaker than E2?
5. Why does test accuracy exceed validation accuracy for every model?
6. Why can the dashboard not re-run a model?
7. Why is stochastic depth set to 0.0?
8. Why is the crop scale `(0.6, 1.0)` rather than `(0.08, 1.0)`?
9. Why does the project stream JPEGs instead of caching the dataset?
10. Why is the 94 degC threshold described as conservative?

### 10.2 Answers

1. **147**: with the standard 0.875 crop ratio, `ceil(128 / 0.875) = 147`.
   Resizing the short side to 147 and centre-cropping 128 preserves aspect ratio
   and avoids distortion. An earlier report said 146; `docs/ERRATA.md` corrects
   it.
2. **E1 has no `features`**: `CustomCNN` is a hand-written module with `stem`,
   `stage1`-`stage4`, `gap`, `dropout` and `fc`. It is not a torchvision
   backbone, so the fine-tuning slice logic does not apply. E1 is always
   scratch/L0.
3. **Two groups**: full fine-tuning needs a smaller learning rate for pretrained
   backbone parameters (`1e-4`) and a larger one for the new head (`1e-3`).
4. **E3 weaker than E2**: E3's backbone is frozen ImageNet features; E2's
   backbone is trained on Food-101. Generic ImageNet features transfer poorly to
   fine-grained food classes, so a frozen backbone underfits.
5. **Test > validation**: validation is drawn from the official train pool, which
   is hypothesised to contain more label noise than the official test set. The
   project did not measure label noise, so this remains a hypothesis. The shift
   is systematic across all six models (4.5-6.0 pp Top-1).
6. **Dashboard cannot re-run**: it never imports torch, never instantiates a
   model and never reads test images. It only displays recorded artefacts, which
   keeps the one-time test protocol intact.
7. **Stochastic depth 0.0**: it is a strong regulariser for very large datasets.
   At 128 px and 68k training images it would remove capacity the model needs.
   The guard rail rejects other values.
8. **Crop scale `(0.6, 1.0)`**: it is aggressive enough to regularise but not so
   aggressive that the food is usually cut away. `(0.08, 1.0)` is the ImageNet
   default and would be too destructive for a small dataset.
9. **JPEG streaming**: at the chosen 128 px configurations the pipeline is not
   the bottleneck, and a full cache would cost 4.6-7.2 GiB. The project measured
   that a cache matters mainly when the GPU step exceeds about 450 img/s.
10. **94 degC conservative**: the sustained test plateaued at 86-87 degC with a
    small 3.28% throughput decline. The 94 degC stop is a safety limit, not a
    normal operating point.

---

## 11. Formula sheet

| Quantity | Formula |
|---|---|
| Convolution output size | `floor((W - K + 2P) / S) + 1` |
| Linear layer parameters | `in_features * out_features + out_features` |
| Head parameters (1280 to 101) | `1280 * 101 + 101 = 129,381` |
| Cross-entropy | `-log(p_correct)` |
| Softmax | `exp(z_i) / sum_j exp(z_j)` |
| Precision | `TP / (TP + FP)` |
| Recall | `TP / (TP + FN)` |
| F1 | `2 * precision * recall / (precision + recall)` |
| Macro-F1 | mean of per-class F1 over 101 classes |
| Top-1 | correct highest-probability predictions / N |
| Top-5 | correct in top five / N |
| Epoch steps | `ceil(train_images / batch_size)` |
| Approx. 95% CI for accuracy | `1.96 * sqrt(p * (1 - p) / n)` |

For this project, `n = 25,250` for test, so the 95% binomial interval is about
+/-0.55 pp near 70% accuracy. That is why a 0.11 pp difference between E1 and E2
is treated as noise.

---

## 12. Index

| Term | Section |
|---|---|
| Adam / AdamW | 4 |
| Augmentation | 2 |
| Batch | 4 |
| BatchNorm | 3 |
| Checkpoint | 4 |
| Class / label | 2 |
| CNN | 5 |
| Compound scaling | 5 |
| Confusion matrix | 6 |
| Convolution | 3 |
| Cross-entropy | 3 |
| cuDNN / CUDA | 7 |
| Data leakage | 2 |
| Dataset / split | 2 |
| Depthwise separable convolution | 5 |
| Determinism / seed | 4 |
| Dropout | 3 |
| Early stopping | 4 |
| Epoch | 4 |
| F1 / macro-F1 | 6 |
| Fine-tuning / frozen backbone | 5 |
| FP32 / FP16 / AMP | 7 |
| Gradient / backpropagation | 4 |
| Inverted residual | 5 |
| Learning rate / scheduler | 4 |
| Logits / softmax | 3 |
| Manifest | 2 |
| MBConv / squeeze-and-excitation | 5 |
| OOM | 7 |
| Overfitting / underfitting | 4 |
| Parameter / layer | 3 |
| Precision / recall | 6 |
| Queue | 8 |
| ReLU / pooling / GAP | 3 |
| Residual connection | 5 |
| Resume | 4 |
| Run directory / summary.json | 8 |
| Stochastic depth | 5 |
| Tensor | 3 |
| Thermal throttling / thermal stop | 7, 8 |
| Throughput | 7 |
| Top-1 / Top-5 | 6 |
| Transfer learning | 5 |
| VRAM / WDDM | 7 |

---

## 13. Where to go next

| If you want to... | Read |
|---|---|
| Understand the whole project | `docs/PROJECT_COMPLETE_DOCUMENTATION.md` |
| Find a file | `docs/PROJECT_DIRECTORY_MAP.md` |
| Run a command | `docs/EXECUTION_GUIDE.md` |
| See diagrams | `docs/PROJECT_ARCHITECTURE.md` |
| Check the data audit | `docs/DATASET_INSPECTION.md` |
| Check the hardware evidence | `docs/HARDWARE_INSPECTION.md` |
| Check the benchmarks | `docs/GPU_PERFORMANCE_REPORT.md`, `docs/GPU_STABILITY_REPORT.md` |
| Check the final results | `docs/FINAL_EVALUATION_REPORT.md` |
| Check the audit | `docs/SCIENTIFIC_AUDIT_REPORT.md` |
| Check corrections | `docs/ERRATA.md` |
