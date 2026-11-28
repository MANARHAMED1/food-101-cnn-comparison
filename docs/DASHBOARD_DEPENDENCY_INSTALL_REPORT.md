# Dashboard dependency installation report

**Date:** 2026-11-18
**Scope:** Step 1 only - install the three approved dashboard packages into the
existing project venv.
**Interpreter:** `D:\projet_dl\.venv\Scripts\python.exe` (Python 3.12.0).
**System Python:** not used.
**Dashboard implementation:** not started.

---

## 1. Approved target

Option B was approved to preserve the audited environment:

```
streamlit==1.67.0
plotly==6.9.0
pandas==3.0.3
```

Streamlit 1.67.0 declares `pillow<14,>=9.2.0`, so the existing Pillow 13.0.0 is
kept. Streamlit 1.59.2 would have required a Pillow downgrade to 12.3.0 and was
therefore rejected.

## 2. Pre-installation resolver check

A final dry run was executed immediately before installation:

```powershell
.\.venv\Scripts\python.exe -m pip install --dry-run `
  --upgrade-strategy only-if-needed `
  --report <temp>\pip_dryrun_final.json `
  "streamlit==1.67.0" "plotly==6.9.0" "pandas==3.0.3"
```

Result:

| Check | Result |
|---|---|
| Existing packages proposed for change | **none** |
| New packages proposed | 29 |
| torch / torchvision / numpy / pillow in install list | none |
| Planned command accepted | yes |

## 3. Installation command

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade-strategy only-if-needed `
  "streamlit==1.67.0" "plotly==6.9.0" "pandas==3.0.3"
```

Outcome: `Successfully installed` 29 new packages; no uninstall, downgrade or
upgrade of any existing package.

## 4. Before/after inventory comparison

| Metric | Before | After |
|---|---:|---:|
| Installed distributions | 16 | 45 |
| Existing packages changed | - | **0** |
| Existing packages missing | - | **0** |
| New packages added | - | 29 |
| `pip check` | clean | **clean** |

The full before/after diff was computed from two `pip freeze` captures. All 16
pre-existing distributions retained their exact recorded versions.

### 4.1 Pre-existing packages (all unchanged)

```
filelock==4.2.4
fsspec==2026.9.0
Jinja2==3.1.6
MarkupSafe==3.0.3
mpmath==1.3.0
networkx==3.7
numpy==2.5.4
packaging==26.3
pillow==13.0.0
PyYAML==6.0.2
setuptools==78.1.0
sympy==1.14.0
torch==2.7.1+cu118
torchvision==0.22.1+cu118
typing_extensions==4.16.0
wheel==0.48.0
```

### 4.2 New packages (29)

```
altair==6.3.0
anyio==4.16.0
attrs==26.1.0
certifi==2026.10.23
charset-normalizer==3.5.2
click==8.5.1
h11==0.16.0
idna==3.20
itsdangerous==2.2.0
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
narwhals==2.29.0
pandas==3.0.3
plotly==6.9.0
protobuf==7.36.2
pyarrow==26.0.1
pydeck==0.9.3
python-dateutil==4.0.0
python-multipart==0.0.34
referencing==0.37.0
requests==2.34.2
rpds-py==2026.9.1
starlette==1.10.0
streamlit==1.67.0
tzdata==2026.6
urllib3==2.8.0
uvicorn==0.54.0
watchdog==7.1.0
websockets==17.4
```

## 5. Post-installation verification

| Requirement | Result |
|---|---|
| `pip check` | **No broken requirements found** |
| Streamlit | **1.67.0** |
| Plotly | **6.9.0** |
| Pandas | **3.0.3** |
| Pillow | **13.0.0** (unchanged) |
| NumPy | **2.5.4** (unchanged) |
| PyTorch | **2.7.1+cu118** (unchanged) |
| Torchvision | **0.22.1+cu118** (unchanged) |
| CUDA available | **True** (`torch.version.cuda = 11.8`) |
| GPU detected | **NVIDIA GeForce GTX 1650** |
| Streamlit CLI | **1.67.0** (`python -m streamlit --version`) |
| All 16 previous packages exact | **True** |

Additional smoke checks:

- `import streamlit`, `plotly`, `pandas`, `numpy`, `torch`, `torchvision` all
  succeed on the venv interpreter.
- Existing project modules import normally: `food101.config`, `food101.data`,
  `food101.models`, `food101.evaluation.metrics`.
- `load_config("configs/E6_L3.yaml")` returns hash `d6dc9adc2210...` with
  `official = True`, matching the approved configuration.

## 6. Full post-installation inventory (45 distributions)

```
altair==6.3.0
anyio==4.16.0
attrs==26.1.0
certifi==2026.10.23
charset-normalizer==3.5.2
click==8.5.1
filelock==4.2.4
fsspec==2026.9.0
h11==0.16.0
idna==3.20
itsdangerous==2.2.0
Jinja2==3.1.6
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
MarkupSafe==3.0.3
mpmath==1.3.0
narwhals==2.29.0
networkx==3.7
numpy==2.5.4
packaging==26.3
pandas==3.0.3
pillow==13.0.0
plotly==6.9.0
protobuf==7.36.2
pyarrow==26.0.1
pydeck==0.9.3
python-dateutil==4.0.0
python-multipart==0.0.34
PyYAML==6.0.2
referencing==0.37.0
requests==2.34.2
rpds-py==2026.9.1
setuptools==78.1.0
starlette==1.10.0
streamlit==1.67.0
sympy==1.14.0
torch==2.7.1+cu118
torchvision==0.22.1+cu118
typing_extensions==4.16.0
tzdata==2026.6
urllib3==2.8.0
uvicorn==0.54.0
watchdog==7.1.0
websockets==17.4
wheel==0.48.0
```

## 7. Project artefacts

No project source code, configuration, checkpoint, split, evaluation output or
official report was modified during Step 1. The only repository change is this
new report file.

## 8. Status

Step 1 passed every condition. Dashboard implementation has **not** started.
Awaiting the next instruction.
