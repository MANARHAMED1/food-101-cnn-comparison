"""Post-E1 essential checks and the single authorised E2 smoke test.

Owner instruction (2026-11-18): let the running E1 job finish untouched, then
perform only the approved essential checks and one short E2 smoke test.  This
script does exactly that and nothing else:

1. wait for ``summary.json`` in the running E1 run directory (never touches it);
2. let the GPU cool to <= 82 degC (max 15 min) before the next GPU work;
3. minimal CUDA availability check;
4. ``--dry-run`` for E2, E3, E4_L3, E5, E6_L3 (config guard + model build);
5. one ``--smoke --epochs 1`` run of E2, then verify its artefacts.

It never starts a real training run, never changes a configuration and never
deletes anything.  All outputs go to ``outputs/checks`` and the machine-readable
result to ``docs/post_e1_checks.json``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from food101.utils.thermal import query_gpu, query_system  # noqa: E402

PY = sys.executable
E1_DIR = ROOT / "outputs" / "runs" / "E1_scratch_L0_20261117-223600_b441dc05"
CHECKS_ROOT = ROOT / "outputs" / "checks"
LOG_PATH = CHECKS_ROOT / "post_e1_checks.log"
REPORT_PATH = ROOT / "docs" / "post_e1_checks.json"

COOLDOWN_TARGET_C = 82.0
MAX_COOLDOWN_S = 900
E1_TIMEOUT_S = 7200
POST_E1_SETTLE_S = 60

DRY_RUNS = ["E2", "E3", "E4_L3", "E5", "E6_L3"]
CUDA_PROBE = (
    "import torch;"
    "assert torch.cuda.is_available(), 'CUDA unavailable';"
    "print('device', torch.cuda.get_device_name(0));"
    "print('capability', torch.cuda.get_device_capability(0));"
    "x = torch.ones(1, device='cuda');"
    "assert float(x + 1) == 2.0;"
    "print('cuda-probe-ok')"
)


def log(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}"
    print(line, flush=True)
    CHECKS_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run(cmd: list[str], timeout: int) -> dict:
    log("RUN " + " ".join(cmd))
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True,
                              text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        log(f"  TIMEOUT after {timeout}s")
        return {"cmd": cmd, "returncode": None, "timeout": True}
    for line in (proc.stdout or "").strip().splitlines()[-6:]:
        log("  | " + line)
    if proc.returncode != 0:
        for line in (proc.stderr or "").strip().splitlines()[-8:]:
            log("  ! " + line)
    log(f"  exit {proc.returncode}")
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout_tail": (proc.stdout or "").strip().splitlines()[-6:],
        "stderr_tail": (proc.stderr or "").strip().splitlines()[-8:],
    }


def write_report(report: dict) -> None:
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"report written to {REPORT_PATH}")


def wait_for_e1() -> bool:
    target = E1_DIR / "summary.json"
    deadline = time.time() + E1_TIMEOUT_S
    log(f"waiting for {target}")
    while time.time() < deadline:
        if target.exists():
            log("E1 summary.json found; E1 is finished")
            return True
        time.sleep(20)
    log("TIMEOUT waiting for E1 to finish")
    return False


def cool_down() -> dict:
    started = time.time()
    while time.time() - started < MAX_COOLDOWN_S:
        gpu = query_gpu()
        temp = gpu.get("temperature_c")
        if temp is None:
            log("no GPU temperature reported; continuing")
            return {"temperature_c": None, "waited_s": round(time.time() - started, 1)}
        if temp <= COOLDOWN_TARGET_C:
            waited = round(time.time() - started, 1)
            log(f"GPU at {temp} C (<= {COOLDOWN_TARGET_C} C), waited {waited} s")
            return {"temperature_c": temp, "waited_s": waited}
        time.sleep(20)
    gpu = query_gpu()
    waited = round(time.time() - started, 1)
    log(f"cooldown timed out after {waited} s at {gpu.get('temperature_c')} C")
    return {"temperature_c": gpu.get("temperature_c"), "waited_s": waited,
            "timeout": True}


def smoke_artefacts() -> dict:
    smoke_root = CHECKS_ROOT / "smoke"
    runs = sorted((p for p in smoke_root.glob("E2_*") if p.is_dir()),
                  key=lambda p: p.stat().st_mtime)
    if not runs:
        return {"found": False}
    run_dir = runs[-1]
    metrics = run_dir / "metrics.csv"
    header: list[str] = []
    if metrics.exists():
        header = metrics.read_text(encoding="utf-8").splitlines()[0].split(",")
    return {
        "found": True,
        "run_dir": str(run_dir),
        "summary": (run_dir / "summary.json").exists(),
        "metrics_rows": max(0, len(metrics.read_text(encoding="utf-8").splitlines()) - 1)
        if metrics.exists() else 0,
        "ram_disk_columns": all(k in header for k in
                                ("ram_used_gib", "ram_total_gib", "disk_free_gib")),
        "best_pt": (run_dir / "checkpoints" / "best.pt").exists(),
        "last_pt": (run_dir / "checkpoints" / "last.pt").exists(),
        "config_resolved": (run_dir / "config_resolved.json").exists(),
        "run_settings": json.loads((run_dir / "run_settings.json").read_text(encoding="utf-8"))
        if (run_dir / "run_settings.json").exists() else {},
    }


def main() -> int:
    CHECKS_ROOT.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "purpose": "post-E1 essential checks + one E2 smoke test; no real training",
        "e1_run_dir": str(E1_DIR),
        "checks": {},
    }

    if not wait_for_e1():
        report["status"] = "e1-timeout"
        write_report(report)
        return 2

    time.sleep(POST_E1_SETTLE_S)
    report["system_after_e1"] = {
        "gpu": query_gpu(),
        "system": query_system(ROOT),
    }
    log("system after E1: " + json.dumps(report["system_after_e1"]))

    cool = cool_down()
    report["cooldown"] = cool
    if cool.get("timeout") or (cool.get("temperature_c") or 0) >= 94.0:
        report["status"] = "cooldown-aborted"
        write_report(report)
        return 2

    cuda = run([PY, "-c", CUDA_PROBE], timeout=300)
    report["cuda"] = cuda

    dry = {}
    for name in DRY_RUNS:
        dry[name] = run([PY, "scripts/train.py", "--config", f"configs/{name}.yaml",
                         "--dry-run", "--outputs-root", "outputs/checks/dryruns"],
                        timeout=900)
    report["dry_runs"] = dry

    dry_ok = all(r.get("returncode") == 0 for r in dry.values())
    if cuda.get("returncode") != 0 or not dry_ok:
        report["status"] = "failed-before-smoke"
        write_report(report)
        return 1

    smoke = run([PY, "scripts/train.py", "--config", "configs/E2.yaml",
                 "--smoke", "--epochs", "1",
                 "--outputs-root", "outputs/checks/smoke"], timeout=3600)
    artefacts = smoke_artefacts()
    report["smoke"] = {"run": smoke, "artefacts": artefacts}
    report["system_after_smoke"] = {"gpu": query_gpu(),
                                    "system": query_system(ROOT)}

    ok = (smoke.get("returncode") == 0 and artefacts.get("found")
          and artefacts.get("summary") and artefacts.get("best_pt")
          and artefacts.get("last_pt") and artefacts.get("ram_disk_columns"))
    report["status"] = "passed" if ok else "failed"
    write_report(report)
    log(f"final status: {report['status']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
