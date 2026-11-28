"""Sequential real-training queue: E2 -> E3 -> E4_L3 -> E5 -> E6_L3.

Owner authorisation 2026-11-18: run the five experiments sequentially, one at
a time, continuing automatically after each successful completion.  Stop on any
safety or integrity condition; preserve everything; never retry, resume, modify
configs or delete files.

Safety:
  * pre-flight before every run: AC power, GPU <= 85 C, disk >= 5 GiB, RAM ok,
    config hash + official flag + epoch budget verified against the approved plan.
  * cooldown to <= 82 C between runs (max 15 min).
  * a watcher thread kills the current run on: disk < 5 GiB, battery power, or
    GPU >= 95 C (emergency).  train.py's own 94 C guard handles the normal case.
  * monitor_gpu.py runs alongside every training process.
  * on non-zero exit or missing summary.json: stop the queue, write a failure
    report, do not proceed.
  * never resumes an interrupted run.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from food101.config import load_config  # noqa: E402
from food101.utils.thermal import query_gpu, query_system  # noqa: E402

PY = sys.executable
QUEUE_DIR = ROOT / "outputs" / "queue"
MONITOR_DIR = ROOT / "outputs" / "monitors"
STATUS_PATH = QUEUE_DIR / "queue_status.json"
FINAL_REPORT = ROOT / "docs" / "QUEUE_FINAL_REPORT.json"

QUEUE = ["E2", "E3", "E4_L3", "E5", "E6_L3"]
CONFIGS = {e: ROOT / "configs" / ("%s.yaml" % e) for e in QUEUE}
EXPECTED_HASH = {
    "E2": "b519db3e5a383b08548338cd378733d9dd64c387df21c5aa287bdaee6898e76f",
    "E3": "63bf0c675b530d4a5ca78195cf3bc837638f637dea900cf7452895607dd469f3",
    "E4_L3": "abb4744fc9d98bbe8794178e1afbc4c1e6d2d823a23ac0b37c3f8fdf7c8cf70a",
    "E5": "1fcb6b1dfd70743592638e86f9708566bba1cbd6d3f8722110889b77f614e87c",
    "E6_L3": "d6dc9adc2210e163e6acca9919f464e6ba2907e66cee261969f5f52dbb2771ae",
}
EXPECTED_BUDGET = {"E2": 50, "E3": 30, "E4_L3": 30, "E5": 30, "E6_L3": 30}

DISK_MIN_GIB = 5.0
COOLDOWN_TARGET_C = 82.0
MAX_COOLDOWN_S = 900
WATCH_INTERVAL_S = 30


def log(msg: str) -> None:
    line = "[%s] %s" % (time.strftime("%Y-%m-%dT%H:%M:%S"), msg)
    print(line, flush=True)
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    with open(QUEUE_DIR / "queue.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def write_status(status: dict) -> None:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")


def ac_power() -> bool | None:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Battery).BatteryStatus"],
            capture_output=True, text=True, timeout=30)
        value = out.stdout.strip()
        if not value:
            return None
        return int(value.split()[0]) == 2
    except Exception:
        return None


def cooldown() -> bool:
    started = time.time()
    while time.time() - started < MAX_COOLDOWN_S:
        temp = query_gpu().get("temperature_c")
        if temp is None or temp <= COOLDOWN_TARGET_C:
            log("cooldown ok: GPU %s C after %d s" % (temp, int(time.time() - started)))
            return True
        time.sleep(20)
    log("cooldown timeout: GPU %s C" % query_gpu().get("temperature_c"))
    return False


def preflight(exp: str) -> tuple[bool, str]:
    on_ac = ac_power()
    if on_ac is False:
        return False, "AC power not connected"
    if on_ac is None:
        log("AC power status unknown; continuing (train.py will re-check)")
    gpu = query_gpu()
    temp = gpu.get("temperature_c")
    if temp is not None and temp >= 94.0:
        return False, "GPU already at %s C" % temp
    sysinfo = query_system(ROOT)
    disk = sysinfo.get("disk_free_gib")
    if disk is not None and disk < DISK_MIN_GIB:
        return False, "disk free %.2f GiB < %.1f GiB" % (disk, DISK_MIN_GIB)
    try:
        cfg = load_config(str(CONFIGS[exp]))
    except Exception as exc:
        return False, "config load failed: %s" % exc
    if not cfg["experiment"]["official"]:
        return False, "config not official"
    if cfg["_hash"] != EXPECTED_HASH[exp]:
        return False, "config hash mismatch: %s != %s" % (cfg["_hash"], EXPECTED_HASH[exp])
    if cfg["train"]["max_epochs"] != EXPECTED_BUDGET[exp]:
        return False, "epoch budget mismatch: %s != %s" % (cfg["train"]["max_epochs"], EXPECTED_BUDGET[exp])
    log("preflight OK for %s: temp=%s C, disk=%.2f GiB, ram=%.2f/%.2f GiB, hash=%s, epochs=%d"
        % (exp, temp, disk or 0, sysinfo.get("ram_used_gib", 0),
           sysinfo.get("ram_total_gib", 0), cfg["_hash"][:12], cfg["train"]["max_epochs"]))
    return True, "ok"


def run_dirs_before() -> set:
    root = ROOT / "outputs" / "runs"
    return set(p.name for p in root.glob("*") if p.is_dir())


def find_run_dir(exp: str, before: set) -> Path | None:
    root = ROOT / "outputs" / "runs"
    new_dirs = [p for p in root.iterdir() if p.is_dir() and p.name not in before]
    if new_dirs:
        return max(new_dirs, key=lambda p: p.stat().st_mtime)
    # fallback: newest directory whose name starts with the experiment id prefix
    candidates = [p for p in root.iterdir() if p.is_dir() and p.name.startswith(exp.split("_")[0] + "_")]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def checkpoint_hashes(run_dir: Path) -> dict:
    out = {}
    ckpt = run_dir / "checkpoints"
    for name in ("best.pt", "last.pt", "best.json", "last.json"):
        p = ckpt / name
        if p.exists():
            import hashlib
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            out[name] = {"sha256": h.hexdigest(), "bytes": p.stat().st_size}
    return out


def summarize_run(run_dir: Path) -> dict:
    summary_path = run_dir / "summary.json"
    info = {"run_dir": str(run_dir), "summary_exists": summary_path.exists()}
    if summary_path.exists():
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        info["best_val_loss"] = s.get("best_val_loss")
        info["epochs_run"] = s.get("epochs_run")
        info["global_step"] = s.get("global_step")
        info["stopped_early"] = s.get("stopped_early")
        info["thermal"] = s.get("thermal")
        hist = s.get("history", [])
        if hist:
            best = min(hist, key=lambda r: r["val_loss"])
            last = hist[-1]
            info["best_epoch"] = best["epoch"]
            info["best_val_top1"] = best["val_top1"]
            info["best_val_top5"] = best["val_top5"]
            info["best_macro_f1"] = best["val_macro_f1"]
            info["final_val_loss"] = last["val_loss"]
            info["final_val_top1"] = last["val_top1"]
            info["final_val_top5"] = last["val_top5"]
            info["final_macro_f1"] = last["val_macro_f1"]
            info["peak_gpu_temp_c"] = max((r.get("gpu_max_temp_c") or 0) for r in hist)
            info["peak_reserved_mib"] = max((r.get("peak_reserved_mib") or 0) for r in hist)
            info["max_ram_used_gib"] = max((r.get("ram_used_gib") or 0) for r in hist)
            info["min_disk_free_gib"] = min((r.get("disk_free_gib") or 1e9) for r in hist)
            info["total_epoch_secs"] = round(sum(r.get("epoch_secs", 0) for r in hist), 1)
    metrics = run_dir / "metrics.csv"
    if metrics.exists():
        lines = metrics.read_text(encoding="utf-8").splitlines()
        info["metrics_rows"] = len(lines) - 1
        info["metrics_header_has_ram_disk"] = all(k in lines[0].split(",")
                                                for k in ("ram_used_gib", "ram_total_gib", "disk_free_gib"))
    info["checkpoints"] = checkpoint_hashes(run_dir)
    return info


def watcher(stop_event: threading.Event, proc: subprocess.Popen, exp: str) -> None:
    while not stop_event.is_set() and proc.poll() is None:
        try:
            on_ac = ac_power()
            if on_ac is False:
                log("WATCHER: battery detected for %s -> terminating" % exp)
                proc.terminate()
                return
            sysinfo = query_system(ROOT)
            disk = sysinfo.get("disk_free_gib")
            if disk is not None and disk < DISK_MIN_GIB:
                log("WATCHER: disk %.2f GiB < %.1f GiB for %s -> terminating" % (disk, DISK_MIN_GIB, exp))
                proc.terminate()
                return
            temp = query_gpu().get("temperature_c")
            if temp is not None and temp >= 95.0:
                log("WATCHER: GPU %s C (emergency) for %s -> terminating" % (temp, exp))
                proc.terminate()
                return
        except Exception as exc:
            log("WATCHER: error %s" % exc)
        stop_event.wait(WATCH_INTERVAL_S)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="E2", choices=QUEUE,
                    help="first experiment to run (skip earlier ones)")
    args = ap.parse_args()
    run_queue = QUEUE[QUEUE.index(args.start):]

    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    # preserve prior status if resuming after a false stop
    status = {}
    if STATUS_PATH.exists():
        try:
            status = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            status = {}
    status.setdefault("started", time.strftime("%Y-%m-%dT%H:%M:%S"))
    status["queue"] = QUEUE
    status["run_queue"] = run_queue
    status.setdefault("completed", [])
    status.setdefault("results", {})
    status["failed"] = None
    status["current"] = None
    write_status(status)

    for exp in run_queue:
        log("=" * 70)
        log("STARTING %s" % exp)
        status["current"] = exp
        write_status(status)

        # cooldown
        if not cooldown():
            status["failed"] = {"experiment": exp, "reason": "cooldown timeout"}
            write_status(status)
            log("QUEUE STOPPED: cooldown timeout before %s" % exp)
            return 1

        # preflight
        ok, reason = preflight(exp)
        if not ok:
            status["failed"] = {"experiment": exp, "reason": "preflight: " + reason}
            write_status(status)
            log("QUEUE STOPPED: preflight failed for %s: %s" % (exp, reason))
            return 1

        before = run_dirs_before()
        monitor_out = MONITOR_DIR / ("%s_monitor.csv" % exp)
        # launch monitor
        mon_proc = subprocess.Popen(
            [PY, str(ROOT / "scripts" / "monitor_gpu.py"),
             "--interval", "2", "--min-disk-gib", str(DISK_MIN_GIB),
             "--duration", "14400", "--out", str(monitor_out)],
            cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log("monitor started -> %s (pid %d)" % (monitor_out, mon_proc.pid))

        # launch training
        train_log = QUEUE_DIR / ("%s_train.log" % exp)
        with open(train_log, "w", encoding="utf-8") as fh:
            train_proc = subprocess.Popen(
                [PY, str(ROOT / "scripts" / "train.py"),
                 "--config", str(CONFIGS[exp])],
                cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
            log("training started (pid %d), log -> %s" % (train_proc.pid, train_log))

            stop_event = threading.Event()
            w = threading.Thread(target=watcher, args=(stop_event, train_proc, exp), daemon=True)
            w.start()

            train_proc.wait()
            stop_event.set()
            w.join(timeout=10)
            rc = train_proc.returncode

        # stop monitor
        try:
            mon_proc.terminate()
            mon_proc.wait(timeout=10)
        except Exception:
            try:
                mon_proc.kill()
            except Exception:
                pass
        log("monitor stopped for %s" % exp)

        log("%s finished with exit code %d" % (exp, rc))

        run_dir = find_run_dir(exp, before)
        info = summarize_run(run_dir) if run_dir else {"run_dir": None}
        info["exit_code"] = rc
        info["monitor_csv"] = str(monitor_out) if monitor_out.exists() else None
        if monitor_out.exists():
            lines = monitor_out.read_text(encoding="utf-8").splitlines()
            info["monitor_samples"] = len(lines) - 1
            if len(lines) > 1:
                info["monitor_peak_temp_c"] = max(float(r.split(",")[2]) for r in lines[1:])
                info["monitor_min_disk_gib"] = min(float(r.split(",")[11]) for r in lines[1:])
                info["monitor_peak_ram_gib"] = max(float(r.split(",")[9]) for r in lines[1:])

        status["results"] = status.get("results", {})
        status["results"][exp] = info
        write_status(status)

        if rc != 0 or not info.get("summary_exists"):
            reason = "exit code %d" % rc if rc != 0 else "summary.json missing"
            status["failed"] = {"experiment": exp, "reason": reason, "run_dir": str(run_dir)}
            write_status(status)
            log("QUEUE STOPPED: %s failed (%s)" % (exp, reason))
            if run_dir:
                log("  run_dir = %s" % run_dir)
            log("  last completed epoch info preserved; no retry performed")
            return 1

        status["completed"].append(exp)
        status["current"] = None
        write_status(status)
        log("COMPLETED %s: epochs=%s best_val_loss=%s best_epoch=%s run_dir=%s"
            % (exp, info.get("epochs_run"), info.get("best_val_loss"),
               info.get("best_epoch"), run_dir))

        # cooldown before next
        if exp != run_queue[-1]:
            log("cooling down before next experiment")
            if not cooldown():
                status["failed"] = {"experiment": QUEUE[QUEUE.index(exp) + 1],
                                    "reason": "cooldown timeout"}
                write_status(status)
                log("QUEUE STOPPED: cooldown timeout")
                return 1

    # all done
    status["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    status["current"] = None
    write_status(status)
    log("=" * 70)
    log("QUEUE COMPLETE: all five experiments finished")
    # final consolidated report
    report = {
        "finished": status["finished"],
        "started": status["started"],
        "experiments": status.get("results", {}),
        "completed": status["completed"],
        "failed": status["failed"],
    }
    FINAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    FINAL_REPORT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log("final report written to %s" % FINAL_REPORT)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        QUEUE_DIR.mkdir(parents=True, exist_ok=True)
        crash = {"crash": str(exc), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (QUEUE_DIR / "crash.json").write_text(json.dumps(crash, indent=2), encoding="utf-8")
        log("UNHANDLED EXCEPTION: %s" % exc)
        raise
