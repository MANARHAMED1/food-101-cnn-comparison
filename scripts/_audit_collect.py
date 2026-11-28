"""Read-only scientific audit data collector for E1-E6.

No training, no modification of results. Only reads files and checkpoints.
"""
import csv, hashlib, json, os, re, sys
from pathlib import Path

ROOT = Path(r"D:\projet_dl")
sys.path.insert(0, str(ROOT / "src"))

RUNS = {
    "E1": ROOT / "outputs" / "runs" / "E1_scratch_L0_20261117-223600_b441dc05",
    "E2": ROOT / "outputs" / "runs" / "E2_scratch_L0_20261118-012258_b519db3e",
    "E3": ROOT / "outputs" / "runs" / "E3_frozen_L0_20261118-033459_63bf0c67",
    "E4_L3": ROOT / "outputs" / "runs" / "E4_finetune_L3_20261118-073016_abb4744f",
    "E5": ROOT / "outputs" / "runs" / "E5_frozen_L0_20261118-082659_1fcb6b1d",
    "E6_L3": ROOT / "outputs" / "runs" / "E6_finetune_L3_20261118-093917_d6dc9adc",
}
EXPECTED_HASH = {
    "E1": "b441dc0579b967b7ce61247624dcd0cf1c0dcbb80967db9640854fdac090032a",
    "E2": "b519db3e5a383b08548338cd378733d9dd64c387df21c5aa287bdaee6898e76f",
    "E3": "63bf0c675b530d4a5ca78195cf3bc837638f637dea900cf7452895607dd469f3",
    "E4_L3": "abb4744fc9d98bbe8794178e1afbc4c1e6d2d823a23ac0b37c3f8fdf7c8cf70a",
    "E5": "1fcb6b1dfd70743592638e86f9708566bba1cbd6d3f8722110889b77f614e87c",
    "E6_L3": "d6dc9adc2210e163e6acca9919f464e6ba2907e66cee261969f5f52dbb2771ae",
}
BUDGET = {"E1": 50, "E2": 50, "E3": 30, "E4_L3": 30, "E5": 30, "E6_L3": 30}

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def safe_load_ckpt(p):
    import torch
    try:
        obj = torch.load(p, map_location="cpu", weights_only=False)
        return {"ok": True, "epoch": obj.get("epoch"), "best_val_loss": obj.get("best_val_loss"),
                "global_step": obj.get("global_step"), "keys": list(obj.keys())}
    except Exception as e:
        return {"ok": False, "error": repr(e)}

audit = {}
for exp, rd in RUNS.items():
    info = {"run_dir": str(rd), "exists": rd.exists()}
    # files
    expected_files = ["summary.json", "metrics.csv", "train.log", "config_resolved.json",
                      "env.json", "model.json", "run_settings.json"]
    info["files"] = {}
    for fn in expected_files:
        p = rd / fn
        info["files"][fn] = {"exists": p.exists(), "bytes": p.stat().st_size if p.exists() else 0}
    # checkpoints
    ckpt = rd / "checkpoints"
    info["checkpoints"] = {}
    for name in ("best.pt", "last.pt", "best.json", "last.json"):
        p = ckpt / name
        info["checkpoints"][name] = {
            "exists": p.exists(),
            "bytes": p.stat().st_size if p.exists() else 0,
            "sha256": sha256_file(p) if p.exists() else None,
        }
    # checkpoint metadata
    for name in ("best.pt", "last.pt"):
        p = ckpt / name
        if p.exists():
            info["checkpoints"][name]["meta"] = safe_load_ckpt(p)
    # config hash from config_resolved.json
    cr = rd / "config_resolved.json"
    if cr.exists():
        cfg = json.loads(cr.read_text(encoding="utf-8"))
        info["config_hash"] = cfg.get("_hash")
        info["config_source"] = cfg.get("_source")
        info["official"] = cfg.get("experiment", {}).get("official")
        info["max_epochs_resolved"] = cfg.get("train", {}).get("max_epochs")
        info["experiment_id"] = cfg.get("experiment", {}).get("id")
    # run_settings
    rs = rd / "run_settings.json"
    if rs.exists():
        info["run_settings"] = json.loads(rs.read_text(encoding="utf-8"))
    # summary
    sj = rd / "summary.json"
    if sj.exists():
        s = json.loads(sj.read_text(encoding="utf-8"))
        info["summary"] = {
            "best_val_loss": s.get("best_val_loss"),
            "epochs_run": s.get("epochs_run"),
            "global_step": s.get("global_step"),
            "stopped_early": s.get("stopped_early"),
            "thermal": s.get("thermal"),
        }
        hist = s.get("history", [])
        info["history_len"] = len(hist)
        if hist:
            best = min(hist, key=lambda r: r["val_loss"])
            info["best_epoch_from_history"] = best["epoch"]
            info["best_row"] = {k: best.get(k) for k in ("epoch", "global_step", "train_loss", "train_top1", "val_loss", "val_top1", "val_top5", "val_macro_f1", "lr_head", "improved", "epochs_without_improvement", "gpu_max_temp_c", "peak_reserved_mib")}
            last = hist[-1]
            info["last_epoch_row"] = {k: last.get(k) for k in ("epoch", "global_step", "train_loss", "train_top1", "val_loss", "val_top1", "val_top5", "val_macro_f1", "lr_head", "improved", "epochs_without_improvement", "gpu_max_temp_c", "peak_reserved_mib")}
            # curve stats
            info["curve"] = {
                "epochs": [r["epoch"] for r in hist],
                "train_loss": [r["train_loss"] for r in hist],
                "train_top1": [r["train_top1"] for r in hist],
                "val_loss": [r["val_loss"] for r in hist],
                "val_top1": [r["val_top1"] for r in hist],
                "val_top5": [r["val_top5"] for r in hist],
                "macro_f1": [r["val_macro_f1"] for r in hist],
                "lr_head": [r["lr_head"] for r in hist],
                "gpu_max_temp": [r.get("gpu_max_temp_c") for r in hist],
                "peak_reserved_mib": [r.get("peak_reserved_mib") for r in hist],
                "epoch_secs": [r.get("epoch_secs") for r in hist],
                "train_img_s": [r.get("train_img_s") for r in hist],
            }
            info["train_val_gap_final"] = round(last["train_top1"] - last["val_top1"], 4)
            info["val_loss_min"] = min(r["val_loss"] for r in hist)
            info["val_loss_min_epoch"] = min(hist, key=lambda r: r["val_loss"])["epoch"]
            info["val_top1_max"] = max(r["val_top1"] for r in hist)
            info["val_top1_max_epoch"] = max(hist, key=lambda r: r["val_top1"])["epoch"]
            # monotonic / nan checks
            import math
            nan_check = any(
                (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) for r in hist for v in r.values() if isinstance(v, (int, float)))
            info["has_nan_or_inf"] = nan_check
            # img/s range
            imgs = [r.get("train_img_s", 0) for r in hist if r.get("train_img_s")]
            info["img_s_min"] = min(imgs) if imgs else None
            info["img_s_max"] = max(imgs) if imgs else None
            # patience progression
            info["max_patience_reached"] = max((r.get("epochs_without_improvement", 0) for r in hist))
            # lr changes
            lrs = [r["lr_head"] for r in hist]
            lr_changes = [(hist[i]["epoch"], lrs[i-1], lrs[i]) for i in range(1, len(lrs)) if lrs[i] != lrs[i-1]]
            info["lr_changes"] = lr_changes
    # metrics.csv
    mc = rd / "metrics.csv"
    if mc.exists():
        with open(mc, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        info["metrics_rows"] = len(rows)
        info["metrics_header"] = list(rows[0].keys()) if rows else []
        # check monotonic global_step
        gs = [int(r["global_step"]) for r in rows]
        info["global_step_monotonic"] = all(gs[i] < gs[i+1] for i in range(len(gs)-1))
        info["epochs_in_csv"] = [int(r["epoch"]) for r in rows]
    # train.log
    tl = rd / "train.log"
    if tl.exists():
        text = tl.read_text(encoding="utf-8", errors="replace")
        info["log_lines"] = text.count("\n")
        info["log_has_thermal_stop"] = "THERMAL STOP" in text or "STOPPED FOR THERMAL" in text
        info["log_has_traceback"] = "Traceback" in text
        info["log_has_error"] = "ERROR" in text.upper()
        info["log_has_resume"] = "RESUMED" in text
        # ac power line
        m = re.search(r"AC power\s*:\s*(.+)", text)
        info["log_ac_power"] = m.group(1).strip() if m else None
        m = re.search(r"config hash\s*:\s*(\S+)", text)
        info["log_config_hash"] = m.group(1).strip() if m else None
        m = re.search(r"official\s*:\s*(.+)", text)
        info["log_official"] = m.group(1).strip() if m else None
        # early stopping line
        m = re.search(r"early stopping at epoch (\d+)", text)
        info["log_early_stop_epoch"] = int(m.group(1)) if m else None
        # thermal max from log
        m = re.search(r"thermal summary: max ([\d.]+) C over (\d+) samples", text)
        info["log_thermal_summary"] = (float(m.group(1)), int(m.group(2))) if m else None
        # finished line
        m = re.search(r"finished: best_val_loss ([\d.]+), global_step (\d+), epochs (\d+)", text)
        info["log_finished"] = (float(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    # monitor csv
    mon = ROOT / "outputs" / "monitors" / ("%s_monitor.csv" % exp)
    info["monitor_csv"] = str(mon) if mon.exists() else None
    if mon.exists():
        lines = mon.read_text(encoding="utf-8").splitlines()
        info["monitor_samples"] = len(lines) - 1
        if len(lines) > 1:
            info["monitor_peak_temp"] = max(float(r.split(",")[2]) for r in lines[1:])
            info["monitor_min_disk"] = min(float(r.split(",")[11]) for r in lines[1:])
            info["monitor_peak_ram"] = max(float(r.split(",")[9]) for r in lines[1:])
    # test-set access evidence
    info["test_split_hash_check"] = None
    audit[exp] = info

# test split hash
import hashlib
def h(p):
    hh = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1<<20), b""): hh.update(c)
    return hh.hexdigest()
audit["_test_split"] = {
    "docs_splits_csv": h(ROOT / "docs" / "splits.csv"),
    "data_splits_csv": h(ROOT / "data" / "splits" / "splits.csv"),
    "expected": "3897ff22099fe5ec2af5dbaa47263574f2119727cb19029c4dd4b0517b288fe2",
}
# predictions_test / eval_test files
audit["_test_artifacts"] = {
    "predictions_test_csv_exists": (ROOT / "outputs" / "predictions_test.csv").exists(),
    "eval_test_json_exists": (ROOT / "outputs" / "eval_test.json").exists(),
}
# grep for test evaluation in logs
test_mentions = {}
for exp, rd in RUNS.items():
    tl = rd / "train.log"
    if tl.exists():
        txt = tl.read_text(encoding="utf-8", errors="replace")
        test_mentions[exp] = txt.lower().count("test")
    else:
        test_mentions[exp] = 0
audit["_test_mentions_in_logs"] = test_mentions

# overall
json.dump(audit, open(ROOT / "docs" / "SCIENTIFIC_AUDIT_DATA.json", "w"), indent=2, default=str)
print("written")
# print compact summary
for exp in RUNS:
    i = audit[exp]
    s = i.get("summary", {})
    print(exp, "epochs=", s.get("epochs_run"), "best_ep=", i.get("best_epoch_from_history"),
          "best_vl=", s.get("best_val_loss"), "peakT=", s.get("thermal", {}).get("max_temperature_c"),
          "files_ok=", all(v["exists"] for v in i["files"].values()),
          "ckpts_ok=", all(v["exists"] for v in i["checkpoints"].values()),
          "hash_match=", i.get("config_hash") == EXPECTED_HASH[exp])