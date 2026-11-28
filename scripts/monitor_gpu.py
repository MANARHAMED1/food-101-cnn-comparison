"""Standalone GPU/RAM/disk monitor: log temperature, utilisation, memory, system
RAM and free disk space to CSV.

Intended to run alongside training in a second terminal (owner decision D-Q6:)
"Monitor GPU temperature, utilization and memory during training", with the
agreed 94 degC conservative stop threshold.  The training loop has its own
in-process guard; this script provides an independent, continuous record.

Example
-------
    python scripts/monitor_gpu.py --interval 2 --out docs/gpu_thermal_monitor.csv

Stop with Ctrl+C.  Rows are flushed every sample, so a crash loses at most one.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from food101.utils.thermal import (  # noqa: E402
    DEFAULT_THRESHOLD_C, query_gpu, query_system,
)

FIELDS = ["timestamp", "elapsed_s", "temperature_c", "utilization_pct",
          "memory_used_mib", "memory_total_mib", "power_w", "clock_mhz",
          "above_threshold", "ram_used_gib", "ram_total_gib", "disk_free_gib"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between samples")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "docs" / "gpu_thermal_monitor.csv"))
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD_C)
    ap.add_argument("--disk-path", default=str(PROJECT_ROOT),
                    help="path whose filesystem is monitored for free space")
    ap.add_argument("--min-disk-gib", type=float, default=5.0,
                    help="warn once below this many GiB free")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="stop after N seconds; 0 = run until Ctrl+C")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    t0 = time.perf_counter()
    peak = 0.0
    samples = 0

    sample = query_gpu()
    if not sample:
        print("nvidia-smi unavailable; nothing to monitor")
        return 1

    print(f"monitoring GPU/RAM/disk every {args.interval:g}s -> {out}")
    print(f"stop threshold {args.threshold:g} C; low-disk warning "
          f"< {args.min_disk_gib:g} GiB; Ctrl+C to stop")
    low_disk_reported = False
    try:
        with open(out, "a", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                wr.writeheader()
            while True:
                stats = query_gpu()
                if stats:
                    system = query_system(args.disk_path)
                    elapsed = time.perf_counter() - t0
                    temp = stats.get("temperature_c")
                    above = int(temp is not None and temp >= args.threshold)
                    peak = max(peak, temp or 0.0)
                    samples += 1
                    wr.writerow({
                        "timestamp": stats.get("timestamp"),
                        "elapsed_s": round(elapsed, 2),
                        "temperature_c": temp,
                        "utilization_pct": stats.get("utilization_pct"),
                        "memory_used_mib": stats.get("memory_used_mib"),
                        "memory_total_mib": stats.get("memory_total_mib"),
                        "power_w": stats.get("power_w"),
                        "clock_mhz": stats.get("clock_mhz"),
                        "above_threshold": above,
                        "ram_used_gib": system.get("ram_used_gib"),
                        "ram_total_gib": system.get("ram_total_gib"),
                        "disk_free_gib": system.get("disk_free_gib"),
                    })
                    f.flush()
                    if above:
                        print(f"WARNING: {temp:.0f} C >= stop threshold "
                              f"{args.threshold:.0f} C")
                    disk_free = system.get("disk_free_gib")
                    if (disk_free is not None and disk_free < args.min_disk_gib
                            and not low_disk_reported):
                        low_disk_reported = True
                        print(f"WARNING: only {disk_free:.1f} GiB free on "
                              f"{args.disk_path}")
                    if samples % 30 == 0:
                        print(f"  t={elapsed:7.1f}s temp={temp} C "
                              f"util={stats.get('utilization_pct')}% "
                              f"mem={stats.get('memory_used_mib')} MiB peak={peak:.0f} C "
                              f"ram={system.get('ram_used_gib')}/"
                              f"{system.get('ram_total_gib')} GiB "
                              f"disk_free={disk_free} GiB")
                if args.duration and (time.perf_counter() - t0) >= args.duration:
                    break
                time.sleep(max(0.05, args.interval))
    except KeyboardInterrupt:
        print("\nstopped by user")
    print(f"wrote {out}: {samples} samples, peak {peak:.0f} C")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
