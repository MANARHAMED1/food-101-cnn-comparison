"""GPU thermal and utilisation monitoring (owner decision D-Q6).

Policy agreed with the owner on 2026-11-17:

* training runs on AC power only;
* GPU temperature, utilisation and memory are monitored during training;
* **94 degC is the conservative stop threshold**, consistent with the threshold
  monitored in Task 0.F;
* any unexpected instability, error or significant thermal issue stops the run
  and is reported;
* driver, CUDA, PyTorch and system power settings are never changed.

Two entry points:

``ThermalMonitor``
    Cheap in-loop watchdog.  Called once per epoch and every N optimisation
    steps.  Raises :class:`ThermalStop` when the threshold is reached so the
    training loop can close cleanly *after* a checkpoint has been written; the
    run is then resumed manually once the machine has cooled.

``query_gpu``
    One nvidia-smi sample, also used by ``scripts/monitor_gpu.py`` for
    independent 1 Hz logging.

``query_system``
    One stdlib-only RAM/disk sample (GiB), logged next to the GPU sample in
    ``metrics.csv`` and in the standalone monitor CSV.  Nothing is installed and
    no system setting is changed.

nvidia-smi is queried through a subprocess (~40-80 ms), so the watchdog is
deliberately sparse inside the step loop.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

DEFAULT_THRESHOLD_C = 94.0

_QUERY = ("temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,"
          "clocks.sm")


class ThermalStop(RuntimeError):
    """Raised when the GPU reaches the agreed thermal stop threshold."""

    def __init__(self, temperature_c: float, threshold_c: float, where: str):
        super().__init__(
            f"GPU reached {temperature_c:.0f} degC ({where}) "
            f"with a stop threshold of {threshold_c:.0f} degC")
        self.temperature_c = temperature_c
        self.threshold_c = threshold_c
        self.where = where


def _parse(value: str):
    value = value.strip()
    if not value or value.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]"):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def query_gpu(timeout: int = 15) -> dict:
    """Return one GPU sample, or ``{}`` if nvidia-smi is unavailable.

    Keys: temperature_c, utilization_pct, memory_used_mib, memory_total_mib,
    power_w, clock_mhz, timestamp.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout,
        )
    except Exception:
        return {}
    line = out.stdout.strip().splitlines()
    if not line:
        return {}
    parts = [p for p in line[0].split(",")]
    if len(parts) < 6:
        return {}
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "temperature_c": _parse(parts[0]),
        "utilization_pct": _parse(parts[1]),
        "memory_used_mib": _parse(parts[2]),
        "memory_total_mib": _parse(parts[3]),
        "power_w": _parse(parts[4]),
        "clock_mhz": _parse(parts[5]),
    }


def _ram_bytes() -> tuple[int | None, int | None]:
    """Return ``(total, available)`` physical memory in bytes, stdlib only."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys), int(stat.ullAvailPhys)
            return None, None
        page = os.sysconf("SC_PAGE_SIZE")
        return (int(page * os.sysconf("SC_PHYS_PAGES")),
                int(page * os.sysconf("SC_AVPHYS_PAGES")))
    except Exception:
        return None, None


def query_system(disk_path: str | Path | None = None) -> dict:
    """Return one RAM/disk sample in GiB, using only the standard library.

    Keys (all optional, omitted when unavailable): ``ram_total_gib``,
    ``ram_used_gib``, ``ram_available_gib``, ``disk_path``, ``disk_total_gib``,
    ``disk_free_gib``.  Sampling is cheap enough for a per-epoch row and for the
    1 Hz standalone monitor; no packages are installed.
    """
    out: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    total, available = _ram_bytes()
    if total and available is not None:
        out["ram_total_gib"] = round(total / 2 ** 30, 2)
        out["ram_available_gib"] = round(available / 2 ** 30, 2)
        out["ram_used_gib"] = round((total - available) / 2 ** 30, 2)
    if disk_path is not None:
        try:
            usage = shutil.disk_usage(str(disk_path))
        except OSError:
            pass
        else:
            out["disk_path"] = str(disk_path)
            out["disk_total_gib"] = round(usage.total / 2 ** 30, 2)
            out["disk_free_gib"] = round(usage.free / 2 ** 30, 2)
    return out


class ThermalMonitor:
    """Sparse in-loop watchdog around the agreed 94 degC stop threshold."""

    def __init__(self, threshold_c: float = DEFAULT_THRESHOLD_C,
                 log: Callable[[str], None] | None = None,
                 check_every: int = 100):
        self.threshold_c = float(threshold_c)
        self.log = log or (lambda _msg: None)
        self.check_every = max(1, int(check_every))
        self.max_temperature_c: float | None = None
        self.samples = 0
        self.last: dict = {}

    def _sample(self) -> dict:
        stats = query_gpu()
        if not stats:
            return {}
        self.samples += 1
        self.last = stats
        temp = stats.get("temperature_c")
        if temp is not None:
            self.max_temperature_c = (temp if self.max_temperature_c is None
                                      else max(self.max_temperature_c, temp))
        return stats

    def check(self, where: str) -> dict:
        """Sample once and raise :class:`ThermalStop` if at/above threshold."""
        stats = self._sample()
        temp = stats.get("temperature_c")
        if temp is not None and temp >= self.threshold_c:
            raise ThermalStop(temp, self.threshold_c, where)
        return stats

    def maybe_check(self, step: int, where: str) -> None:
        """Check only on the configured cadence (step 1 always checked)."""
        if step == 1 or step % self.check_every == 0:
            self.check(f"{where} step {step}")

    def summary(self) -> dict:
        return {
            "threshold_c": self.threshold_c,
            "max_temperature_c": self.max_temperature_c,
            "samples": self.samples,
            "last": self.last,
        }
