"""Typed errors raised by the read-only data layer."""

from __future__ import annotations

from pathlib import Path


class DashboardDataError(RuntimeError):
    """A required artefact is missing, malformed or inconsistent."""

    def __init__(self, path: Path | str, reason: str) -> None:
        self.path = str(path)
        self.reason = reason
        super().__init__(f"{self.path}: {reason}")


class DashboardIntegrityError(DashboardDataError):
    """Recorded hashes or invariants disagree with the artefact contents."""
