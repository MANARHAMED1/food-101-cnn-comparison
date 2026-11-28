r"""Protected-tree SHA-256 snapshot tool.

Usage (from the project root):

    .\.venv\Scripts\python.exe dashboard\tools\snapshot.py --out dashboard\.cache\before.json

    # after running the dashboard or the tests
    .\.venv\Scripts\python.exe dashboard\tools\snapshot.py --out dashboard\.cache\after.json `
        --compare dashboard\.cache\before.json

Only the protected directories (outputs, docs, configs, data) are read. The JSON
snapshot is written to the path given by ``--out``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.data.integrity import compare_snapshots, snapshot  # noqa: E402


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description="Hash the protected project tree.")
    parser.add_argument("--out", required=True, help="Snapshot JSON path (relative to the project root).")
    parser.add_argument("--compare", help="Earlier snapshot to compare against.")
    args = parser.parse_args()

    records = snapshot()
    out_path = _resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=1, sort_keys=True)
    print(f"{len(records):,} protected files hashed -> {out_path}")

    if args.compare:
        compare_path = _resolve(args.compare)
        with open(compare_path, "r", encoding="utf-8") as handle:
            before = json.load(handle)
        diff = compare_snapshots(before, records)
        total = sum(len(values) for values in diff.values())
        if total == 0:
            print("Protected tree unchanged: no added, removed or modified files.")
            return 0
        print("PROTECTED TREE CHANGED:")
        for label, values in diff.items():
            for value in values:
                print(f"  {label}: {value}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
