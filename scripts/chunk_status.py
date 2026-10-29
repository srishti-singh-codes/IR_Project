"""Where every chunk stands: done / total per chunk x retriever, running EM and recall, who ran it, last update.

    uv run python scripts/chunk_status.py            # all chunks that have any results
    uv run python scripts/chunk_status.py --all      # also chunks with no results yet
    uv run python scripts/chunk_status.py --watch 60 # refresh every 60 s (Ctrl-C to stop)
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from earned_retrieval.eval.metrics import label_trajectory  # noqa: E402
from earned_retrieval.paths import CHUNKS, RESULTS, read_json, read_jsonl  # noqa: E402


def status(show_all: bool) -> str:
    chunks = {p.stem: read_json(p) for p in sorted(CHUNKS.glob("*.json"))}
    owners = {}
    claim = CHUNKS / "CHUNKS.md"
    if claim.exists():
        for line in claim.read_text(encoding="utf-8").splitlines():
            if line.startswith("| `"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                owners[cells[0].strip("`")] = cells[-1]
    rows = ["| chunk | owner | run | done / total | EM | Rec. | s/q | engine | machine | last update |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for name, c in chunks.items():
        d = RESULTS / "chunks" / name
        files = sorted(d.glob("*.jsonl")) if d.exists() else []
        if not files and not show_all:
            continue
        if not files:
            rows.append(f"| `{name}` | {owners.get(name, '')} | – | 0 / {c['n']} | | | | | | |")
            continue
        for f in files:
            recs = read_jsonl(f)
            if not recs:
                continue
            labs = [label_trajectory(r) for r in recs]
            n = len(recs)
            em = sum(l["em"] for l in labs) / n
            rc = sum(l["recall_traj"] for l in labs) / n
            sq = sum(r.get("secs", 0) for r in recs) / n
            eng = recs[-1].get("engine", "?") + (f" x{recs[-1]['workers']}" if recs[-1].get("workers", 1) > 1 else "")
            mach = ", ".join(sorted({r.get("machine", "?").split(".")[0] for r in recs}))
            upd = datetime.fromtimestamp(f.stat().st_mtime).strftime("%d %b %H:%M")
            flag = "✓" if n >= c["n"] else ""
            rows.append(f"| `{name}` | {owners.get(name, '')} | {f.stem} | {n} / {c['n']} {flag} | {em:.3f} | {rc:.3f} | "
                        f"{sq:.1f} | {eng} | {mach} | {upd} |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--watch", type=int, default=0, help="seconds between refreshes")
    a = ap.parse_args()
    while True:
        out = status(a.all)
        if a.watch:
            print("\033[2J\033[H", end="")
        print(out)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
