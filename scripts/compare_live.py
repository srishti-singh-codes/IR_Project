"""Compare live-rollout runs against a baseline run on the same questions (paired bootstrap over questions).

    uv run python scripts/compare_live.py                               # every test run of both datasets vs e5_subquery
    uv run python scripts/compare_live.py --baseline e5_subquery --runs e5_Qq e5_Qq_reasoning

Input : results/aggregated/<dataset>_<split>_<run>.jsonl.gz   (written by scripts/aggregate_chunks.py)
Output: results/aggregated/TABLE_E4.md and TABLE_E4.json (or --out <name>.md and <name>.json): EM, F1, Rec., Full, lucky/correct, turns per run, and
        the paired difference to the baseline with a 95 % interval (2,000 resamples of the questions both runs have).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from earned_retrieval.eval.metrics import label_trajectory  # noqa: E402

AGG = ROOT / "results" / "aggregated"
KEYS = ("em", "f1", "rec", "full", "turns")


def load(path: Path, delta: float) -> dict[str, dict]:
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                l = label_trajectory(r, delta)
                out[r["qid"]] = {"em": l["em"], "f1": l["f1"], "rec": l["recall_traj"], "full": float(l["recall_traj"] >= delta),
                                 "turns": float(l["n_search"]), "lucky": float(l["label"] == "lucky")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "musique"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--baseline", default="e5_subquery")
    ap.add_argument("--runs", nargs="*", default=None, help="run names (default: every aggregated run of the split)")
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=str(AGG / "TABLE_E4.md"))
    a = ap.parse_args()
    f = lambda v, lo, hi: f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"  # noqa: E731
    lines, res = [], {}
    for d in a.datasets:
        base_path = AGG / f"{d}_{a.split}_{a.baseline}.jsonl.gz"
        if not base_path.exists():
            print(f"[compare] missing {base_path}; run scripts/aggregate_chunks.py first")
            continue
        base = load(base_path, a.delta)
        runs = a.runs or sorted(p.name[len(f"{d}_{a.split}_"):-len(".jsonl.gz")] for p in AGG.glob(f"{d}_{a.split}_*.jsonl.gz"))
        lines += [f"### {d} ({a.split}) — live runs against `{a.baseline}`", "",
                  "| run | n (paired) | EM | Δ EM | F1 | Δ F1 | Rec. | Δ Rec. | Full | Δ Full | lucky/correct | turns |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for run in [a.baseline] + [r for r in runs if r != a.baseline]:
            p = AGG / f"{d}_{a.split}_{run}.jsonl.gz"
            if not p.exists():
                print(f"[compare] missing {p}")
                continue
            cur = load(p, a.delta)
            qids = sorted(set(cur) & set(base))
            A = {k: np.array([base[q][k] for q in qids]) for k in KEYS}
            B = {k: np.array([cur[q][k] for q in qids]) for k in KEYS}
            idx = np.random.default_rng(0).integers(0, len(qids), size=(a.n_boot, len(qids)))
            diff = {k: (float((B[k] - A[k]).mean()), *np.percentile((B[k] - A[k])[idx].mean(1), [2.5, 97.5]).tolist()) for k in KEYS}
            correct = sum(v["em"] for v in cur.values())
            lucky = sum(v["lucky"] for v in cur.values()) / correct if correct else float("nan")
            res[f"{d}/{run}"] = {"n": len(cur), "n_paired": len(qids), "mean": {k: float(B[k].mean()) for k in KEYS},
                                 "lucky_over_correct": lucky, "diff_vs_baseline": {k: {"value": v[0], "ci95": [v[1], v[2]]} for k, v in diff.items()}}
            d_ = (lambda k: "—") if run == a.baseline else (lambda k: f(*diff[k]))
            lines.append(f"| {run} | {len(qids)} | {B['em'].mean():.3f} | {d_('em')} | {B['f1'].mean():.3f} | {d_('f1')} | {B['rec'].mean():.3f} | "
                         f"{d_('rec')} | {B['full'].mean():.3f} | {d_('full')} | {lucky:.3f} | {B['turns'].mean():.2f} |")
        lines.append("")
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=2), encoding="utf-8")   # same name as the table
    print("\n".join(lines))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
