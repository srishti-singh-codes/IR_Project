"""Merge per-chunk trajectory files back into one file per run and compute the table metrics.

    uv run python scripts/aggregate_chunks.py                 # everything under results/chunks/
    uv run python scripts/aggregate_chunks.py --delta 1.0     # faithful/lucky threshold

Input  : results/chunks/<chunk>/<run>.jsonl   where <run> = <retriever>_<history_mode>[_norepeat][_<tag>]
         results/machines/<machine>/chunks/<overlap chunk>/<run>.jsonl  other machines' overlap runs (agreement only)
Output : results/aggregated/<dataset>_<split>_<run>.jsonl.gz     merged trajectories (one source of truth, committed)
         results/aggregated/<dataset>_<split>_<run>.metrics.json  EM / F1 / Rec / Uns / turns + coverage + provenance
         results/aggregated/TABLE1a.md                            one row per run, plus coverage and agreement reports

Coverage: every question of the split must appear exactly once across the disjoint chunks; missing chunks/questions
are listed. Overlap chunks are not merged; when two machines ran the same overlap slice their EM / recall agreement is
reported (Table 4's cross-machine line).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from earned_retrieval.eval.metrics import label_trajectory  # noqa: E402
from earned_retrieval.paths import CHUNKS, DATA, RESULTS, read_json, read_jsonl, write_json  # noqa: E402


def summarize_rows(recs, delta):
    rows = [label_trajectory(r, delta) for r in recs]
    n = len(rows)
    if not n:
        return {"n": 0}
    mean = lambda k: sum(r[k] for r in rows) / n  # noqa: E731
    out = {"n": n, "EM": mean("em"), "F1": mean("f1"), "Rec": mean("recall_traj"),
           "Rec_turn": sum(x for r in rows for x in r["recall_turns"]) / max(1, sum(len(r["recall_turns"]) for r in rows)),
           "Uns": mean("unsupported"), "turns": mean("n_search"), "has_answer": mean("has_answer")}
    n_correct = sum(r["em"] for r in rows)
    out["lucky_share_of_correct"] = (sum(r["label"] == "lucky" for r in rows) / n_correct) if n_correct else 0.0
    out["Full"] = mean_of([float(r["recall_traj"] >= 1.0) for r in rows])
    # 95 % half-widths (normal approximation; EM and Full are binomial, Rec uses the sample SD), per cell.
    out["EM_ci95"] = half_width([r["em"] for r in rows])
    out["Full_ci95"] = half_width([float(r["recall_traj"] >= 1.0) for r in rows])
    out["Rec_ci95"] = half_width([r["recall_traj"] for r in rows])
    # wall-clock seconds per trajectory, per machine (engine and batching are fixed per table; machines differ)
    secs = defaultdict(list)
    for r in recs:
        if isinstance(r.get("secs"), (int, float)):
            secs[r.get("machine", "?")].append(float(r["secs"]))
    out["secs_per_trajectory"] = {m: round(sum(v) / len(v), 1) for m, v in sorted(secs.items()) if v}
    return out


def mean_of(xs):
    return sum(xs) / len(xs) if xs else 0.0


def half_width(xs):
    """1.96 × standard error of the mean (sample SD; equals the binomial formula for 0/1 data)."""
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return 1.96 * (var / n) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--chunks-root", default=str(RESULTS / "chunks"))
    ap.add_argument("--out", default=str(RESULTS / "aggregated"))
    a = ap.parse_args()
    root, out = Path(a.chunks_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    chunks = {p.stem: read_json(p) for p in CHUNKS.glob("*.json")}
    runs = defaultdict(list)      # (dataset, split, run) -> [(chunk, rec)]
    overlaps = defaultdict(list)  # (dataset, split, run) -> [(chunk, rec)]
    for f in sorted(root.glob("*/*.jsonl")):
        chunk = f.parent.name
        if chunk not in chunks:
            print(f"[skip] {f}: unknown chunk {chunk!r} (not in {CHUNKS})")
            continue
        c = chunks[chunk]
        key = (c["dataset"], c["split"], f.stem)
        target = overlaps if c["kind"] == "overlap" else runs
        for rec in read_jsonl(f):
            target[key].append((chunk, rec))
    # Other machines' copies of the overlap slices (scripts/pull_laptop_results.sh keeps them out of results/chunks/
    # because every machine runs them under the same chunk name); they only feed the agreement table.
    for f in sorted((RESULTS / "machines").glob("*/chunks/*/*.jsonl")):
        chunk = f.parent.name
        if chunk in chunks and chunks[chunk]["kind"] == "overlap":
            c = chunks[chunk]
            for rec in read_jsonl(f):
                overlaps[(c["dataset"], c["split"], f.stem)].append((chunk, rec))

    lines = ["# Aggregated chunk results", "",
             "| dataset | split | run | n / expected | EM ±95% | F1 | Rec. ±95% | Full | Uns.↓ | turns | lucky/correct | s/q per machine | machines |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    problems = []
    for (ds, split, run), items in sorted(runs.items()):
        expected = [e["id"] for e in read_jsonl(DATA / ds / f"{split}.jsonl")]
        by_qid = {}
        for chunk, rec in items:
            if rec["qid"] in by_qid:
                prev = by_qid[rec["qid"]]
                if prev[1].get("answer") != rec.get("answer"):
                    problems.append(f"{ds}/{split}/{run}: qid {rec['qid']} in {prev[0]} and {chunk} with different answers")
                continue
            by_qid[rec["qid"]] = (chunk, rec)
        recs = [by_qid[q][1] for q in expected if q in by_qid]
        missing = [q for q in expected if q not in by_qid]
        # which chunk is each missing question in?
        qid2chunk = {q: n for n, c in chunks.items() if c["dataset"] == ds and c["split"] == split and c["kind"] == "chunk"
                     for q in c["qids"]}
        miss_by_chunk = defaultdict(int)
        for q in missing:
            miss_by_chunk[qid2chunk.get(q, "?")] += 1
        m = summarize_rows(recs, a.delta)
        machines = sorted({r.get("machine", "?") for r in recs})
        configs = sorted({f"{r.get('machine', '?')}/{r.get('engine', '?')}@{r.get('commit', '?')}" for r in recs})
        m.update({"dataset": ds, "split": split, "run": run, "expected": len(expected), "missing": len(missing),
                  "missing_by_chunk": dict(miss_by_chunk), "chunks_present": sorted({c for c, _ in items}),
                  "machines": machines, "configs": configs, "delta": a.delta})
        stem = out / f"{ds}_{split}_{run}"
        with gzip.open(f"{stem}.jsonl.gz", "wt", encoding="utf-8") as g:
            for r in recs:
                g.write(json.dumps(r, ensure_ascii=False) + "\n")
        write_json(f"{stem}.metrics.json", m)
        spq = ", ".join(f"{k.split('.')[0]} {v:.1f}" for k, v in m["secs_per_trajectory"].items()) or "–"
        lines.append(f"| {ds} | {split} | {run} | {m['n']} / {len(expected)} | {m['EM']:.3f} ± {m['EM_ci95']:.3f} | "
                     f"{m['F1']:.3f} | {m['Rec']:.3f} ± {m['Rec_ci95']:.3f} | {m['Full']:.3f} | {m['Uns']:.3f} | "
                     f"{m['turns']:.2f} | {m['lucky_share_of_correct']:.3f} | {spq} | {len(machines)} |")
        if missing:
            problems.append(f"{ds}/{split}/{run}: {len(missing)} questions missing: " +
                            ", ".join(f"{c}: {k}" for c, k in sorted(miss_by_chunk.items())))

    if overlaps:
        lines += ["", "## Overlap slices (cross-machine agreement)", "",
                  "| dataset | run | machines | questions run by ≥2 machines | EM per machine | Rec. per machine | EM agreement | Rec agreement | mean |EM Δ| |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for (ds, split, run), items in sorted(overlaps.items()):
            per_q = defaultdict(dict)
            for chunk, rec in items:
                per_q[rec["qid"]][rec.get("machine", "?")] = label_trajectory(rec, a.delta)
            multi = {q: v for q, v in per_q.items() if len(v) >= 2}
            machines = sorted({m for v in per_q.values() for m in v})
            if not multi:
                lines.append(f"| {ds} | {run} | {', '.join(machines)} | 0 | – | – | – | – | – |")
                continue
            em_agree = sum(len({r['em'] for r in v.values()}) == 1 for v in multi.values()) / len(multi)
            rec_agree = sum(len({round(r['recall_traj'], 6) for r in v.values()}) == 1 for v in multi.values()) / len(multi)
            em_delta = sum(max(r['em'] for r in v.values()) - min(r['em'] for r in v.values()) for v in multi.values()) / len(multi)
            # per-machine means over the questions every machine ran (same questions → the paired comparison)
            em_pm = " / ".join(f"{mean_of([v[mc]['em'] for v in multi.values() if mc in v]):.2f}" for mc in machines)
            rec_pm = " / ".join(f"{mean_of([v[mc]['recall_traj'] for v in multi.values() if mc in v]):.3f}" for mc in machines)
            lines.append(f"| {ds} | {run} | {', '.join(machines)} | {len(multi)} | {em_pm} | {rec_pm} | "
                         f"{em_agree:.3f} | {rec_agree:.3f} | {em_delta:.3f} |")

    if problems:
        lines += ["", "## Problems", ""] + [f"- {p}" for p in problems]
    (out / "TABLE1a.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
