"""Compare trajectory files produced by different engines (or machines) on the same questions.

    uv run python scripts/bench/engine_agreement.py results/bench/agree_transformers.jsonl results/bench/agree_openai_x8.jsonl ...

The first file is the reference. For every other file, over the questions present in both: EM / recall of each,
answer-identical rate, first-sub-query-identical rate, all-sub-queries-identical rate, same-number-of-turns rate,
and seconds per question. Prints a Markdown table (paste into docs/SPEED_ON_MAC.md / Table 5).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from earned_retrieval.eval.metrics import label_trajectory  # noqa: E402
from earned_retrieval.paths import read_jsonl  # noqa: E402


def load(path):
    recs = {r["qid"]: r for r in read_jsonl(path)}
    for r in recs.values():
        r["_lab"] = label_trajectory(r, 1.0)
        r["_queries"] = [t["sub_query"] for t in r["turns"] if t.get("sub_query")]
    return recs


def norm(s):
    return " ".join((s or "").split()).lower()


def main(paths):
    ref_path, others = paths[0], paths[1:]
    ref = load(ref_path)
    def label(p, recs):
        r0 = next(iter(recs.values()))
        eng = r0.get("engine", "?")
        w = r0.get("workers", 1)
        return f"{eng}{' x' + str(w) if w and w > 1 else ''} ({Path(p).stem})"
    rows = ["| run | n | EM | Rec. | s/q | answer = ref | first query = ref | all queries = ref | same #turns |",
            "|---|---|---|---|---|---|---|---|---|"]
    def stats(recs, qids):
        n = len(qids)
        em = sum(recs[q]["_lab"]["em"] for q in qids) / n
        rc = sum(recs[q]["_lab"]["recall_traj"] for q in qids) / n
        sq = sum(recs[q].get("secs", 0) for q in qids) / n
        return em, rc, sq
    qids = sorted(ref)
    em, rc, sq = stats(ref, qids)
    rows.append(f"| {label(ref_path, ref)} (reference) | {len(qids)} | {em:.3f} | {rc:.3f} | {sq:.1f} | — | — | — | — |")
    for p in others:
        o = load(p)
        common = sorted(set(ref) & set(o))
        if not common:
            rows.append(f"| {label(p, o)} | 0 | – | – | – | no common questions | | | |")
            continue
        em, rc, sq = stats(o, common)
        n = len(common)
        ans = sum(norm(o[q]["answer"]) == norm(ref[q]["answer"]) for q in common) / n
        both_q = [q for q in common if ref[q]["_queries"] and o[q]["_queries"]]
        first = sum(norm(o[q]["_queries"][0]) == norm(ref[q]["_queries"][0]) for q in both_q) / max(1, len(both_q))
        allq = sum([norm(x) for x in o[q]["_queries"]] == [norm(x) for x in ref[q]["_queries"]] for q in common) / n
        turns = sum(len(o[q]["_queries"]) == len(ref[q]["_queries"]) for q in common) / n
        rows.append(f"| {label(p, o)} | {n} | {em:.3f} | {rc:.3f} | {sq:.1f} | {ans:.2f} | {first:.2f} | {allq:.2f} | {turns:.2f} |")
    print("\n".join(rows))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1:])
