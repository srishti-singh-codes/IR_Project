"""Split each dataset's train and test questions into K named, disjoint chunks so team members can run different
questions and the results can be merged later (IDEAS.md, 29 Oct: split by question, not by retriever).

    uv run python scripts/make_chunks.py            # K=4, seed 0, plus a 50-question overlap slice per test split
    uv run python scripts/make_chunks.py --k 5 --seed 1 --overlap 0

Writes downloadable_files/chunks/<name>.json and chunks/CHUNKS.md. Names are unique and self-describing:
    hotpotqa-test-c1of4-3f9a2c        chunk 1 of 4 of the HotpotQA test split (suffix = hash of its question ids)
    hotpotqa-test-overlap50-8b1d04    the shared slice everyone also runs (cross-machine agreement, Table 4)
The chunk files are committed to git; `er rollout --chunk <name>` runs exactly those questions and writes to
results/chunks/<name>/. scripts/aggregate_chunks.py merges the chunk results back into one file per run.
"""
from __future__ import annotations

import argparse
import hashlib
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from earned_retrieval.paths import CHUNKS, DATA, read_jsonl, write_json  # noqa: E402


def _name(dataset, split, label, qids):
    h = hashlib.sha1(",".join(qids).encode("utf-8")).hexdigest()[:6]
    return f"{dataset}-{split}-{label}-{h}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overlap", type=int, default=50, help="size of the shared test slice (0 = none)")
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "musique"])
    ap.add_argument("--splits", nargs="+", default=["test", "train"])
    ap.add_argument("--force", action="store_true", help="overwrite existing chunk files")
    a = ap.parse_args()

    if CHUNKS.exists() and any(CHUNKS.glob("*.json")) and not a.force:
        sys.exit(f"{CHUNKS} already has chunk files; they are shared across the team, so re-making them needs --force")
    CHUNKS.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in a.datasets:
        for split in a.splits:
            qids = [e["id"] for e in read_jsonl(DATA / ds / f"{split}.jsonl")]
            rng = random.Random(f"{a.seed}:{ds}:{split}")
            order = qids[:]
            rng.shuffle(order)
            # K near-equal chunks (first len % K chunks get one extra question)
            base, extra = divmod(len(order), a.k)
            start = 0
            for i in range(a.k):
                n = base + (1 if i < extra else 0)
                part = order[start:start + n]
                start += n
                name = _name(ds, split, f"c{i + 1}of{a.k}", part)
                write_json(CHUNKS / f"{name}.json", {
                    "name": name, "dataset": ds, "split": split, "kind": "chunk", "index": i + 1, "k": a.k,
                    "seed": a.seed, "n": len(part), "qids": part})
                rows.append((name, ds, split, len(part), "disjoint part; everyone takes one"))
            if a.overlap and split == "test":
                ov = order[:a.overlap]  # first `overlap` of the shuffled order: spans the chunks
                name = _name(ds, split, f"overlap{a.overlap}", ov)
                write_json(CHUNKS / f"{name}.json", {
                    "name": name, "dataset": ds, "split": split, "kind": "overlap", "seed": a.seed, "n": len(ov),
                    "qids": ov})
                rows.append((name, ds, split, len(ov), "shared slice, run by everyone (agreement check)"))
    md = ["# Question chunks", "",
          f"Seeded random split (seed {a.seed}) of each split into {a.k} disjoint chunks, plus a shared overlap slice "
          "per test split. Claim a chunk by writing your name in the last column (and commit).", "",
          "| chunk | dataset | split | n | role | owner |", "|---|---|---|---|---|---|"]
    md += [f"| `{n}` | {d} | {s} | {k} | {r} | |" for n, d, s, k, r in rows]
    md += ["", "Run one: `uv run er rollout --chunk <chunk> --retriever e5` (dataset and split come from the chunk).",
           "Merge: `uv run python scripts/aggregate_chunks.py`."]
    (CHUNKS / "CHUNKS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
