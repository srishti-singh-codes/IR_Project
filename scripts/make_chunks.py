"""Split each dataset's train and test questions into named, disjoint chunks so team members can run different
questions and the results can be merged later (IDEAS.md, 29 Oct: split by question, not by retriever).

    uv run python scripts/make_chunks.py            # first build: K=4 chunks per split + a 50-question test overlap
    uv run python scripts/make_chunks.py --extend   # after the data was enlarged: new chunks for the questions that no
                                                    # existing chunk covers; existing chunk files (and their results)
                                                    # are untouched. New names: <dataset>-<split>-ext-c01of12-<hash>
    uv run python scripts/make_chunks.py --k 5 --seed 1 --overlap 0 --force   # start over (deletes nothing, overwrites)

Writes downloadable_files/chunks/<name>.json and chunks/CHUNKS.md (owner column preserved on --extend). Names:
    hotpotqa-test-c1of4-3f9a2c        chunk 1 of 4 of the first (500-question) build; suffix = hash of its question ids
    hotpotqa-test-ext-c03of12-8b1d04  3rd of the 12 extension chunks added when the test split grew to 2,000
    hotpotqa-test-overlap50-8b1d04    the shared slice everyone also runs (cross-machine agreement, Table 4)
`er rollout --chunk <name>` runs exactly those questions into results/chunks/<name>/; scripts/aggregate_chunks.py merges.
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from earned_retrieval.paths import CHUNKS, DATA, read_json, read_jsonl, write_json  # noqa: E402

EXT_SIZE = {"test": 125, "train": 350}


def _name(dataset, split, label, qids):
    h = hashlib.sha1(",".join(qids).encode("utf-8")).hexdigest()[:6]
    return f"{dataset}-{split}-{label}-{h}"


def _owners():
    out = {}
    claim = CHUNKS / "CHUNKS.md"
    if claim.exists():
        for line in claim.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\| `([^`]+)` \|.*\| ([^|]*)\|$", line)
            if m:
                out[m.group(1)] = m.group(2).strip()
    return out


def _write_claim_sheet(a, chunks: dict, owners: dict):
    def key(c):
        return (c["dataset"], c["split"], c["kind"] != "chunk", c.get("batch", 0), c.get("index", 0))
    rows = []
    for c in sorted(chunks.values(), key=key):
        role = {"chunk": "disjoint part; everyone takes one", "overlap": "shared slice, run by everyone (agreement check)"}[c["kind"]]
        if c.get("batch", 0):
            role = f"extension batch {c['batch']}: " + role
        rows.append(f"| `{c['name']}` | {c['dataset']} | {c['split']} | {c['n']} | {role} | {owners.get(c['name'], '')} |")
    md = ["# Question chunks", "",
          f"Seeded random split (seed {a.seed}) of each split into disjoint chunks, plus a shared overlap slice per test "
          "split. Extension batches cover the questions added when the data was enlarged. Claim a chunk by writing your "
          "name in the last column (and commit).", "",
          "| chunk | dataset | split | n | role | owner |", "|---|---|---|---|---|---|", *rows, "",
          "Run: `bash scripts/run_chunk.sh <chunk> [<chunk> …]` or `OWNER=<name> bash scripts/run_chunk.sh` "
          "(dataset and split come from the chunk). Merge: `uv run python scripts/aggregate_chunks.py`."]
    (CHUNKS / "CHUNKS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overlap", type=int, default=50, help="size of the shared test slice (0 = none)")
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "musique"])
    ap.add_argument("--splits", nargs="+", default=["test", "train"])
    ap.add_argument("--extend", action="store_true", help="add chunks for questions not covered by existing chunk files")
    ap.add_argument("--force", action="store_true", help="overwrite existing chunk files")
    a = ap.parse_args()

    CHUNKS.mkdir(parents=True, exist_ok=True)
    existing = {p.stem: read_json(p) for p in CHUNKS.glob("*.json")}
    owners = _owners()
    if existing and not (a.extend or a.force):
        sys.exit(f"{CHUNKS} already has chunk files; use --extend (new questions) or --force (start over)")
    chunks = dict(existing) if a.extend else {}
    for ds in a.datasets:
        for split in a.splits:
            qids = [e["id"] for e in read_jsonl(DATA / ds / f"{split}.jsonl")]
            if a.extend:
                covered = {q for c in existing.values() if c["dataset"] == ds and c["split"] == split and c["kind"] == "chunk"
                           for q in c["qids"]}
                stale = covered - set(qids)
                if stale:
                    sys.exit(f"{ds}/{split}: {len(stale)} ids in existing chunks are not in the split (different build/seed?)")
                new = [q for q in qids if q not in covered]
                if not new:
                    print(f"[{ds}/{split}] nothing to extend"); continue
                batch = 1 + max((c.get("batch", 0) for c in existing.values() if c["dataset"] == ds and c["split"] == split), default=0)
                rng = random.Random(f"{a.seed}:{ds}:{split}:ext{batch}")
                rng.shuffle(new)
                size = EXT_SIZE[split]
                k = -(-len(new) // size)
                for i in range(k):
                    part = new[i * size:(i + 1) * size]
                    name = _name(ds, split, f"ext-c{i + 1:02d}of{k:02d}", part)
                    c = {"name": name, "dataset": ds, "split": split, "kind": "chunk", "index": i + 1, "k": k, "batch": batch,
                         "seed": a.seed, "n": len(part), "qids": part}
                    write_json(CHUNKS / f"{name}.json", c); chunks[name] = c
                print(f"[{ds}/{split}] +{len(new)} questions → {k} extension chunks of ≤{size}")
                continue
            rng = random.Random(f"{a.seed}:{ds}:{split}")
            order = qids[:]
            rng.shuffle(order)
            base, extra = divmod(len(order), a.k)
            start = 0
            for i in range(a.k):
                n = base + (1 if i < extra else 0)
                part = order[start:start + n]; start += n
                name = _name(ds, split, f"c{i + 1}of{a.k}", part)
                c = {"name": name, "dataset": ds, "split": split, "kind": "chunk", "index": i + 1, "k": a.k,
                     "seed": a.seed, "n": len(part), "qids": part}
                write_json(CHUNKS / f"{name}.json", c); chunks[name] = c
            if a.overlap and split == "test":
                ov = order[:a.overlap]
                name = _name(ds, split, f"overlap{a.overlap}", ov)
                c = {"name": name, "dataset": ds, "split": split, "kind": "overlap", "seed": a.seed, "n": len(ov), "qids": ov}
                write_json(CHUNKS / f"{name}.json", c); chunks[name] = c
    _write_claim_sheet(a, chunks, owners)


if __name__ == "__main__":
    main()
