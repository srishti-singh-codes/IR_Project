"""Build (query, positives, negatives) training pairs from logged trajectories under the label conditions of
proposal Table 1(b).  One pair per search turn; query text = the turn's retrieval query (sub-query).

  C1   correctness-only  : trajectories with EM = 1
  C1'  all trajectories  : no filter (LRAT-style: incorrect trajectories still help)
  C2   faithful-only     : EM = 1 and gold recall >= delta
  C3   + lucky negatives : C2 pairs, plus every passage retrieved by *lucky* trajectories added as hard negatives
  C4   attention labels  : positives = top position-debiased attention passage per turn, negatives = the rest
                           (needs the attention jsonl from earned_retrieval.attention)

Positive / negative definition for C1, C1', C2, C3: within a turn, positives are the retrieved passages that are
gold; negatives are the retrieved non-gold passages.  If a turn retrieved no gold passage we keep the turn and use
all its retrieved passages as positives (the supervision prior work actually has: "this retrieval was part of a
kept trajectory"); such turns are flagged with "weak": true so they can be dropped with --drop-weak.
All conditions are size-matched: after building, each is subsampled to --n-pairs (default: the size of the
smallest condition being built) with a fixed seed.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ..eval.metrics import label_trajectory

CONDITIONS = ("C1", "C1p", "C2", "C3", "C4")


def load_trajs(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def load_attention(path: Path | None) -> dict[tuple[str, int], dict]:
    """(qid, turn_index) -> {"doc_ids": [...], "a": [...], "slots": [...]} ; tolerant to extra fields."""
    out = {}
    if not path:
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            turns = rec.get("turns") or rec.get("per_turn") or []
            for ti, t in enumerate(turns):
                if t and t.get("doc_ids"):
                    out[(rec["qid"], t.get("t", ti))] = t
    return out


def _turn_pairs(rec: dict, drop_weak: bool) -> list[dict]:
    gold = set(rec.get("gold_ids") or [])
    pairs = []
    for ti, t in enumerate(rec["turns"]):
        if not t.get("sub_query") or not t.get("retrieved_ids"):
            continue
        ids = t["retrieved_ids"]
        pos = [i for i in ids if i in gold]
        neg = [i for i in ids if i not in gold]
        weak = not pos
        if weak:
            if drop_weak:
                continue
            pos, neg = list(ids), []
        pairs.append({"qid": rec["qid"], "t": ti, "query": t.get("retrieval_query") or t["sub_query"],
                      "pos_ids": pos, "neg_ids": neg, "weak": weak})
    return pairs


def build_condition(cond: str, trajs: list[dict], attention: dict | None = None, delta: float = 1.0,
                    drop_weak: bool = False) -> list[dict]:
    labelled = [(r, label_trajectory(r, delta)) for r in trajs]
    if cond == "C1":
        keep = [r for r, l in labelled if l["em"] == 1.0]
        return [p for r in keep for p in _turn_pairs(r, drop_weak)]
    if cond == "C1p":
        return [p for r, _ in labelled for p in _turn_pairs(r, drop_weak)]
    if cond == "C2":
        keep = [r for r, l in labelled if l["label"] == "faithful"]
        return [p for r in keep for p in _turn_pairs(r, drop_weak)]
    if cond == "C3":
        faithful = [r for r, l in labelled if l["label"] == "faithful"]
        lucky_ids = sorted({i for r, l in labelled if l["label"] == "lucky"
                            for t in r["turns"] for i in t.get("retrieved_ids", [])})
        pairs = [p for r in faithful for p in _turn_pairs(r, drop_weak)]
        for p in pairs:
            extra = [i for i in lucky_ids if i not in p["pos_ids"] and i not in p["neg_ids"]]
            p["neg_ids"] = p["neg_ids"] + extra
            p["lucky_neg_ids"] = extra
        return pairs
    if cond == "C4":
        if not attention:
            raise FileNotFoundError("C4 needs --attention <jsonl> from earned_retrieval.attention")
        pairs = []
        for r, _ in labelled:
            for ti, t in enumerate(r["turns"]):
                key = (r["qid"], ti)
                if not t.get("sub_query") or key not in attention:
                    continue
                at = attention[key]
                doc_ids, a = at["doc_ids"], at.get("a_norm") or at["a"]
                order = sorted(range(len(doc_ids)), key=lambda i: -a[i])
                pairs.append({"qid": r["qid"], "t": ti, "query": t.get("retrieval_query") or t["sub_query"],
                              "pos_ids": [doc_ids[order[0]]], "neg_ids": [doc_ids[i] for i in order[1:]],
                              "weak": False, "attention": [a[i] for i in order]})
        return pairs
    raise ValueError(cond)


def size_match(pairs_by_cond: dict[str, list[dict]], n_pairs: int | None, seed: int) -> dict[str, list[dict]]:
    n = n_pairs or min(len(v) for v in pairs_by_cond.values() if v)
    out = {}
    for c, pairs in pairs_by_cond.items():
        rng = random.Random(seed)
        pairs = list(pairs)
        rng.shuffle(pairs)
        out[c] = pairs[:n]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="trajectory jsonl (train split rollouts)")
    ap.add_argument("--cond", nargs="+", default=list(CONDITIONS), help="conditions to build")
    ap.add_argument("--attention", default=None, help="attention jsonl (for C4)")
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--n-pairs", type=int, default=None, help="size-match to this many pairs (default: min)")
    ap.add_argument("--no-size-match", action="store_true")
    ap.add_argument("--drop-weak", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/ours/labels")
    a = ap.parse_args(argv)
    trajs = load_trajs(Path(a.train))
    att = load_attention(Path(a.attention)) if a.attention else None
    by_cond = {}
    for c in a.cond:
        try:
            by_cond[c] = build_condition(c, trajs, att, a.delta, a.drop_weak)
        except FileNotFoundError as e:
            print(f"[labels] skip {c}: {e}")
    raw_sizes = {c: len(v) for c, v in by_cond.items()}
    if not a.no_size_match:
        by_cond = size_match(by_cond, a.n_pairs, a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.train).stem
    stats = {"train": a.train, "raw_pairs": raw_sizes, "pairs": {c: len(v) for c, v in by_cond.items()},
             "labels": dict(defaultdict(int))}
    from collections import Counter
    stats["labels"] = dict(Counter(label_trajectory(r, a.delta)["label"] for r in trajs))
    for c, pairs in by_cond.items():
        with open(out / f"{stem}.{c}.jsonl", "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p) + "\n")
    (out / f"{stem}.labels_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    main()
