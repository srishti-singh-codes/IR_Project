"""Train and evaluate the residual query adapter under one label condition (E2, Table 1b).

Embeddings are cached: passage embeddings come from downloadable_files/indexes/union/<unique stem>.npy (row order =
corpus.jsonl order); query embeddings are encoded once with the frozen retriever and cached as .npy next to the
label file.  Training is InfoNCE over [positive | listed hard negatives | in-batch passages], temperature 0.05.

  python -m earned_retrieval.adapter.train --cond C2 \
      --train results/baselines/hotpotqa_train_e5_subquery.jsonl --test results/baselines/hotpotqa_test_e5_subquery.jsonl
Outputs results/ours/adapters/<stem>.<cond>_seed<k>.pt and <stem>.<cond>.metrics.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..device import get_device
from ..paths import DATA, INDEX
from ..retrieval.index import DenseIndex, index_stem, load_corpus
from .labels import build_condition, load_attention, load_trajs, size_match
from .model import ResidualAdapter

ROOT = Path(__file__).resolve().parents[3]


# ----------------------------------------------------------------------------- embedding caches
def passage_table(corpus_path: Path, emb_path: Path):
    ids = [d["id"] for d in load_corpus(corpus_path)]
    emb = np.load(emb_path)
    assert emb.shape[0] == len(ids), f"{emb_path}: {emb.shape[0]} rows != {len(ids)} passages"
    return ids, {p: i for i, p in enumerate(ids)}, emb


def query_cache(texts: list[str], cache: Path, retriever: str = "e5") -> dict[str, np.ndarray]:
    texts = sorted(set(texts))
    if cache.exists():
        d = np.load(cache, allow_pickle=True).item()
        if all(t in d for t in texts):
            return d
    else:
        d = {}
    missing = [t for t in texts if t not in d]
    if missing:
        from ..retrieval.encoders import DenseEncoder
        enc = DenseEncoder(retriever)
        embs = enc.encode_queries(missing)
        d.update({t: e for t, e in zip(missing, embs)})
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, d, allow_pickle=True)
    return d


# ----------------------------------------------------------------------------- training
def train_adapter(pairs: list[dict], qcache: dict, pid2row: dict, pemb: np.ndarray, seed: int, rank: int = 16,
                  epochs: int = 20, batch_size: int = 64, lr: float = 1e-3, tau: float = 0.05,
                  max_hard_neg: int = 16, device=None) -> tuple[ResidualAdapter, list[float]]:
    device = device or torch.device("cpu")   # 25K params: CPU is enough and avoids MPS contention
    torch.manual_seed(seed)
    rng = random.Random(seed)
    pairs = [p for p in pairs if p["pos_ids"] and all(i in pid2row for i in p["pos_ids"])]
    P = torch.from_numpy(pemb).float().to(device)
    adapter = ResidualAdapter(P.shape[1], rank).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    for ep in range(epochs):
        rng.shuffle(pairs)
        tot, nb = 0.0, 0
        for b in range(0, len(pairs), batch_size):
            batch = pairs[b:b + batch_size]
            q = torch.stack([torch.from_numpy(qcache[p["query"]]) for p in batch]).float().to(device)
            pos_rows = [pid2row[rng.choice(p["pos_ids"])] for p in batch]
            neg_rows = []
            for p in batch:
                negs = [pid2row[i] for i in p["neg_ids"] if i in pid2row]
                rng.shuffle(negs)
                neg_rows.append(negs[:max_hard_neg])
            cand = sorted(set(pos_rows) | {r for ns in neg_rows for r in ns})
            col = {r: j for j, r in enumerate(cand)}
            C = P[cand]                                                 # [n_cand, d]
            logits = adapter(q) @ C.T / tau                             # [B, n_cand]
            target = torch.tensor([col[r] for r in pos_rows], device=device)
            # mask other positives of the same query (if several gold passages) so they are not penalised
            mask = torch.zeros_like(logits, dtype=torch.bool)
            for i, p in enumerate(batch):
                for pid in p["pos_ids"]:
                    r = pid2row.get(pid)
                    if r is not None and r in col and col[r] != target[i].item():
                        mask[i, col[r]] = True
            logits = logits.masked_fill(mask, float("-inf"))
            loss = F.cross_entropy(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        losses.append(tot / max(1, nb))
    return adapter, losses


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def eval_replay(trajs: list[dict], adapter: ResidualAdapter | None, qcache: dict, index: DenseIndex,
                topk: int = 3) -> dict:
    """Replay every logged sub-query through the (adapted) retriever; gold recall@k per turn / per trajectory."""
    turn_rec, traj_rec, n_turns = [], [], 0
    for r in trajs:
        gold = set(r.get("gold_ids") or [])
        if not gold:
            continue
        seen = set()
        for t in r["turns"]:
            if not t.get("sub_query"):
                continue
            q = torch.from_numpy(qcache[t.get("retrieval_query") or t["sub_query"]]).float()[None]
            if adapter is not None:
                q = adapter(q.to(next(adapter.parameters()).device)).cpu()
            hits = index.search_vectors(q.numpy(), topk=topk)[0]
            ids = {h["document"]["id"] for h in hits}
            turn_rec.append(len(ids & gold) / len(gold))
            seen |= ids
            n_turns += 1
        traj_rec.append(len(seen & gold) / len(gold))
    return {"recall_turn": float(np.mean(turn_rec)) if turn_rec else 0.0,
            "recall_traj": float(np.mean(traj_rec)) if traj_rec else 0.0, "n_traj": len(traj_rec), "n_turns": n_turns}


@torch.no_grad()
def eval_questions(examples: list[dict], adapter, qcache, index: DenseIndex, topk: int = 3) -> dict:
    recs = []
    for e in examples:
        q = torch.from_numpy(qcache[e["question"]]).float()[None]
        if adapter is not None:
            q = adapter(q.to(next(adapter.parameters()).device)).cpu()
        ids = {h["document"]["id"] for h in index.search_vectors(q.numpy(), topk=topk)[0]}
        recs.append(len(ids & set(e["gold_ids"])) / len(e["gold_ids"]))
    return {"recall_question": float(np.mean(recs)) if recs else 0.0, "n": len(recs)}


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cond", required=True, choices=["C1", "C1p", "C2", "C3", "C4"])
    ap.add_argument("--train", required=True, help="train-split trajectory jsonl")
    ap.add_argument("--test", required=True, help="test-split trajectory jsonl (replay evaluation)")
    ap.add_argument("--questions", default=None, help="test.jsonl with raw questions (optional extra eval)")
    ap.add_argument("--attention", default=None, help="attention jsonl for C4")
    ap.add_argument("--retriever", default="e5")
    ap.add_argument("--corpus", default=str(DATA / "union" / "corpus.jsonl"))
    ap.add_argument("--emb", default=None, help="passage embedding .npy (default: the unique-named file under downloadable_files/indexes/union)")
    ap.add_argument("--n-pairs", type=int, default=None, help="size-match: cap pairs (default: no cap for a single cond)")
    ap.add_argument("--match-to", nargs="*", default=None, help="size-match to the min over these conditions")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--drop-weak", action="store_true")
    ap.add_argument("--out-dir", default=str(ROOT / "results/ours/adapters"))
    a = ap.parse_args(argv)

    emb_path = Path(a.emb) if a.emb else \
        INDEX / "union" / (index_stem("union", load_corpus(Path(a.corpus)), a.retriever) + ".npy")
    ids, pid2row, pemb = passage_table(Path(a.corpus), emb_path)
    train_trajs, test_trajs = load_trajs(Path(a.train)), load_trajs(Path(a.test))
    att = load_attention(Path(a.attention)) if a.attention else None

    conds = a.match_to or [a.cond]
    by_cond = {c: build_condition(c, train_trajs, att, a.delta, a.drop_weak) for c in set(conds) | {a.cond}}
    raw = {c: len(v) for c, v in by_cond.items()}
    n_match = a.n_pairs or (min(len(by_cond[c]) for c in conds) if a.match_to else None)
    pairs = size_match({a.cond: by_cond[a.cond]}, n_match, 0)[a.cond] if n_match else by_cond[a.cond]
    if not pairs:
        raise SystemExit(f"no training pairs for {a.cond} (raw sizes {raw})")

    stem = Path(a.train).stem
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    qtexts = [p["query"] for p in pairs] + [t.get("retrieval_query") or t["sub_query"] for r in test_trajs
                                             for t in r["turns"] if t.get("sub_query")]
    questions = [json.loads(l) for l in open(a.questions, encoding="utf-8")] if a.questions else []
    qtexts += [e["question"] for e in questions]
    qcache = query_cache(qtexts, out / f"qcache_{a.retriever}.npy", a.retriever)

    # exact-search index from the cached embeddings (no re-encoding)
    class _Enc:
        name = a.retriever
    index = DenseIndex.__new__(DenseIndex)
    index.corpus, index.ids, index.encoder, index.device = load_corpus(Path(a.corpus)), ids, _Enc(), get_device()
    index.emb = torch.from_numpy(pemb).to(index.device)

    base = eval_replay(test_trajs, None, qcache, index, a.topk)
    if questions:
        base.update(eval_questions(questions, None, qcache, index, a.topk))
    runs = []
    for seed in a.seeds:
        adapter, losses = train_adapter(pairs, qcache, pid2row, pemb, seed, a.rank, a.epochs, a.batch_size, a.lr, a.tau)
        torch.save(adapter.state_dict(), out / f"{stem}.{a.cond}_seed{seed}.pt")
        m = eval_replay(test_trajs, adapter, qcache, index, a.topk)
        if questions:
            m.update(eval_questions(questions, adapter, qcache, index, a.topk))
        m.update({"seed": seed, "loss_first": losses[0], "loss_last": losses[-1]})
        runs.append(m)
        print(f"[{a.cond} seed {seed}] loss {losses[0]:.3f}->{losses[-1]:.3f} "
              f"recall_turn {base['recall_turn']:.3f}->{m['recall_turn']:.3f} recall_traj {base['recall_traj']:.3f}->{m['recall_traj']:.3f}")
    keys = [k for k in runs[0] if k.startswith("recall")]
    summary = {"cond": a.cond, "train": a.train, "test": a.test, "n_pairs": len(pairs), "raw_pairs": raw,
               "n_params": adapter.n_params, "rank": a.rank, "epochs": a.epochs, "baseline": base,
               "runs": runs, "mean": {k: float(np.mean([r[k] for r in runs])) for k in keys},
               "std": {k: float(np.std([r[k] for r in runs])) for k in keys}}
    (out / f"{stem}.{a.cond}.metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("cond", "n_pairs", "baseline", "mean", "std")}, indent=2))
    return summary


if __name__ == "__main__":
    main()
