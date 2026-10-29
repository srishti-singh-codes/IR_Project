"""E3: replay logged test trajectories through the frozen retriever under the Table 1(c) input conditions.

For each trajectory and search turn t we rebuild the retriever input from the logged history
  s_t = (r_1..t, q_1..t-1, D_1..t-1)   and the current sub-query q_t,
retrieve top-k from the shared corpus, and measure gold recall@k per turn / per trajectory and the *new-gold*
rate (share of turns that retrieve a gold passage not already read).  The agent is never re-run.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from ..paths import DATA, INDEX
from ..retrieval.index import BM25Index, DenseIndex, load_corpus

ROOT = Path(__file__).resolve().parents[3]
CONDITIONS = ("subquery", "past_queries", "reasoning", "attention", "attention_penalty", "shuffled_attention", "oracle")


def load_trajs(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def load_attention(path: Path | None) -> dict[tuple[str, int], dict]:
    out = {}
    if not path or not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            for ti, t in enumerate(rec.get("turns") or rec.get("per_turn") or []):
                if t:
                    out[(rec["qid"], t.get("t", ti))] = t
    return out


def _title(doc: dict) -> str:
    return doc["contents"].split("\n")[0].strip('"')


class Replayer:
    def __init__(self, retriever: str, corpus_path: Path, index_dir: Path, topk: int = 3):
        self.retriever, self.topk = retriever, topk
        corpus = load_corpus(corpus_path)
        self.by_id = {d["id"]: d for d in corpus}
        if retriever == "bm25":
            self.index = BM25Index(corpus, index_dir)
        else:
            from ..retrieval.encoders import DenseEncoder
            self.index = DenseIndex(corpus, DenseEncoder(retriever), index_dir)

    def search(self, text: str, question: str | None, exclude: set[str] | None = None) -> set[str]:
        if hasattr(self.index, "encoder") and self.index.encoder.name == "agentic-r":
            text = self.index.encoder.format_query(text, question=question)
        hits = self.index.search([text], topk=self.topk, exclude=[exclude or set()])[0]
        return {h["document"]["id"] for h in hits}

    # ----- history items available at turn t -------------------------------------------------
    def history_items(self, rec: dict, t: int) -> list[tuple[str, str]]:
        items = []
        for j in range(t):
            u = rec["turns"][j]
            if u.get("reasoning"):
                items.append(("reasoning", u["reasoning"]))
            if u.get("sub_query"):
                items.append(("sub_query", u["sub_query"]))
            for pid in u.get("retrieved_ids", []):
                if pid in self.by_id:
                    items.append(("passage_title", _title(self.by_id[pid])))
        return items

    def build_input(self, cond: str, rec: dict, t: int, att: dict | None, rng: random.Random,
                    n_tokens: int = 32) -> tuple[str, set[str] | None]:
        turn = rec["turns"][t]
        q = turn.get("retrieval_query") or turn["sub_query"]
        read = {pid for u in rec["turns"][:t] for pid in u.get("retrieved_ids", [])}
        if cond == "subquery":
            return q, None
        if cond == "past_queries":
            prev = [u["sub_query"] for u in rec["turns"][:t] if u.get("sub_query")]
            return " ".join(prev + [q]), None
        if cond == "reasoning":
            return f"{turn.get('reasoning', '')} {q}".strip(), None
        if cond in ("attention", "attention_penalty", "shuffled_attention"):
            hist_text = " ".join(x for _, x in self.history_items(rec, t))
            toks = hist_text.split()
            if not toks:
                return q, (read if cond == "attention_penalty" else None)
            if cond == "shuffled_attention" or not att:
                keep = rng.sample(range(len(toks)), min(n_tokens, len(toks)))
            else:
                top = att.get("phi_top_tokens") or []
                if top and isinstance(top[0], (list, tuple)):      # [(token, score), ...]
                    top = [x[0] for x in top]
                top = [str(x) for x in top][:n_tokens]
                topset = {re.sub(r"\W+", "", x.lower()) for x in top}
                keep = [i for i, w in enumerate(toks) if re.sub(r"\W+", "", w.lower()) in topset][:n_tokens]
                if not keep:
                    keep = rng.sample(range(len(toks)), min(n_tokens, len(toks)))
            sel = " ".join(toks[i] for i in sorted(keep))
            return f"{sel} {q}", (read if cond == "attention_penalty" else None)
        raise ValueError(cond)

    def oracle(self, rec: dict, t: int, gold: set[str], question: str) -> tuple[set[str], int]:
        """Greedy HAConvDR-style selection: append a history item only if gold recall@k of this turn goes up."""
        turn = rec["turns"][t]
        text = turn.get("retrieval_query") or turn["sub_query"]
        best = self.search(text, question)
        best_rec, kept = len(best & gold), 0
        for _, item in self.history_items(rec, t):
            cand = f"{item} {text}"
            ids = self.search(cand, question)
            if len(ids & gold) > best_rec:
                text, best, best_rec, kept = cand, ids, len(ids & gold), kept + 1
        return best, kept

    # ----- main loop ---------------------------------------------------------------------------
    def run(self, trajs: list[dict], conds: list[str], attention: dict, seed: int = 0) -> dict:
        rng = random.Random(seed)
        res = {c: {"turn": [], "traj": [], "new_gold": [], "kept": []} for c in conds}
        for rec in trajs:
            gold = set(rec.get("gold_ids") or [])
            if not gold:
                continue
            for c in conds:
                seen, read = set(), set()
                for t, turn in enumerate(rec["turns"]):
                    if not turn.get("sub_query"):
                        continue
                    if c == "oracle":
                        ids, kept = self.oracle(rec, t, gold, rec["question"])
                        res[c]["kept"].append(kept)
                    else:
                        text, excl = self.build_input(c, rec, t, attention.get((rec["qid"], t)), rng)
                        ids = self.search(text, rec["question"], excl)
                    res[c]["turn"].append(len(ids & gold) / len(gold))
                    res[c]["new_gold"].append(float(bool((ids & gold) - read)))
                    seen |= ids
                    read |= set(turn.get("retrieved_ids", []))
                res[c]["traj"].append(len(seen & gold) / len(gold))
        out = {}
        for c, r in res.items():
            out[c] = {"recall_turn": float(np.mean(r["turn"])) if r["turn"] else 0.0,
                      "recall_traj": float(np.mean(r["traj"])) if r["traj"] else 0.0,
                      "new_gold_rate": float(np.mean(r["new_gold"])) if r["new_gold"] else 0.0,
                      "n_turns": len(r["turn"]), "n_traj": len(r["traj"])}
            if r["kept"]:
                out[c]["oracle_items_kept_per_turn"] = float(np.mean(r["kept"]))
        return out


def to_markdown(res: dict, retriever: str) -> str:
    lines = [f"| Retriever input ({retriever}) | Rec.@k turn | Rec.@k traj | new-gold rate | n turns |",
             "|---|---|---|---|---|"]
    for c, m in res.items():
        lines.append(f"| {c} | {m['recall_turn']:.3f} | {m['recall_traj']:.3f} | {m['new_gold_rate']:.3f} | {m['n_turns']} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True, help="trajectory jsonl to replay")
    ap.add_argument("--retriever", default="e5")
    ap.add_argument("--conds", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--attention", default=None, help="attention jsonl (phi_top_tokens); attention conds are skipped without it")
    ap.add_argument("--corpus", default=str(DATA / "union" / "corpus.jsonl"))
    ap.add_argument("--index-dir", default=str(INDEX / "union"))
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default=None, help="name used in the output file (default: from --test stem)")
    ap.add_argument("--out-dir", default=str(ROOT / "results/ours/history"))
    a = ap.parse_args(argv)
    trajs = load_trajs(Path(a.test))
    if a.limit:
        trajs = trajs[:a.limit]
    att = load_attention(Path(a.attention) if a.attention else None)
    conds = list(a.conds)
    if not att:
        skipped = [c for c in conds if c in ("attention", "attention_penalty")]
        if skipped:
            print(f"[replay] no attention file: skipping {skipped}")
        conds = [c for c in conds if c not in ("attention", "attention_penalty")]
    rp = Replayer(a.retriever, Path(a.corpus), Path(a.index_dir), a.topk)
    res = rp.run(trajs, conds, att, a.seed)
    name = a.dataset or Path(a.test).stem
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_{a.retriever}.metrics.json").write_text(json.dumps(
        {"test": a.test, "retriever": a.retriever, "topk": a.topk, "n_traj": len(trajs), "results": res}, indent=2),
        encoding="utf-8")
    md = to_markdown(res, a.retriever)
    (out / f"{name}_{a.retriever}.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return res


if __name__ == "__main__":
    main()
