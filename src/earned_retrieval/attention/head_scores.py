"""Per-head attention scores, for selecting attention heads the way the attention-reranking literature does
(QRHead, Zhang et al., EMNLP 2025, github.com/princeton-pli/QRHead; CoRe heads, Tran et al., arXiv:2510.02219,
github.com/linhhtran/CoRe-Reranking) instead of averaging all heads of a layer.

Both papers score a head by the attention mass that the "query" tokens put on each candidate document,
    s_h(d) = (1 / |T_q|) * sum_{t in T_q} sum_{j in d} A_h[t, j]            (QRHead eq. 2; CoRe eq. 3-4)
and then keep the heads whose mass falls on the gold documents (QRHead) or on gold rather than on hard negatives (CoRe).
This module only extracts s_h(d) for every head; head_select.py does the selection and the evaluation.

  --mode passages  (RQ3)  T_q = the first W = 128 reasoning tokens written after reading; documents = the three passages
                          just read.  One row per search step of every trajectory in --traj.
  --mode history   (RQ2)  T_q = the tokens of the search query; documents = every passage shown at an earlier step.
                          One row per search step from the second on.  Use with --dev-only (heads are chosen on the
                          200 development questions only).
Prediction-aligned rows (the row that predicted each token), as everywhere else in this project.  One teacher-forced
pass per trajectory; only the needed attention rows are computed (teacher_forced._rows_pre_hook).

Output: <out>.npz with qid, t, mass [n, layers, heads, D] (float16; D = 3 or 9, padded with NaN), n_docs, gold [n, D],
doc_tokens [n, D], and doc_ids as a json string per row.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ..device import empty_cache, get_device
from ..eval.splits import dev_qids
from ..paths import open_text
from .spans import TokenMap, parse_char_spans
from .teacher_forced import DEFAULT_AGENT, W_DEFAULT, _rows_pre_hook, load_agent

MAX_DOCS = {"passages": 3, "history": 9}


class HeadReducer:
    def __init__(self, jobs: list[dict], n_layers: int, n_heads: int, device):
        self.jobs = jobs
        self.mass = [torch.zeros(n_layers, n_heads, len(j["docs"]), device=device) for j in jobs]

    def reduce(self, layer_idx: int, rows):
        for k, j in enumerate(self.jobs):
            q0, q1 = j["q"]
            A = rows(q0 - 1, q1 - 1)                                             # [H, n_query_tokens, L]
            for di, (d0, d1) in enumerate(j["docs"]):
                self.mass[k][layer_idx, :, di] = A[:, :, d0:d1].sum(-1).mean(1)


@torch.no_grad()
def process(rec: dict, tok, model, device, mode: str, max_len: int, w: int) -> list[dict]:
    raw = rec["raw"]
    search = [t for t in rec["turns"] if t.get("sub_query")]
    spans = parse_char_spans(raw, [t.get("retrieved_ids", []) for t in search], rec.get("question"))
    tm = TokenMap(tok, raw, max_len)
    gold = set(rec.get("gold_ids") or [])
    jobs = []
    for k, ts in enumerate(spans.turns):
        if mode == "passages":
            docs = [tm.span(x) for x in ts.docs]
            ids = list(ts.doc_ids)
            q = tm.span(ts.next_reasoning)
            if q is not None:
                q = (q[0], min(q[1], q[0] + w))
        else:
            docs, ids = [], []
            for prev in spans.turns[:k]:
                docs += [tm.span(x) for x in prev.docs]
                ids += list(prev.doc_ids)
            q = tm.span(ts.sub_query)
        if q is None or q[0] < 1 or not docs or any(x is None for x in docs) or len(ids) != len(docs):
            continue
        docs, ids = docs[-MAX_DOCS[mode]:], ids[-MAX_DOCS[mode]:]
        jobs.append({"t": ts.t, "q": q, "docs": docs, "ids": ids})
    if not jobs:
        return []
    layers = model.model.layers
    red = HeadReducer(jobs, len(layers), model.config.num_attention_heads, device)
    handles = [m.self_attn.register_forward_pre_hook(_rows_pre_hook(red, i), with_kwargs=True) for i, m in enumerate(layers)]
    try:
        model(input_ids=torch.tensor([tm.input_ids], device=device), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return [{"qid": rec["qid"], "t": j["t"], "mass": red.mass[k].cpu().numpy().astype(np.float16), "ids": j["ids"],
             "gold": [i in gold for i in j["ids"]], "doc_tokens": [b - a for a, b in j["docs"]]} for k, j in enumerate(jobs)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--mode", required=True, choices=["passages", "history"])
    ap.add_argument("--agent", default=DEFAULT_AGENT)
    ap.add_argument("--dev-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--w", type=int, default=W_DEFAULT)
    a = ap.parse_args()
    device = get_device()
    with open_text(a.traj) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    if a.dev_only:
        keep = dev_qids(r["qid"] for r in recs)
        recs = [r for r in recs if r["qid"] in keep]
    if a.limit:
        recs = recs[:a.limit]
    tok, model = load_agent(a.agent, device, "auto", "rows")
    rows = []
    for rec in tqdm(recs, desc=f"head-scores[{a.mode}]", mininterval=30):
        rows += process(rec, tok, model, device, a.mode, a.max_len, a.w)
        empty_cache(device)
    D = MAX_DOCS[a.mode]
    L, H = rows[0]["mass"].shape[:2]
    mass = np.full((len(rows), L, H, D), np.nan, dtype=np.float16)
    gold = np.zeros((len(rows), D), dtype=bool)
    ntok = np.zeros((len(rows), D), dtype=np.int32)
    for i, r in enumerate(rows):
        n = r["mass"].shape[2]
        mass[i, :, :, :n], gold[i, :n], ntok[i, :n] = r["mass"], r["gold"], r["doc_tokens"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, qid=np.array([r["qid"] for r in rows]), t=np.array([r["t"] for r in rows]), mass=mass, gold=gold,
                        doc_tokens=ntok, n_docs=np.array([r["mass"].shape[2] for r in rows]),
                        doc_ids=np.array([json.dumps(r["ids"]) for r in rows]))
    print(f"wrote {a.out}: {len(rows)} steps, {L} layers x {H} heads")


if __name__ == "__main__":
    main()
