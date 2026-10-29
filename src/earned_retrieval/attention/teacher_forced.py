"""One teacher-forced pass per trajectory with eager attention; per-layer hooks reduce attention into
  a_t(d)   : attention mass from the agent's next-step tokens (post-read reasoning r_{t+1} + q_{t+1}) onto passage d in D_t
  phi_t(j) : attention from sub-query tokens q_t onto each history token j in s_t (+ per-history-item sums)
Nothing larger than one layer's [H, L, L] attention matrix is ever materialised, so a 3B agent and ~4K tokens fit
on a 16 GB Mac (MPS) or any CUDA GPU.  Works on CPU too (slow).

Usage: python -m earned_retrieval.attention.teacher_forced --traj results/baselines/x.jsonl --out results/ours/attention/x.attn.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import transformers
from tqdm import tqdm

from ..device import empty_cache, get_device, get_dtype
from .spans import TokenMap, parse_char_spans

DEFAULT_AGENT = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3"
TOP_TOKENS = 64


def _layer_indices(n_layers: int, layers: str) -> list[int]:
    if layers == "all":
        return list(range(n_layers))
    if layers.startswith("last"):
        return list(range(max(0, n_layers - int(layers[4:])), n_layers))
    return [int(x) for x in layers.split(",")]


class AttentionReducer:
    """Holds the token spans of one trajectory and accumulates per-layer reductions inside forward hooks."""

    def __init__(self, jobs: list[dict], device):
        # jobs: per turn {"t", "next": (a,b)|None, "docs": [(a,b)...], "q": (a,b), "hist": (a,b)|None}
        self.jobs, self.device, self.n_layers_seen = jobs, device, 0
        self.a = [torch.zeros(len(j["docs"]), device=device, dtype=torch.float32) for j in jobs]
        self.phi = [torch.zeros((j["hist"][1] - j["hist"][0]) if j["hist"] else 0, device=device, dtype=torch.float32)
                    for j in jobs]

    def __call__(self, module, inputs, output):
        attn = output[1]  # [1, H, L, L] (eager path); None under sdpa
        if attn is None:
            raise RuntimeError("attention weights are None: load the model with attn_implementation='eager'")
        attn = attn[0]
        for k, j in enumerate(self.jobs):
            if j["next"] is not None and j["docs"]:
                q0, q1 = j["next"]
                rows = attn[:, q0:q1, :]                                    # [H, nq, L]
                for di, (d0, d1) in enumerate(j["docs"]):
                    self.a[k][di] += rows[:, :, d0:d1].sum(-1).mean().float()   # mean over heads & query tokens
            if j["hist"] is not None:
                s0, s1 = j["q"]
                h0, h1 = j["hist"]
                self.phi[k] += attn[:, s0:s1, h0:h1].mean(dim=(0, 1)).float()  # [len(hist)]
        self.n_layers_seen += 1
        return (output[0], None) + tuple(output[2:])  # drop the weights so nothing upstream keeps them


def load_agent(agent_id: str, device, dtype: str = "auto"):
    tok = transformers.AutoTokenizer.from_pretrained(agent_id)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        agent_id, dtype=get_dtype(device, dtype), attn_implementation="eager").to(device).eval()
    return tok, model


@torch.no_grad()
def process_trajectory(rec: dict, tok, model, device, max_len: int = 4096, layers: str = "all") -> dict:
    raw = rec["raw"]
    spans = parse_char_spans(raw, [t.get("retrieved_ids", []) for t in rec["turns"] if t.get("sub_query")],
                             rec.get("question"))
    tm = TokenMap(tok, raw, max_len)
    jobs, meta = [], []
    for ts in spans.turns:
        nxt = tm.span(ts.next_step)
        docs = [tm.span(d) for d in ts.docs]
        if any(d is None for d in docs):
            docs = []
        q = tm.span(ts.sub_query)
        hist = tm.span(ts.history) if ts.history[1] > ts.history[0] else None
        if q is None:
            continue  # truncated away
        jobs.append({"t": ts.t, "next": nxt, "docs": docs, "q": q, "hist": hist})
        meta.append(ts)
    out = {"qid": rec["qid"], "n_tokens": tm.n, "truncated": tm.truncated, "turns": []}
    if not jobs:
        return out
    red = AttentionReducer(jobs, device)
    layer_mods = model.model.layers
    idx = _layer_indices(len(layer_mods), layers)
    handles = [layer_mods[i].self_attn.register_forward_hook(red) for i in idx]
    try:
        ids = torch.tensor([tm.input_ids], device=device)
        model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    nl = max(1, red.n_layers_seen)
    for k, (j, ts) in enumerate(zip(jobs, meta)):
        a = (red.a[k] / nl).cpu().tolist()
        lens = [d1 - d0 for d0, d1 in j["docs"]]
        turn = {"t": ts.t, "doc_ids": ts.doc_ids, "slots": list(range(1, len(a) + 1)), "a": a,
                "a_norm": [x / max(1, L) for x, L in zip(a, lens)], "doc_tokens": lens,
                "has_next_step": j["next"] is not None, "sub_query": raw[ts.sub_query[0]:ts.sub_query[1]]}
        if j["hist"] is not None:
            phi = (red.phi[k] / nl).cpu()
            h0 = j["hist"][0]
            # per-history-item sums: previous reasonings, previous sub-queries, previous docs, and the current reasoning
            items = {}
            for prev in meta[:k]:
                for name, cs in ((f"r{prev.t}", prev.reasoning), (f"q{prev.t}", prev.sub_query)):
                    items[name] = _item_sum(phi, tm.span(cs), h0)
                for di, cs in enumerate(prev.docs):
                    items[f"d{prev.t}.{di + 1}"] = _item_sum(phi, tm.span(cs), h0)
            items[f"r{ts.t}"] = _item_sum(phi, tm.span(ts.reasoning), h0)
            top = torch.topk(phi, k=min(TOP_TOKENS, phi.numel()))
            turn["phi_items"] = items
            turn["phi_top_tokens"] = [
                {"tok": h0 + int(i), "char": list(tm.offsets[h0 + int(i)]),
                 "text": raw[tm.offsets[h0 + int(i)][0]:tm.offsets[h0 + int(i)][1]], "score": float(v)}
                for v, i in zip(top.values, top.indices)]
            turn["phi_hist_tokens"] = [j["hist"][0], j["hist"][1]]
        out["turns"].append(turn)
    return out


def _item_sum(phi: torch.Tensor, span, h0: int):
    if span is None:
        return None
    a, b = span[0] - h0, span[1] - h0
    a, b = max(0, a), min(phi.numel(), b)
    return float(phi[a:b].sum()) if b > a else None


def run(traj_path: Path, out_path: Path, agent_id: str = DEFAULT_AGENT, limit: int = 0, max_len: int = 4096,
        layers: str = "all", dtype: str = "auto", resume: bool = True) -> Path:
    device = get_device()
    tok, model = load_agent(agent_id, device, dtype)
    recs = [json.loads(l) for l in open(traj_path, encoding="utf-8")]
    if limit:
        recs = recs[:limit]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if resume and out_path.exists():
        done = {json.loads(l)["qid"] for l in open(out_path, encoding="utf-8")}
    with open(out_path, "a", encoding="utf-8") as f:
        for rec in tqdm(recs, desc=f"attention[{layers}]"):
            if rec["qid"] in done:
                continue
            res = process_trajectory(rec, tok, model, device, max_len, layers)
            res["agent"], res["layers"] = agent_id, layers
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
            empty_cache(device)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--agent", default=DEFAULT_AGENT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--layers", default="all", help="all | lastN | comma-separated indices")
    ap.add_argument("--dtype", default="auto")
    args = ap.parse_args()
    p = run(Path(args.traj), Path(args.out), args.agent, args.limit, args.max_len, args.layers, args.dtype)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
