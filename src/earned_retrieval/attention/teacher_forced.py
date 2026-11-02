"""One teacher-forced pass per trajectory with eager attention; per-layer hooks reduce attention into
  a_t(d)   : post-read attention mass on passage d in D_t (RQ3 label signal, proposal §3.4)
  phi_t(j) : attention from sub-query tokens q_t onto each history token j in s_t (RQ2 signal, proposal §3.3)

Conventions (proposal §3.3–3.4, research/notes/paper_deep_dives.md §5 "query-token row = the row that predicted
the token"):
  * J_t = the first W (=128) tokens of the reasoning r_{t+1} the agent wrote right after </information>;
    the attention row used for token k at position u_k is A[u_k - 1, :], i.e. the row that generated it.
  * a_t^mass(d) = mean over k in J_t and over the heads of one layer of sum_{j in Omega_t(d)} A[u_k - 1, j].
    The proposal picks the layer (all-head average at depth floor(L/3), floor(L/2) or floor(2L/3)) and the
    length exponent eta in {0, 1} on development data, so this pass stores a_t^mass for each candidate depth
    (`a_layers`), the all-layer mean (`a`), and |Omega_t(d)| (`doc_tokens`); analysis.py applies eta.
  * phi uses the same "row that predicted the token" convention for the sub-query tokens.
Two implementations (`--impl`):
  rows  (default) the model runs with SDPA (no attention matrix is ever materialised) and a pre-hook on each
        attention layer recomputes ONLY the needed rows, softmax(Q_sel K^T / sqrt(d) + causal) in fp32, from the
        layer's own Q/K projections after RoPE and GQA expansion (research/notes/paper_deep_dives.md §5).  Peak extra
        memory is a few hundred MB even at 4K tokens, so the 3B agent fits an 8 GB GPU; validated against `eager`.
  eager the model returns full [H, L, L] weights per layer (needs ~1.5 GB extra at 4K tokens; crashes an 8 GB GPU).
Works on MPS, CUDA and CPU.  Resumable: finished qids are skipped.

Usage: python -m earned_retrieval.attention.teacher_forced --traj results/aggregated/<ds>_train_e5_subquery.jsonl.gz \
           --out results/ours/attention/<ds>_train_e5.attn.jsonl        (plain .jsonl trajectories work too)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import transformers
from tqdm import tqdm
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from ..device import empty_cache, get_device, get_dtype
from ..paths import open_text
from .spans import TokenMap, parse_char_spans

DEFAULT_AGENT = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3"
TOP_TOKENS = 64
W_DEFAULT = 128


def _layer_indices(n_layers: int, layers: str) -> list[int]:
    if layers == "all":
        return list(range(n_layers))
    if layers.startswith("last"):
        return list(range(max(0, n_layers - int(layers[4:])), n_layers))
    return [int(x) for x in layers.split(",")]


def candidate_depths(n_layers: int) -> list[int]:
    """The proposal's candidate layers: all-head average at depth floor(L/3), floor(L/2), floor(2L/3)."""
    return sorted({n_layers // 3, n_layers // 2, (2 * n_layers) // 3})


class AttentionReducer:
    """Holds the token spans of one trajectory and accumulates per-layer reductions.

    `reduce(layer_idx, rows)` is called once per hooked layer with `rows(r0, r1) -> [H, r1-r0, L]`, the attention
    probabilities of query rows r0..r1-1 over every key (fp32).  Both implementations go through it."""

    def __init__(self, jobs: list[dict], device, keep_layers: list[int]):
        # jobs: per turn {"t", "J": (a,b)|None, "docs": [(a,b)...], "q": (a,b), "hist": (a,b)|None}
        self.jobs, self.device, self.keep = jobs, device, set(keep_layers)
        self.n_layers_seen = 0
        zeros = lambda j: torch.zeros(len(j["docs"]), device=device, dtype=torch.float32)  # noqa: E731
        self.a_all = [zeros(j) for j in jobs]                                 # summed over every hooked layer
        self.a_layer = {li: [zeros(j) for j in jobs] for li in keep_layers}  # one entry per candidate depth
        self.phi = [torch.zeros((j["hist"][1] - j["hist"][0]) if j["hist"] else 0, device=device, dtype=torch.float32)
                    for j in jobs]

    def reduce(self, layer_idx: int, rows):
        for k, j in enumerate(self.jobs):
            if j["J"] is not None and j["docs"]:
                q0, q1 = j["J"]
                A = rows(q0 - 1, q1 - 1)                                        # rows that predicted the J_t tokens
                for di, (d0, d1) in enumerate(j["docs"]):
                    v = A[:, :, d0:d1].sum(-1).mean()                          # mean over heads & query tokens
                    self.a_all[k][di] += v
                    if layer_idx in self.keep:
                        self.a_layer[layer_idx][k][di] += v
            if j["hist"] is not None:
                s0, s1 = j["q"]
                h0, h1 = j["hist"]
                self.phi[k] += rows(s0 - 1, s1 - 1)[:, :, h0:h1].mean(dim=(0, 1))  # [len(hist)]
        self.n_layers_seen += 1


def _eager_hook(red: AttentionReducer, layer_idx: int):
    def hook(module, inputs, output):
        attn = output[1]  # [1, H, L, L]; None under sdpa
        if attn is None:
            raise RuntimeError("attention weights are None: load the model with attn_implementation='eager'")
        A = attn[0]
        red.reduce(layer_idx, lambda r0, r1: A[:, r0:r1, :].float())
        return (output[0], None) + tuple(output[2:])  # drop the weights so nothing upstream keeps them
    return hook


def _rows_pre_hook(red: AttentionReducer, layer_idx: int):
    """Recompute only the requested attention rows from this layer's Q/K (RoPE applied, GQA expanded)."""
    def hook(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        pe = kwargs.get("position_embeddings") if "position_embeddings" in kwargs else args[1]
        L = h.shape[1]
        q = module.q_proj(h).view(1, L, -1, module.head_dim).transpose(1, 2)
        k = module.k_proj(h).view(1, L, -1, module.head_dim).transpose(1, 2)
        cos, sin = pe
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = repeat_kv(k, module.num_key_value_groups)[0]      # [H, L, hd]
        q = q[0]                                              # [H, L, hd]
        kt = k.transpose(1, 2)                                # [H, hd, L]
        key_pos = torch.arange(L, device=h.device)

        def rows(r0: int, r1: int):
            s = torch.matmul(q[:, r0:r1, :], kt).float() * module.scaling     # [H, n, L]
            causal = key_pos[None, :] > torch.arange(r0, r1, device=h.device)[:, None]
            s.masked_fill_(causal[None], float("-inf"))
            return torch.softmax(s, dim=-1)
        red.reduce(layer_idx, rows)
        return None
    return hook


def load_agent(agent_id: str, device, dtype: str = "auto", impl: str = "rows"):
    tok = transformers.AutoTokenizer.from_pretrained(agent_id)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        agent_id, dtype=get_dtype(device, dtype),
        attn_implementation="eager" if impl == "eager" else "sdpa").to(device).eval()
    return tok, model


@torch.no_grad()
def process_trajectory(rec: dict, tok, model, device, max_len: int = 4096, layers: str = "all",
                       w: int = W_DEFAULT, impl: str = "rows") -> dict:
    raw = rec["raw"]
    spans = parse_char_spans(raw, [t.get("retrieved_ids", []) for t in rec["turns"] if t.get("sub_query")],
                             rec.get("question"))
    tm = TokenMap(tok, raw, max_len)
    jobs, meta = [], []
    for ts in spans.turns:
        docs = [tm.span(d) for d in ts.docs]
        if any(d is None for d in docs):
            docs = []
        jt = tm.span(ts.next_reasoning)
        if jt is not None:
            jt = (jt[0], min(jt[1], jt[0] + w))          # first W reasoning tokens after the observation
            if jt[0] < 1:
                jt = None
        q = tm.span(ts.sub_query)
        if q is None or q[0] < 1:
            continue  # truncated away
        hist = tm.span(ts.history) if ts.history[1] > ts.history[0] else None
        jobs.append({"t": ts.t, "J": jt, "docs": docs, "q": q, "hist": hist})
        meta.append(ts)
    out = {"qid": rec["qid"], "n_tokens": tm.n, "truncated": tm.truncated, "turns": []}
    if not jobs:
        return out
    layer_mods = model.model.layers
    idx = _layer_indices(len(layer_mods), layers)
    keep = [i for i in candidate_depths(len(layer_mods)) if i in set(idx)]
    red = AttentionReducer(jobs, device, keep)
    if impl == "eager":
        handles = [layer_mods[i].self_attn.register_forward_hook(_eager_hook(red, i)) for i in idx]
    else:
        handles = [layer_mods[i].self_attn.register_forward_pre_hook(_rows_pre_hook(red, i), with_kwargs=True)
                   for i in idx]
    try:
        ids = torch.tensor([tm.input_ids], device=device)
        model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    nl = max(1, red.n_layers_seen)
    out["candidate_layers"] = keep
    for k, (j, ts) in enumerate(zip(jobs, meta)):
        a = (red.a_all[k] / nl).cpu().tolist()
        lens = [d1 - d0 for d0, d1 in j["docs"]]
        turn = {"t": ts.t, "doc_ids": ts.doc_ids, "slots": list(range(1, len(a) + 1)),
                "a": a,                                                     # all-layer mean, eta = 0
                "a_layers": {str(li): red.a_layer[li][k].cpu().tolist() for li in keep},
                "a_norm": [x / max(1, L) for x, L in zip(a, lens)],        # all-layer mean, eta = 1
                "doc_tokens": lens,
                "has_next_step": j["J"] is not None, "J_tokens": (j["J"][1] - j["J"][0]) if j["J"] else 0,
                "sub_query": raw[ts.sub_query[0]:ts.sub_query[1]]}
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
        layers: str = "all", dtype: str = "auto", resume: bool = True, w: int = W_DEFAULT,
        impl: str = "rows") -> Path:
    device = get_device()
    tok, model = load_agent(agent_id, device, dtype, impl)
    with open_text(traj_path) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    if limit:
        recs = recs[:limit]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if resume and out_path.exists():
        done = {json.loads(l)["qid"] for l in open(out_path, encoding="utf-8")}
    with open(out_path, "a", encoding="utf-8") as f:
        for rec in tqdm(recs, desc=f"attention[{layers}]", mininterval=30):
            if rec["qid"] in done:
                continue
            res = process_trajectory(rec, tok, model, device, max_len, layers, w, impl)
            res["agent"], res["layers"], res["W"], res["row_convention"], res["impl"] = agent_id, layers, w, "u_k-1", impl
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
    ap.add_argument("--layers", default="all", help="all | lastN | comma-separated indices (hooked layers)")
    ap.add_argument("--w", type=int, default=W_DEFAULT, help="post-read reasoning tokens per step (proposal W=128)")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--impl", default="rows", choices=["rows", "eager"],
                    help="rows: recompute only the needed attention rows under SDPA (default); eager: full weights")
    args = ap.parse_args()
    p = run(Path(args.traj), Path(args.out), args.agent, args.limit, args.max_len, args.layers, args.dtype,
            w=args.w, impl=args.impl)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
