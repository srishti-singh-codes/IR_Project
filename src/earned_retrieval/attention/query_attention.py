"""RQ2 extraction (research/papers/rq_drafts/rq2_draft.pdf §1.2.1-1.2.3): for every search step of a logged
trajectory, the attention that the agent paid to its own history while it wrote the search query, reduced to
ADKE-style seed words.  One teacher-forced pass per trajectory; only the query rows of each layer are computed
(`teacher_forced._rows_pre_hook`), so the 3B agent fits an 8 GB GPU.

Per step t, for each head set E (all layers, or the all-head average of one candidate depth):
  Ā_kj   = mean_{(l,h) in E} A^{(l,h)}[u_k - 1, j]        the row that predicted query token k (eq. 3-4)
  m_k    = sum_{j in S_t} Ā_kj                            mass on the eligible history tokens S_t (eq. 5)
  H_k    = -sum_j p_kj log p_kj / log|S_t|,  p_kj = Ā_kj / m_k   (eq. 6; H_k = 0 when |S_t| = 1)
  query positions with m_k > 0 are ranked by H_k and a fixed fraction (60 %) is kept; the draft says "highest-ranked"
  without fixing the direction, so both are stored ("low" = most focused first, "high" = most diffuse first) and the
  replay chooses on development questions;
  for each kept position, its 3 highest-attention content words (subword attention summed per word) are seed words;
  a seed word's score is its word attention averaged over the kept positions.
Output jsonl: {"qid", "turns": [{"t", "n_query_tokens", "n_source_tokens", "n_words",
               "configs": {"<E>/<order>": {"n_positions", "seeds": [[char_start, char_end, score], ...]}}}]}

Usage: python -m earned_retrieval.attention.query_attention --traj results/aggregated/<ds>_test_e5_subquery.jsonl.gz \
           --out results/ours/attention/<ds>_test_e5.qattn.jsonl [--dev-only]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from tqdm import tqdm

from ..device import empty_cache, get_device
from ..eval.splits import dev_qids
from ..history.sources import is_content_word, segments, token_words, words
from ..paths import open_text
from .spans import TokenMap, parse_char_spans
from .teacher_forced import DEFAULT_AGENT, _rows_pre_hook, candidate_depths, load_agent

FRACTION, WORDS_PER_POSITION = 0.6, 3


class QueryReducer:
    """Accumulates, per step, the head-averaged attention rows of the query tokens: all-layer sum + candidate depths."""

    def __init__(self, jobs: list[dict], keep_layers: list[int], head_sets: dict[str, list] | None = None):
        self.jobs, self.keep = jobs, set(keep_layers)
        self.all = [None] * len(jobs)
        self.layer = {li: [None] * len(jobs) for li in keep_layers}
        self.n_layers_seen = 0
        # selected head sets (head_select.py): name -> {layer: [heads]}; their attention is averaged over the set
        self.head_sets = {n: {l: [h for x, h in hs if x == l] for l in {x for x, _ in hs}} for n, hs in (head_sets or {}).items()}
        self.sets = {n: [None] * len(jobs) for n in self.head_sets}
        self.set_size = {n: len(hs) for n, hs in (head_sets or {}).items()}

    def reduce(self, layer_idx: int, rows):
        for k, j in enumerate(self.jobs):
            q0, q1 = j["q"]
            full = rows(q0 - 1, q1 - 1)[:, :, j["lo"]:j["hi"]]                    # [H, n_q, hi - lo]
            A = full.mean(0)                                                      # mean over heads
            self.all[k] = A if self.all[k] is None else self.all[k] + A
            if layer_idx in self.keep:
                self.layer[layer_idx][k] = A
            for n, by_layer in self.head_sets.items():
                if layer_idx in by_layer:
                    part = full[by_layer[layer_idx]].sum(0) / self.set_size[n]
                    self.sets[n][k] = part if self.sets[n][k] is None else self.sets[n][k] + part
        self.n_layers_seen += 1


def select_seeds(A: torch.Tensor, tok_word: torch.Tensor, n_words: int, content: torch.Tensor, order: str,
                 fraction: float = FRACTION, per_position: int = WORDS_PER_POSITION) -> tuple[int, list[tuple[int, float]]]:
    """A: [n_q, n_tokens] head-averaged attention over the source window; tok_word: word index per token or -1.
    Returns (number of kept query positions, [(word index, score)] sorted by score)."""
    elig = tok_word >= 0
    n_src = int(elig.sum())
    if n_src == 0 or n_words == 0:
        return 0, []
    Ae = A[:, elig].double()
    m = Ae.sum(1)
    valid = (m > 0).nonzero().squeeze(1)
    if len(valid) == 0:
        return 0, []
    p = Ae[valid] / m[valid, None]
    H = torch.zeros(len(valid), dtype=torch.double, device=A.device) if n_src == 1 else \
        -(p * p.clamp(min=1e-300).log()).sum(1) / math.log(n_src)
    n_keep = max(1, math.ceil(fraction * len(valid)))
    kept = valid[torch.argsort(H, descending=(order == "high"), stable=True)[:n_keep]]
    W = torch.zeros(len(kept), n_words, dtype=torch.double, device=A.device).index_add_(1, tok_word[elig], Ae[kept])
    Wc = W.masked_fill(~content[None, :], -1.0)
    top = torch.topk(Wc, k=min(per_position, n_words), dim=1)
    seeds = torch.unique(top.indices[top.values > 0])
    score = W.mean(0)[seeds]
    o = torch.argsort(score, descending=True, stable=True)
    return n_keep, [(int(seeds[i]), float(score[i])) for i in o]


@torch.no_grad()
def process_trajectory(rec: dict, tok, model, device, max_len: int = 8192, head_sets: dict | None = None) -> dict:
    raw = rec["raw"]
    spans = parse_char_spans(raw, [t.get("retrieved_ids", []) for t in rec["turns"] if t.get("sub_query")], rec.get("question"))
    tm = TokenMap(tok, raw, max_len)
    jobs = []
    for k, ts in enumerate(spans.turns):
        q = tm.span(ts.sub_query)
        if q is None or q[0] < 1:
            continue                                                             # truncated away
        segs = segments(raw, spans, k)
        wspans = words(raw, segs)
        if not wspans:
            continue
        win = tm.span((segs[0]["span"][0], segs[-1]["span"][1]))
        if win is None:
            continue
        lo, hi = win[0], min(win[1], q[0])
        tw = token_words(tm.offsets, raw, wspans, lo, hi)
        jobs.append({"t": ts.t, "q": q, "lo": lo, "hi": hi, "wspans": wspans,
                     "tok_word": torch.tensor(tw, dtype=torch.long, device=device),
                     "content": torch.tensor([is_content_word(raw[a:b]) for a, b in wspans], dtype=torch.bool, device=device)})
    out = {"qid": rec["qid"], "n_tokens": tm.n, "truncated": tm.truncated, "turns": []}
    if not jobs:
        return out
    layer_mods = model.model.layers
    keep = candidate_depths(len(layer_mods))
    red = QueryReducer(jobs, keep, head_sets)
    handles = [m.self_attn.register_forward_pre_hook(_rows_pre_hook(red, i), with_kwargs=True) for i, m in enumerate(layer_mods)]
    try:
        model(input_ids=torch.tensor([tm.input_ids], device=device), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    for k, j in enumerate(jobs):
        heads = {n: red.sets[n][k] for n in red.sets} if head_sets else \
            {"all": red.all[k] / max(1, red.n_layers_seen), **{f"L{li}": red.layer[li][k] for li in keep}}
        configs = {}
        for name, A in heads.items():
            for order in ("low", "high"):
                n_pos, seeds = select_seeds(A, j["tok_word"], len(j["wspans"]), j["content"], order)
                configs[f"{name}/{order}"] = {"n_positions": n_pos,
                                              "seeds": [[j["wspans"][w][0], j["wspans"][w][1], round(s, 8)] for w, s in seeds]}
        out["turns"].append({"t": j["t"], "n_query_tokens": j["q"][1] - j["q"][0], "n_source_tokens": int((j["tok_word"] >= 0).sum()),
                             "n_words": len(j["wspans"]), "configs": configs})
    return out


def run(traj_path: Path, out_path: Path, agent_id: str = DEFAULT_AGENT, limit: int = 0, max_len: int = 8192,
        dev_only: bool = False, dtype: str = "auto", heads: str = "") -> Path:
    head_sets = {n: [tuple(x) for x in hs] for n, hs in json.loads(Path(heads).read_text(encoding="utf-8"))["sets"].items()} if heads else None
    device = get_device()
    with open_text(traj_path) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    if dev_only:
        keep = dev_qids(r["qid"] for r in recs)
        recs = [r for r in recs if r["qid"] in keep]
    if limit:
        recs = recs[:limit]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["qid"] for l in f if l.strip()}
    todo = [r for r in recs if r["qid"] not in done]
    if not todo:
        return out_path
    tok, model = load_agent(agent_id, device, dtype, "rows")
    with open(out_path, "a", encoding="utf-8") as f:
        for rec in tqdm(todo, desc="query-attention", mininterval=30):
            res = process_trajectory(rec, tok, model, device, max_len, head_sets)
            res.update({"agent": agent_id, "row_convention": "u_k-1", "fraction": FRACTION, "words_per_position": WORDS_PER_POSITION})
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
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--dev-only", action="store_true", help="only the 200 development questions of this (train) file")
    ap.add_argument("--heads", default="", help="json of selected head sets (head_select.py --task history); replaces the layer averages")
    a = ap.parse_args()
    print(f"wrote {run(Path(a.traj), Path(a.out), a.agent, a.limit, a.max_len, a.dev_only, a.dtype, a.heads)}")


if __name__ == "__main__":
    main()
