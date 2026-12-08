"""E3 -> Table 1(c): retrieval-input conditions B0-B6 replayed on fixed, logged search states, no training
(research/papers/rq_drafts/rq2_draft.pdf; equation numbers refer to it).

  uv run python -m earned_retrieval.history.replay --dataset hotpotqa [--limit 50]

Input x_t = Format(Q, q_t, phi_B(H_t; q_t)) = "<Q> [SEP] <q_t> [SEP] <selected history>" (the question and the query
come first, so the encoder's truncation can only cut history).  Every history condition is limited to B = 64
additional tokens of the retriever's tokenizer and only complete units are added (a unit that does not fit is
skipped); selected units are presented in source order.
  B0  q_t                                   B1  Q + q_t
  B2  B1 + current reasoning r_t (its sentences from the start, as many as fit)
  B3  B1 + most recent history sentences    B4  B1 + random history sentences (seeded per state)
  B5  B1 + attention-selected keywords      B6  B1 + attention-selected sentences (a sentence's score is its
                                                best seed word; greedy by score)                      [proposed]
  B2q..B6q  the same selected history appended to q_t alone ("<q_t> [SEP] <history>").  Not in the draft: added because
            the trajectories were collected with q_t alone and B0 can beat B1, in which case B1 is the wrong floor.
The head set and the entropy direction used by B5 / B6 are chosen once, on the 200 development questions of the train
split, by B6's NewGoldRecall@3, and then fixed for the test states.
Metrics (per state, averaged within a question and then over questions; eq. 10-12):
  NewGoldRecall@3 = |top3 ∩ G_remain| / |G_remain|, G_remain = G \\ (passages shown before step t), only where
  G_remain is not empty (primary); NewGoldHit@3; Recall@3 and Recall@20 against the whole gold set.
Paired differences with question-level bootstrap intervals; the primary comparison is B6 - B2.

Extensions (extended_research/, none changes the default run):
  --retriever bm25|agentic-r|critic-embed   the same E5-collected states, retrieved with another retriever
  --budget N --tag NAME                     another history budget; results go to results/ours/xr/e3_<NAME>/
  --demote                                  adds B0+D, B1+D, B2+D, B6+D: passages already shown are never returned
                                            (read-passage demotion, hard version; NewGoldRecall then gains
                                            mechanically from the freed slots, so read it next to Recall@3)
  --rerank MODEL                            adds RR-q(X) / RR-Qq(X): top-20 of input X re-ranked to top-3 by a cross-
                                            encoder given the sub-query (q) or question + sub-query (Qq)
  --instructed                              for an instruction-following retriever (qwen3-0.6b): adds B2r..B6r, the same
                                            selected history as B2q..B6q in the format and with the instruction AgentIR
                                            trains with ("Instruct: Given a user's reasoning followed by a web search
                                            query, ...\nQuery:Reasoning: <history>\n\nQuery: <q>").  The other conditions
                                            keep the retriever's default instruction, so B2r - B2q isolates the format.
  --native iter                             for the ITER checkpoints (iter-0.6b): adds the input they were trained on, with
                                            ITER's own instruction and template (its "i7"), and its parts:
                                              N0  sub-query only          N1  + main question        N2  N1 + the turn's reasoning
                                              N3  N1 + earlier sub-queries                           N7  all of it (the trained input)
                                              N7b2 / N7b4 / N7b6  as N7 with the reasoning slot filled by the history B2 / B4 / B6
                                              select at the token budget (current reasoning, random sentences, attention sentences)
Every run also writes per-state scores (per_state_<dataset>.npz) for the per-hop / per-turn breakdown.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..adapter.train import encode_queries, provenance, topk_rows
from ..attention.spans import parse_char_spans
from ..device import get_device
from ..eval.splits import dev_qids
from ..paths import DATA, INDEX, corpus_name, open_text
from ..retrieval.index import BM25Index, index_stem, load_corpus
from .sources import clean_word, segments, sentences

ROOT = Path(__file__).resolve().parents[3]
CONDS = ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "B2q", "B3q", "B4q", "B5q", "B6q")   # "q" suffix: same history, without Q
INSTRUCTED = ("B2r", "B3r", "B4r", "B5r", "B6r")                                          # "r" suffix: as "q", in AgentIR's reasoning format
PREVQ = ("B7", "B7q")                                                                    # earlier sub-queries as the history (ITER's finding, in our format)
NATIVE = ("N0", "N1", "N2", "N3", "N7", "N7b2", "N7b4", "N7b6")                            # ITER's own input format and its parts
DEMOTED = ("B0", "B1", "B2", "B6")
METRICS = ("ngr3", "ngh3", "r3", "r20")
CONTRASTS = [("B2", "B6"), ("B3", "B6"), ("B4", "B6"), ("B5", "B6"), ("B1", "B6"), ("B0", "B1"), ("B1", "B2"), ("B1", "B3"), ("B1", "B4"),
             ("B2q", "B6q"), ("B3q", "B6q"), ("B4q", "B6q"), ("B0", "B2q"), ("B0", "B3q"), ("B0", "B5q"), ("B0", "B6q"),
             ("B0", "B0+D"), ("B1", "B1+D"), ("B0+D", "B1+D"), ("B2+D", "B6+D"), ("B0", "B1+D"),
             ("B0", "RR-q(B0)"), ("RR-q(B0)", "RR-q(B2)"), ("RR-q(B0)", "RR-q(B6)"), ("RR-q(B2)", "RR-q(B6)"),
             ("RR-q(B0)", "RR-q(B1)"), ("RR-Qq(B1)", "RR-Qq(B2)"), ("RR-Qq(B1)", "RR-Qq(B6)"),
             ("B0", "B2"), ("B0", "B4q"), ("B4q", "B2q"),
             ("B1", "B7"), ("B2", "B7"), ("B6", "B7"), ("B0", "B7q"), ("B2q", "B7q"),
             ("B0", "B2r"), ("B0", "B3r"), ("B0", "B4r"), ("B0", "B5r"), ("B0", "B6r"), ("B2q", "B2r"), ("B4r", "B2r"), ("B2r", "B6r"),
             ("N0", "N1"), ("N1", "N2"), ("N1", "N3"), ("N1", "N7"), ("N2", "N7"), ("N3", "N7"), ("N7b2", "N7b6"), ("N7b4", "N7b2"),
             ("N7b4", "N7b6"), ("N7b2", "N7"), ("B0", "N0"), ("B1", "N1"), ("B0", "N7"), ("B2", "N7")]

# ITER's instruction for its "i7" input, and the encoder-side prefix (ITER/src/memory_utils.py REDESIGN_INSTRUCTIONS["i7"],
# ITER/src/config.py: "Instruct: {}\nQuery: {}", with a space after "Query:").
ITER_I7 = ("Instruct: Given the main question, the agent's reasoning and the current sub-query it led to, and the sub-queries already "
           "tried in previous interactions, retrieve documents relevant to the current sub-query that provide NEW information not yet found."
           "\nQuery: ")


def iter_query(Q: str, q: str, reasoning: str, previous: list[str]) -> str:
    """The query ITER's released checkpoints were trained on (variant i7 of ITER/src/memory_utils.py, build_redesign_query):
    one field per line; the reasoning is the think text of the turn that issued the search, whitespace collapsed;
    empty fields are the literal <empty>.  Starts with "Instruct: ", so the encoder adds no prefix of its own."""
    one = " ".join((reasoning or "").split())
    lines = [f"Main Question: {Q}", f"Current Reasoning: {one if one else '<empty>'}", f"Current Subquery: {q}"]
    if previous:
        lines += ["Previous Interactions:"] + [f"Previous SubQuery {k}: {p}" for k, p in enumerate(previous, 1)]
    else:
        lines.append("Previous Interactions: <empty>")
    return ITER_I7 + "\n".join(lines)


def read_jsonl(path: Path) -> list[dict]:
    with open_text(path) as f:
        return [json.loads(l) for l in f if l.strip()]


class Lengths:
    """Token counts under the retriever's tokenizer, cached per text."""

    def __init__(self, tokenizer):
        self.tok, self.cache = tokenizer, {}

    def add(self, texts):
        new = sorted({t for t in texts if t not in self.cache})
        for i in range(0, len(new), 4096):
            ids = self.tok(new[i:i + 4096], add_special_tokens=False)["input_ids"]
            self.cache.update({t: len(x) for t, x in zip(new[i:i + 4096], ids)})

    def __call__(self, text: str) -> int:
        return self.cache[text]


def greedy(order: list[int], lens: list[int], budget: int) -> list[int]:
    """Add units in the given priority order while they fit; a unit that exceeds the remaining budget is skipped."""
    chosen, used = [], 0
    for i in order:
        if used + lens[i] <= budget:
            chosen.append(i)
            used += lens[i]
    return sorted(chosen)


def fmt(Q: str, q: str, ctx: str | None = None) -> str:
    return f"{Q} [SEP] {q} [SEP] {ctx}" if ctx else f"{Q} [SEP] {q}"


def build_states(trajs: list[dict], qattn: dict, configs: list[str], L: Lengths, budget: int, seed: int,
                 instructed: bool = False, native: str = "", prevq: bool = False) -> tuple[list[dict], dict]:
    """One state per logged search step, with the raw material of every condition."""
    from ..retrieval.encoders import REGISTRY
    reason_prefix = REGISTRY["agentir"].query_prefix          # the instruction AgentIR trains with
    states, skipped = [], {"tag_mismatch": 0, "no_attention": 0}
    pending = []
    for qi, rec in enumerate(trajs):
        search = [t for t in rec["turns"] if t.get("sub_query")]
        spans = parse_char_spans(rec["raw"], [t.get("retrieved_ids", []) for t in search], rec.get("question"))
        if len(spans.turns) != len(search) or not rec.get("gold_ids"):
            skipped["tag_mismatch"] += 1
            continue
        att = {t["t"]: t for t in (qattn.get(rec["qid"]) or {}).get("turns", [])}
        shown: set[str] = set()
        for k, turn in enumerate(search):
            sents = sentences(rec["raw"], segments(rec["raw"], spans, k))
            st = {"qid": rec["qid"], "qi": qi, "t": k, "Q": rec["question"], "q": turn.get("retrieval_query") or turn["sub_query"],
                  "gold": list(rec["gold_ids"]), "remain": [g for g in rec["gold_ids"] if g not in shown], "shown": sorted(shown),
                  "logged": list(turn.get("retrieved_ids") or []), "sents": sents, "att": att.get(k),
                  "reason": " ".join((turn.get("reasoning") or "").split()),                        # the think text of this turn
                  "prev": [t.get("retrieval_query") or t["sub_query"] for t in search[:k]]}       # earlier sub-queries, oldest first
            if st["att"] is None:
                skipped["no_attention"] += 1
            states.append(st)
            pending.extend(s["text"] for s in sents)
            if native:
                pending.extend([st["reason"]] + st["prev"])
            if prevq:
                pending.extend(st["prev"])
            if st["att"]:
                pending.extend(clean_word(rec["raw"][a:b]) for c in configs for a, b, _ in st["att"]["configs"][c]["seeds"])
            shown.update(turn.get("retrieved_ids") or [])
            st["raw"] = rec["raw"]
    L.add(pending)
    for st in states:
        sents, raw = st["sents"], st.pop("raw")
        lens = [L(s["text"]) for s in sents]
        n = len(sents)
        cur = [i for i, s in enumerate(sents) if s["type"] == "reasoning" and s["turn"] == st["t"]]
        rnd = list(range(n))
        random.Random(f"{seed}:{st['qid']}:{st['t']}").shuffle(rnd)
        sel = {"B2": greedy(cur, lens, budget), "B3": greedy(list(range(n - 1, -1, -1)), lens, budget), "B4": greedy(rnd, lens, budget)}
        ctx = {c: " ".join(sents[i]["text"] for i in idx) for c, idx in sel.items()}
        used = {c: sum(lens[i] for i in idx) for c, idx in sel.items()}
        for c in configs:
            seeds = st["att"]["configs"][c]["seeds"] if st["att"] else []
            # B5: keywords in score order under the budget, de-duplicated, presented in source order
            kw, seen, tot = [], set(), 0
            for a, b, _ in seeds:
                w = clean_word(raw[a:b])
                if w and w.lower() not in seen and tot + L(w) <= budget:
                    kw.append((a, w))
                    seen.add(w.lower())
                    tot += L(w)
            ctx[f"B5|{c}"], used[f"B5|{c}"] = " ".join(w for _, w in sorted(kw)), tot
            # B6: a sentence is scored by its highest-scoring seed word; greedy by score, source order
            score = {}
            for a, b, s in seeds:
                for i, sn in enumerate(sents):
                    if sn["span"][0] <= a < sn["span"][1]:
                        score[i] = max(score.get(i, 0.0), s)
                        break
            idx = greedy(sorted(score, key=lambda i: (-score[i], i)), lens, budget)
            ctx[f"B6|{c}"], used[f"B6|{c}"] = " ".join(sents[i]["text"] for i in idx), sum(lens[i] for i in idx)
        if prevq:                                     # B7: the earlier sub-queries, most recent first under the budget, shown oldest first
            pl = [L(p_) for p_ in st["prev"]]
            keep = greedy(list(range(len(pl) - 1, -1, -1)), pl, budget)
            ctx["B7"], used["B7"] = " ; ".join(st["prev"][i] for i in keep), sum(pl[i] for i in keep)
        st["x"] = {"B0": st["q"], "B1": fmt(st["Q"], st["q"]), **{c: fmt(st["Q"], st["q"], v) for c, v in ctx.items()}}
        for c, v in ctx.items():                      # the same selected history appended to the sub-query alone
            b, _, cfg = c.partition("|")
            st["x"][f"{b}q|{cfg}" if cfg else f"{b}q"] = f"{st['q']} [SEP] {v}" if v else st["q"]
            used[f"{b}q|{cfg}" if cfg else f"{b}q"] = used[c]
            if instructed:                            # the same history in AgentIR's format, with its instruction
                st["x"][f"{b}r|{cfg}" if cfg else f"{b}r"] = f"{reason_prefix}Reasoning: {v}\n\nQuery: {st['q']}\n" if v else st["q"]
                used[f"{b}r|{cfg}" if cfg else f"{b}r"] = used[c]
        if native == "iter":
            Q_, q_, r_, pv = st["Q"], st["q"], st["reason"], st["prev"]
            nr, npv = (L(r_) if r_ else 0), sum(L(p) for p in pv)
            st["x"].update({"N0": iter_query(q_, q_, "", []), "N1": iter_query(Q_, q_, "", []), "N2": iter_query(Q_, q_, r_, []),
                            "N3": iter_query(Q_, q_, "", pv), "N7": iter_query(Q_, q_, r_, pv)})
            used.update({"N0": 0, "N1": 0, "N2": nr, "N3": npv, "N7": nr + npv})
            for c, v in ctx.items():                  # the reasoning slot filled by a selection at the token budget
                b, _, cfg = c.partition("|")
                if b in ("B2", "B4", "B6"):
                    key = f"N7{b.lower()}" + (f"|{cfg}" if cfg else "")
                    st["x"][key], used[key] = iter_query(Q_, q_, v, pv), used[c] + npv
        st["used"] = {"B0": 0, "B1": 0, **used}
        del st["sents"]
    return states, skipped


class Searcher:
    """Top-k passage rows for a list of retriever inputs: exact dense search over the frozen index, or BM25."""

    def __init__(self, retriever: str, corpus_dir: Path, index_dir: Path, cache: Path, device):
        self.retriever, self.device, self.cache = retriever, device, cache
        corpus = load_corpus(corpus_dir / "corpus.jsonl")
        self.pid2row = {c["id"]: i for i, c in enumerate(corpus)}
        self.contents = [c["contents"] for c in corpus]
        self.qrow, self.X, self.P, self.bm25 = {}, None, None, None
        if retriever == "bm25":
            self.bm25 = BM25Index(corpus, index_dir)
        else:
            cn = index_dir.name
            self.P = torch.from_numpy(np.load(index_dir / (index_stem(cn, corpus, retriever) + ".npy"))).float().to(device)

    def prepare(self, texts: list[str]) -> None:
        if self.bm25 is None:
            from ..retrieval.encoders import REGISTRY
            # a decoder-size embedder (last-token pooling) is encoded as its index is: device dtype, small batches (8 GB card)
            big = REGISTRY[self.retriever].pooling == "last"
            self.qrow, qemb = encode_queries(texts, self.cache, self.retriever, **({"dtype": "auto", "batch_size": 32} if big else {}))
            self.X = torch.from_numpy(qemb).float().to(self.device)

    @torch.no_grad()
    def top(self, texts: list[str], k: int = 20, exclude: list[list[str]] | None = None) -> np.ndarray:
        if self.bm25 is not None:
            out = np.full((len(texts), k), -1, dtype=np.int64)
            for i in range(0, len(texts), 2000):
                ex = [set(e) for e in exclude[i:i + 2000]] if exclude else None
                for j, hits in enumerate(self.bm25.search(texts[i:i + 2000], topk=k, exclude=ex)):
                    rows = [self.pid2row[h["document"]["id"]] for h in hits]
                    out[i + j, :len(rows)] = rows
            return out
        xi = torch.tensor([self.qrow[t] for t in texts], dtype=torch.long, device=self.device)
        if not exclude:
            return topk_rows(self.X[xi], self.P, k).cpu().numpy()
        out = []
        for i in range(0, len(xi), 1024):
            S = self.X[xi[i:i + 1024]] @ self.P.T
            rr = [j for j, e in enumerate(exclude[i:i + 1024]) for _ in e]
            cc = [self.pid2row[d] for e in exclude[i:i + 1024] for d in e]
            if rr:
                S[torch.tensor(rr, device=self.device), torch.tensor(cc, device=self.device)] = -1e4
            out.append(torch.topk(S, k, dim=-1).indices)
        return torch.cat(out).cpu().numpy()


def score_top(states: list[dict], top: np.ndarray, pid2row: dict, used: list[int] | None = None) -> dict:
    """Per-question vectors of the four metrics (questions with at least one state) and per-state arrays."""
    nq = max(s["qi"] for s in states) + 1
    acc = {m: np.zeros(nq) for m in METRICS}
    cnt, cnt_new = np.zeros(nq), np.zeros(nq)
    ps = {k: np.full(len(states), np.nan, dtype=np.float32) for k in ("ngr3", "r3", "r20", "repeat3")}
    same = 0
    for i, (s, row) in enumerate(zip(states, top)):
        gold, rem = {pid2row[g] for g in s["gold"]}, {pid2row[g] for g in s["remain"]}
        t3, t20 = set(row[:3].tolist()), set(row.tolist())
        ps["r3"][i], ps["r20"][i] = len(t3 & gold) / len(gold), len(t20 & gold) / len(gold)
        ps["repeat3"][i] = len(t3 & {pid2row[d] for d in s["shown"]}) / 3
        acc["r3"][s["qi"]] += ps["r3"][i]
        acc["r20"][s["qi"]] += ps["r20"][i]
        cnt[s["qi"]] += 1
        if rem:
            ps["ngr3"][i] = len(t3 & rem) / len(rem)
            acc["ngr3"][s["qi"]] += ps["ngr3"][i]
            acc["ngh3"][s["qi"]] += float(bool(t3 & rem))
            cnt_new[s["qi"]] += 1
        same += t3 == {pid2row[d] for d in s["logged"] if d in pid2row}
    out = {"r3": acc["r3"][cnt > 0] / cnt[cnt > 0], "r20": acc["r20"][cnt > 0] / cnt[cnt > 0],
           "ngr3": acc["ngr3"][cnt_new > 0] / cnt_new[cnt_new > 0], "ngh3": acc["ngh3"][cnt_new > 0] / cnt_new[cnt_new > 0]}
    out["_state"] = ps
    out["_meta"] = {"states": len(states), "states_with_remaining_gold": int(cnt_new.sum()), "questions": int((cnt > 0).sum()),
                    "questions_with_remaining_gold": int((cnt_new > 0).sum()), "top3_equals_logged": same / len(states),
                    "repeat3": float(np.mean(ps["repeat3"])),
                    "mean_added_tokens": float(np.mean(used)) if used is not None else 0.0,
                    "share_empty_context": float(np.mean([u == 0 for u in used])) if used is not None else 1.0}
    return out


def bootstrap(a: dict, b: dict | None = None, n_boot: int = 2000, seed: int = 0) -> dict:
    out = {}
    for k in METRICS:
        v = a[k] if b is None else b[k] - a[k]
        idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
        d = v[idx].mean(1)
        out[k] = {"value": float(v.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--retriever", default="e5", help="retriever used for the replay (states always come from --states-retriever)")
    ap.add_argument("--states-retriever", default="e5", help="whose logged trajectories and query attention define the states")
    ap.add_argument("--budget", type=int, default=64, help="B: additional history tokens (retriever tokenizer)")
    ap.add_argument("--tag", default="", help="write to results/ours/xr/e3_<tag>/ instead of results/ours/e3/")
    ap.add_argument("--demote", action="store_true", help="add the read-passage demotion conditions (dense or BM25)")
    ap.add_argument("--rerank", default="", help="cross-encoder model id; adds the RR-q / RR-Qq conditions")
    ap.add_argument("--attn-suffix", default="qattn", help="query-attention file suffix (qattn, or qattn_heads for selected heads)")
    ap.add_argument("--instructed", action="store_true", help="add B2r..B6r (AgentIR's instruction and reasoning format); last-token retrievers only")
    ap.add_argument("--native", default="", choices=["", "iter"], help="add the retriever's own trained input format (iter: N0..N7, ITER's i7)")
    ap.add_argument("--prev-queries", action="store_true", help="add B7 / B7q: the earlier sub-queries as the history (no attention needed)")
    ap.add_argument("--limit", type=int, default=0, help="first n test / dev trajectories (smoke runs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    d, device, t0 = a.dataset, get_device(), time.time()
    sr = a.states_retriever
    agg, attn = ROOT / "results/aggregated", ROOT / "results/ours/attention"
    root = ROOT / "results/ours" / (f"xr/e3_{a.tag}" if a.tag else "e3")
    if a.limit:
        root = root.with_name(root.name + "_smoke")
    root.mkdir(parents=True, exist_ok=True)
    test = read_jsonl(agg / f"{d}_test_{sr}_subquery.jsonl.gz")
    train = read_jsonl(agg / f"{d}_train_{sr}_subquery.jsonl.gz")
    dev_ids = dev_qids(r["qid"] for r in train)
    dev = [r for r in train if r["qid"] in dev_ids]
    del train
    if a.limit:
        test, dev = test[:a.limit], dev[:a.limit]

    def attn_file(part: str) -> Path:
        p = attn / f"{d}_{part}_{sr}.{a.attn_suffix}.jsonl"
        return p if p.exists() else Path(str(p) + ".gz")
    qa_test = {r["qid"]: r for r in read_jsonl(attn_file("test"))}
    qa_dev = {r["qid"]: r for r in read_jsonl(attn_file("dev"))}
    configs = sorted(next(t for r in qa_dev.values() for t in r["turns"])["configs"])

    cn = corpus_name(d)
    from transformers import AutoTokenizer
    from ..retrieval.encoders import REGISTRY
    conds = CONDS + (PREVQ if a.prev_queries else ()) + (INSTRUCTED if a.instructed else ()) + (NATIVE if a.native else ())
    wide = a.instructed or bool(a.native)
    if wide:
        assert a.retriever in REGISTRY and REGISTRY[a.retriever].pooling == "last", "--instructed / --native need an instruction-following retriever"
    assert not a.native or a.retriever.startswith(a.native), f"--native {a.native} is the input format of the {a.native}-* retrievers"
    # one query cache per retriever; a run with these inputs has many more and wider vectors, so it gets one per dataset and tag
    qcache = f"qcache_{a.retriever}_{d}{'_' + a.tag if a.tag else ''}.npz" if wide else f"qcache_{a.retriever}.npz"
    S = Searcher(a.retriever, DATA / cn, INDEX / cn, ROOT / "results/ours/e3" / qcache, device)
    L = Lengths(AutoTokenizer.from_pretrained(REGISTRY[a.retriever if a.retriever in REGISTRY else "e5"].hf_id))

    def run(states: list[dict], cond: str, exclude: bool = False) -> dict:
        texts = [s["x"][cond] for s in states]
        top = S.top(texts, 20, [s["shown"] for s in states] if exclude else None)
        return score_top(states, top, S.pid2row, [s["used"][cond] for s in states])

    # ---- development: choose the head set / entropy direction by B6's NewGoldRecall@3
    dev_states, dev_skip = build_states(dev, qa_dev, configs, L, a.budget, a.seed, a.instructed, a.native, a.prev_queries)
    dev_keys = ["B0", "B1", "B2", "B3", "B4"] + [f"B6|{c}" for c in configs]      # the only inputs scored on development
    S.prepare([s["x"][k] for s in dev_states for k in (dev_keys if wide else s["x"])])
    dev_scores = {c: {m: float(run(dev_states, f"B6|{c}")[m].mean()) for m in ("ngr3", "r3")} for c in configs}
    best = max(configs, key=lambda c: (dev_scores[c]["ngr3"], dev_scores[c]["r3"]))
    dev_base = {b: float(run(dev_states, b)["ngr3"].mean()) for b in ("B0", "B1", "B2", "B3", "B4")}
    print(f"[e3] {d}/{a.retriever} B={a.budget}: dev B6 NewGoldRecall@3 by config: " +
          ", ".join(f"{c} {v['ngr3']:.4f}" for c, v in dev_scores.items()) +
          f" -> {best}; dev baselines {json.dumps({k: round(v, 4) for k, v in dev_base.items()})}", flush=True)

    # ---- test states, fixed configuration
    states, skip = build_states(test, qa_test, [best], L, a.budget, a.seed, a.instructed, a.native, a.prev_queries)
    for s in states:
        for b in ("B5", "B6", "B5q", "B6q") + (("B5r", "B6r") if a.instructed else ()) + (("N7b6",) if a.native else ()):
            s["x"][b], s["used"][b] = s["x"].pop(f"{b}|{best}"), s["used"].pop(f"{b}|{best}")
    S.prepare([x for s in states for x in s["x"].values()])
    pq = {c: run(states, c) for c in conds}
    if a.demote:
        pq.update({f"{c}+D": run(states, c, exclude=True) for c in DEMOTED})
    if a.rerank:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(a.rerank, device=str(device), max_length=384)
        t1 = time.time()
        for X in ("B0", "B1", "B2", "B6"):
            first = S.top([s["x"][X] for s in states], 20)
            for name, qtext in (("q", lambda s: s["q"]), ("Qq", lambda s: f"{s['Q']} {s['q']}")):
                pairs = [(qtext(s), S.contents[r]) for s, row in zip(states, first) for r in row]
                sc = np.asarray(ce.predict(pairs, batch_size=256, show_progress_bar=False)).reshape(len(states), 20)
                order = np.argsort(-sc, axis=1)
                pq[f"RR-{name}({X})"] = score_top(states, np.take_along_axis(first, order, axis=1), S.pid2row, [s["used"][X] for s in states])
        print(f"[e3] reranked with {a.rerank} in {time.time() - t1:.0f}s", flush=True)
        del ce
    res = {"dataset": d, "retriever": a.retriever, "states_retriever": sr, "provenance": provenance(device),
           "protocol": {"budget": a.budget, "seed": a.seed, "format": "<Q> [SEP] <q> [SEP] <history>", "fraction": 0.6, "words_per_position": 3,
                        "demote": a.demote, "rerank": a.rerank, "attention_file_suffix": a.attn_suffix, "instructed": a.instructed, "native": a.native, "prev_queries": a.prev_queries},
           "development": {"B6_by_config": dev_scores, "chosen": best, "baselines_ngr3": dev_base, "states": len(dev_states), "skipped": dev_skip},
           "skipped": skip,
           "conditions": {c: {**bootstrap(v, n_boot=a.n_boot), **v["_meta"]} for c, v in pq.items()},
           "contrasts": {f"{cb} - {ca}": bootstrap(pq[ca], pq[cb], a.n_boot) for ca, cb in CONTRASTS if ca in pq and cb in pq}, "secs": None}
    rng = random.Random(a.seed)
    res["examples"] = [{"qid": s["qid"], "t": s["t"], "remaining_gold": len(s["remain"]), **{c: s["x"][c] for c in conds}}
                       for s in rng.sample(states, min(12, len(states)))]
    res["secs"] = round(time.time() - t0, 1)
    stem = d if a.retriever == "e5" else f"{d}_{a.retriever}"
    np.savez_compressed(root / f"per_question_{stem}.npz", **{f"{c}::{m}": pq[c][m] for c in pq for m in METRICS})
    np.savez_compressed(root / f"per_state_{stem}.npz", qid=np.array([s["qid"] for s in states]), t=np.array([s["t"] for s in states]),
                        n_remaining=np.array([len(s["remain"]) for s in states]),
                        **{f"{c}::{k}": v for c in pq for k, v in pq[c]["_state"].items()})
    (root / f"e3_{stem}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (root / f"TABLE1c_{stem}.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res))
    print(f"[e3] done in {res['secs']}s -> {root}", flush=True)
    return res


def markdown(res: dict) -> str:
    f = lambda x: f"{x['value']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"  # noqa: E731
    p, c0 = res["provenance"], res["conditions"]["B0"]
    names = {"B0": "B0 q only", "B1": "B1 Q + q", "B2": "B2 + current reasoning", "B3": "B3 + recent sentences", "B4": "B4 + random sentences",
             "B5": "B5 + attention keywords", "B6": "B6 + attention sentences", "B2q": "q + current reasoning (no Q)",
             "B3q": "q + recent sentences (no Q)", "B4q": "q + random sentences (no Q)", "B5q": "q + attention keywords (no Q)",
             "B6q": "q + attention sentences (no Q)", "B7": "B7 + earlier sub-queries", "B7q": "q + earlier sub-queries (no Q)", "B2r": "reasoning format: current reasoning + q",
             "B3r": "reasoning format: recent sentences + q", "B4r": "reasoning format: random sentences + q",
             "B5r": "reasoning format: attention keywords + q", "B6r": "reasoning format: attention sentences + q",
             "N0": "native: sub-query only", "N1": "native: question + sub-query", "N2": "native: + the turn's reasoning",
             "N3": "native: + earlier sub-queries", "N7": "native: reasoning + earlier sub-queries (trained input)",
             "N7b2": "native, reasoning slot = current reasoning at the budget", "N7b4": "native, reasoning slot = random sentences",
             "N7b6": "native, reasoning slot = attention sentences"}
    L = [f"### Table 1c — {res['dataset']}, retriever {res['retriever']} ({p['machine']}, {p['device']}, commit {p['commit']})", "",
         f"{c0['questions']} test questions, {c0['states']} states ({c0['states_with_remaining_gold']} with remaining gold, "
         f"{c0['questions_with_remaining_gold']} questions); B0 reproduces the logged top-3 on {c0['top3_equals_logged']:.1%} of states; "
         f"budget {res['protocol']['budget']} tokens; attention configuration chosen on development: `{res['development']['chosen']}`. "
         "+D = passages already shown are never returned; RR = top-20 re-ranked to top-3 by a cross-encoder. "
         "repeat = share of the top-3 that the agent had already been shown.", "",
         "| input | NewGoldRecall@3 | NewGoldHit@3 | Recall@3 | Recall@20 | repeat | added tokens |", "|---|---|---|---|---|---|---|"]
    for c, v in res["conditions"].items():
        L.append(f"| {names.get(c, c)} | {v['ngr3']['value']:.3f} [{v['ngr3']['ci95'][0]:.3f}, {v['ngr3']['ci95'][1]:.3f}] | {v['ngh3']['value']:.3f} | "
                 f"{v['r3']['value']:.3f} | {v['r20']['value']:.3f} | {v['repeat3']:.3f} | {v['mean_added_tokens']:.1f} |")
    L += ["", "| contrast (b − a) | Δ NewGoldRecall@3 | Δ NewGoldHit@3 | Δ Recall@3 | Δ Recall@20 |", "|---|---|---|---|---|"]
    L += [f"| {k} | {f(v['ngr3'])} | {f(v['ngh3'])} | {f(v['r3'])} | {f(v['r20'])} |" for k, v in res["contrasts"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
