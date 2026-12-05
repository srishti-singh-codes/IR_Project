"""E3 -> Table 1(c): retrieval-input conditions B0-B6 replayed on fixed, logged search states, frozen E5, no
training (research/papers/rq_drafts/rq2_draft.pdf; equation numbers refer to it).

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
from ..paths import DATA, INDEX, open_text
from ..retrieval.index import index_stem, load_corpus
from .sources import clean_word, segments, sentences

ROOT = Path(__file__).resolve().parents[3]
CONDS = ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "B2q", "B3q", "B4q", "B5q", "B6q")   # "q" suffix: same history, without Q
METRICS = ("ngr3", "ngh3", "r3", "r20")
CONTRASTS = [("B2", "B6"), ("B3", "B6"), ("B4", "B6"), ("B5", "B6"), ("B1", "B6"), ("B0", "B1"), ("B1", "B2"), ("B1", "B3"), ("B1", "B4"),
             ("B2q", "B6q"), ("B3q", "B6q"), ("B4q", "B6q"), ("B0", "B2q"), ("B0", "B3q"), ("B0", "B5q"), ("B0", "B6q")]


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


def build_states(trajs: list[dict], qattn: dict, configs: list[str], L: Lengths, budget: int, seed: int) -> tuple[list[dict], dict]:
    """One state per logged search step, with the raw material of every condition."""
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
                  "gold": list(rec["gold_ids"]), "remain": [g for g in rec["gold_ids"] if g not in shown],
                  "logged": list(turn.get("retrieved_ids") or []), "sents": sents, "att": att.get(k)}
            if st["att"] is None:
                skipped["no_attention"] += 1
            states.append(st)
            pending.extend(s["text"] for s in sents)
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
        st["x"] = {"B0": st["q"], "B1": fmt(st["Q"], st["q"]), **{c: fmt(st["Q"], st["q"], v) for c, v in ctx.items()}}
        for c, v in ctx.items():                      # the same selected history appended to the sub-query alone
            b, _, cfg = c.partition("|")
            st["x"][f"{b}q|{cfg}" if cfg else f"{b}q"] = f"{st['q']} [SEP] {v}" if v else st["q"]
            used[f"{b}q|{cfg}" if cfg else f"{b}q"] = used[c]
        st["used"] = {"B0": 0, "B1": 0, **used}
        del st["sents"]
    return states, skipped


@torch.no_grad()
def score_states(states: list[dict], cond: str, X, qrow, P, pid2row, device) -> dict:
    """Per-question vectors of the four metrics for one condition (questions with at least one state)."""
    top = topk_rows(X[torch.tensor([qrow[s["x"][cond]] for s in states], device=device)], P, 20).cpu().numpy()
    nq = max(s["qi"] for s in states) + 1
    acc = {m: np.zeros(nq) for m in METRICS}
    cnt, cnt_new = np.zeros(nq), np.zeros(nq)
    same = 0
    for s, row in zip(states, top):
        gold, rem = {pid2row[g] for g in s["gold"]}, {pid2row[g] for g in s["remain"]}
        t3, t20 = set(row[:3].tolist()), set(row.tolist())
        acc["r3"][s["qi"]] += len(t3 & gold) / len(gold)
        acc["r20"][s["qi"]] += len(t20 & gold) / len(gold)
        cnt[s["qi"]] += 1
        if rem:
            acc["ngr3"][s["qi"]] += len(t3 & rem) / len(rem)
            acc["ngh3"][s["qi"]] += float(bool(t3 & rem))
            cnt_new[s["qi"]] += 1
        same += t3 == {pid2row[d] for d in s["logged"] if d in pid2row}
    out = {"r3": acc["r3"][cnt > 0] / cnt[cnt > 0], "r20": acc["r20"][cnt > 0] / cnt[cnt > 0],
           "ngr3": acc["ngr3"][cnt_new > 0] / cnt_new[cnt_new > 0], "ngh3": acc["ngh3"][cnt_new > 0] / cnt_new[cnt_new > 0]}
    out["_meta"] = {"states": len(states), "states_with_remaining_gold": int(cnt_new.sum()), "questions": int((cnt > 0).sum()),
                    "questions_with_remaining_gold": int((cnt_new > 0).sum()), "top3_equals_logged": same / len(states),
                    "mean_added_tokens": float(np.mean([s["used"][cond] for s in states])),
                    "share_empty_context": float(np.mean([s["used"][cond] == 0 for s in states]))}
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
    ap.add_argument("--dataset", required=True, choices=["hotpotqa", "musique"])
    ap.add_argument("--retriever", default="e5")
    ap.add_argument("--budget", type=int, default=64, help="B: additional history tokens (retriever tokenizer)")
    ap.add_argument("--limit", type=int, default=0, help="first n test / dev trajectories (smoke runs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    d, device, t0 = a.dataset, get_device(), time.time()
    agg, attn = ROOT / "results/aggregated", ROOT / "results/ours/attention"
    root = ROOT / "results/ours" / ("e3_smoke" if a.limit else "e3")
    root.mkdir(parents=True, exist_ok=True)
    test = read_jsonl(agg / f"{d}_test_{a.retriever}_subquery.jsonl.gz")
    train = read_jsonl(agg / f"{d}_train_{a.retriever}_subquery.jsonl.gz")
    dev_ids = dev_qids(r["qid"] for r in train)
    dev = [r for r in train if r["qid"] in dev_ids]
    del train
    if a.limit:
        test, dev = test[:a.limit], dev[:a.limit]
    qa_test = {r["qid"]: r for r in read_jsonl(attn / f"{d}_test_{a.retriever}.qattn.jsonl")}
    qa_dev = {r["qid"]: r for r in read_jsonl(attn / f"{d}_dev_{a.retriever}.qattn.jsonl")}
    configs = sorted(next(t for r in qa_dev.values() for t in r["turns"])["configs"])

    corpus = load_corpus(DATA / "union" / "corpus.jsonl")
    emb_path = INDEX / "union" / (index_stem("union", corpus, a.retriever) + ".npy")
    pid2row = {c["id"]: i for i, c in enumerate(corpus)}
    del corpus
    P = torch.from_numpy(np.load(emb_path)).float().to(device)
    from transformers import AutoTokenizer
    from ..retrieval.encoders import REGISTRY
    L = Lengths(AutoTokenizer.from_pretrained(REGISTRY[a.retriever].hf_id))

    # ---- development: choose the head set / entropy direction by B6's NewGoldRecall@3
    dev_states, dev_skip = build_states(dev, qa_dev, configs, L, a.budget, a.seed)
    cache = root / f"qcache_{a.retriever}.npz"
    qrow, qemb = encode_queries([x for s in dev_states for x in s["x"].values()], cache, a.retriever)
    X = torch.from_numpy(qemb).float().to(device)
    dev_scores = {c: {m: float(score_states(dev_states, f"{b}|{c}", X, qrow, P, pid2row, device)[m].mean()) for m in ("ngr3", "r3")}
                  for c in configs for b in ("B6",)}
    best = max(configs, key=lambda c: (dev_scores[c]["ngr3"], dev_scores[c]["r3"]))
    dev_base = {b: float(score_states(dev_states, b, X, qrow, P, pid2row, device)["ngr3"].mean()) for b in ("B0", "B1", "B2", "B3", "B4")}
    print(f"[e3] {d}: dev B6 NewGoldRecall@3 by config: " + ", ".join(f"{c} {v['ngr3']:.4f}" for c, v in dev_scores.items()) +
          f" -> {best}; dev baselines {json.dumps({k: round(v, 4) for k, v in dev_base.items()})}", flush=True)

    # ---- test states, fixed configuration
    states, skip = build_states(test, qa_test, [best], L, a.budget, a.seed)
    for s in states:
        for b in ("B5", "B6", "B5q", "B6q"):
            s["x"][b], s["used"][b] = s["x"].pop(f"{b}|{best}"), s["used"].pop(f"{b}|{best}")
    qrow, qemb = encode_queries([x for s in states for x in s["x"].values()], cache, a.retriever)
    X = torch.from_numpy(qemb).float().to(device)
    pq = {c: score_states(states, c, X, qrow, P, pid2row, device) for c in CONDS}
    res = {"dataset": d, "retriever": a.retriever, "provenance": provenance(device),
           "protocol": {"budget": a.budget, "seed": a.seed, "format": "<Q> [SEP] <q> [SEP] <history>", "fraction": 0.6, "words_per_position": 3},
           "development": {"B6_by_config": dev_scores, "chosen": best, "baselines_ngr3": dev_base, "states": len(dev_states), "skipped": dev_skip},
           "skipped": skip,
           "conditions": {c: {**bootstrap(pq[c], n_boot=a.n_boot), **pq[c]["_meta"]} for c in CONDS},
           "contrasts": {f"{cb} - {ca}": bootstrap(pq[ca], pq[cb], a.n_boot) for ca, cb in CONTRASTS}, "secs": None}
    rng = random.Random(a.seed)
    res["examples"] = [{"qid": s["qid"], "t": s["t"], "remaining_gold": len(s["remain"]), **{c: s["x"][c] for c in CONDS}}
                       for s in rng.sample(states, min(12, len(states)))]
    res["secs"] = round(time.time() - t0, 1)
    np.savez_compressed(root / f"per_question_{d}.npz", **{f"{c}::{m}": pq[c][m] for c in CONDS for m in METRICS})
    (root / f"e3_{d}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (root / f"TABLE1c_{d}.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res))
    print(f"[e3] done in {res['secs']}s -> {root}", flush=True)
    return res


def markdown(res: dict) -> str:
    f = lambda x: f"{x['value']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"  # noqa: E731
    p, c0 = res["provenance"], res["conditions"]["B0"]
    names = {"B0": "B0 q only", "B1": "B1 Q + q", "B2": "B2 + current reasoning", "B3": "B3 + recent sentences", "B4": "B4 + random sentences",
             "B5": "B5 + attention keywords", "B6": "B6 + attention sentences", "B2q": "q + current reasoning (no Q)",
             "B3q": "q + recent sentences (no Q)", "B4q": "q + random sentences (no Q)", "B5q": "q + attention keywords (no Q)",
             "B6q": "q + attention sentences (no Q)"}
    L = [f"### Table 1c — {res['dataset']} ({p['machine']}, {p['device']}, commit {p['commit']})", "",
         f"{c0['questions']} test questions, {c0['states']} states ({c0['states_with_remaining_gold']} with remaining gold, "
         f"{c0['questions_with_remaining_gold']} questions); B0 reproduces the logged top-3 on {c0['top3_equals_logged']:.1%} of states; "
         f"budget {res['protocol']['budget']} tokens; attention configuration chosen on development: `{res['development']['chosen']}`.", "",
         "| input | NewGoldRecall@3 | NewGoldHit@3 | Recall@3 | Recall@20 | added tokens | empty context |", "|---|---|---|---|---|---|---|"]
    for c, v in res["conditions"].items():
        L.append(f"| {names[c]} | {v['ngr3']['value']:.3f} [{v['ngr3']['ci95'][0]:.3f}, {v['ngr3']['ci95'][1]:.3f}] | {v['ngh3']['value']:.3f} | "
                 f"{v['r3']['value']:.3f} | {v['r20']['value']:.3f} | {v['mean_added_tokens']:.1f} | {v['share_empty_context']:.1%} |")
    L += ["", "| contrast (b − a) | Δ NewGoldRecall@3 | Δ NewGoldHit@3 | Δ Recall@3 | Δ Recall@20 |", "|---|---|---|---|---|"]
    L += [f"| {k} | {f(v['ngr3'])} | {f(v['ngh3'])} | {f(v['r3'])} | {f(v['r20'])} |" for k, v in res["contrasts"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
