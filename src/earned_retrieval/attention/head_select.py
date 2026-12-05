"""Select attention heads on the development questions with the published head scores, then evaluate on the rest.

Head scores, from per-head document masses s_h(d) (head_scores.py):
  QR   (QRHead, eq. 2-4)  mean over development steps of the mass on the gold documents: sum_{d in gold} s_h(d)
  CoRe (CoRe heads, eq. 6) mean over development steps of exp(s_h(d+)/t) / (exp(s_h(d+)/t) + sum_{d-} exp(s_h(d-)/t)),
                           a softmax of the gold document against the step's non-gold ones (averaged over gold documents)
The top-K heads are kept (QRHead: K = 16 for models under 10B parameters; CoRe: about 1 % of the heads or fewer) and a
document's score is the mean of s_h(d) over them (QRHead eq. 5).  The null-query calibration of QRHead is not applied.

  --task passages (RQ3)  chooses method, K and the length exponent eta on development within-step AUC (the E1 criterion),
        reports held-out within-step AUC against the layer-24 average of the report, the retriever's rank and
        rank + heads, and writes an attention file whose a_layers["heads"] is the head-selected mass, so that
        `adapter.train --attention <file> --layer heads` reruns the RQ3 conditions with it.
  --task history  (RQ2)  writes the top-K head sets (QR and CoRe, K = 16 and 8) for `query_attention --heads`.

  uv run python -m earned_retrieval.attention.head_select --task passages --dataset hotpotqa
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..eval.splits import dev_qids
from ..paths import open_text
from .analysis import _auc

ROOT = Path(__file__).resolve().parents[3]
ATT = ROOT / "results/ours/attention"


def head_scores(mass: np.ndarray, gold: np.ndarray, valid: np.ndarray, t: float) -> dict[str, np.ndarray]:
    """mass [n, L, H, D] (NaN where padded), gold / valid [n, D] -> {"qr": [L, H], "core": [L, H]}"""
    m = np.nan_to_num(mass.astype(np.float64))
    g = gold & valid
    has_g = g.any(1)
    qr = (m * g[:, None, None, :]).sum(-1)[has_g].mean(0)
    mixed = has_g & (valid & ~gold).any(1)
    e = np.exp((m[mixed] - m[mixed].max(-1, keepdims=True)) / t) * valid[mixed][:, None, None, :]
    neg = (e * (~gold[mixed])[:, None, None, :]).sum(-1, keepdims=True)
    p = e / (e + neg + 1e-300)                                                   # each gold document against the non-gold ones
    core = ((p * g[mixed][:, None, None, :]).sum(-1) / g[mixed].sum(1)[:, None, None]).mean(0)
    return {"qr": qr, "core": core}


def top_heads(score: np.ndarray, k: int) -> list[tuple[int, int]]:
    flat = np.argsort(-score, axis=None)[:k]
    return [(int(i // score.shape[1]), int(i % score.shape[1])) for i in flat]


def doc_score(mass: np.ndarray, heads: list[tuple[int, int]], ntok: np.ndarray, eta: float) -> np.ndarray:
    s = np.mean([np.nan_to_num(mass[:, l, h, :].astype(np.float64)) for l, h in heads], axis=0)
    return s / np.maximum(1, ntok) ** eta


def step_auc(score: np.ndarray, gold: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """within-step AUC per row (NaN where the step has no gold or no non-gold document)"""
    out = np.full(len(score), np.nan)
    for i in range(len(score)):
        v = valid[i]
        y = gold[i][v]
        if 0 < y.sum() < len(y):
            out[i] = _auc(y.astype(bool), score[i][v])
    return out


def by_question(vals: np.ndarray, qid: np.ndarray) -> dict[str, float]:
    acc = defaultdict(list)
    for q, v in zip(qid, vals):
        if v == v:
            acc[q].append(v)
    return {q: float(np.mean(v)) for q, v in acc.items()}


def ci(v: np.ndarray, n_boot: int = 2000) -> dict:
    idx = np.random.default_rng(0).integers(0, len(v), size=(n_boot, len(v)))
    d = v[idx].mean(1)
    return {"value": float(v.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def logistic(X: np.ndarray, y: np.ndarray, iters: int = 50, l2: float = 1e-3) -> np.ndarray:
    Xb = np.hstack([np.ones((len(X), 1)), X])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ w))
        w -= np.linalg.solve(Xb.T @ (Xb * (p * (1 - p))[:, None]) + l2 * np.eye(len(w)), Xb.T @ (p - y) + l2 * w)
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["passages", "history"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--temps", type=float, nargs="+", default=[0.01, 0.1])
    a = ap.parse_args()
    d = a.dataset
    z = np.load(ATT / f"heads_{a.task}_{d}_e5.npz", allow_pickle=False)
    mass, gold, ntok, qid, tt = z["mass"], z["gold"], z["doc_tokens"], np.array([str(q) for q in z["qid"]]), z["t"]
    valid = np.arange(mass.shape[3])[None, :] < z["n_docs"][:, None]

    if a.task == "history":                                   # the file holds development steps only
        out = {"n_steps": int(len(qid)), "n_steps_with_gold": int((gold & valid).any(1).sum()), "sets": {}}
        for name, sc in (("qr", head_scores(mass, gold, valid, a.temps[0])["qr"]), ("core", head_scores(mass, gold, valid, a.temps[-1])["core"])):
            for k in (16, 8):
                out["sets"][f"{name}{k}"] = top_heads(sc, k)
        (ATT / f"heads_history_{d}_e5.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps({k: v[:6] for k, v in out["sets"].items()}), f"\nwrote {ATT / f'heads_history_{d}_e5.json'}")
        return

    with open_text(ROOT / f"results/aggregated/{d}_train_e5_subquery.jsonl.gz") as f:
        all_q = [json.loads(l)["qid"] for l in f if l.strip()]
    dev = dev_qids(all_q)
    is_dev = np.array([q in dev for q in qid])
    scores = {("qr", None): head_scores(mass[is_dev], gold[is_dev], valid[is_dev], 1.0)["qr"]}
    for t in a.temps:
        scores[("core", t)] = head_scores(mass[is_dev], gold[is_dev], valid[is_dev], t)["core"]
    table, best = [], None
    for (method, t), sc in scores.items():
        for k in a.ks:
            heads = top_heads(sc, k)
            for eta in (0.0, 1.0):
                auc = float(np.nanmean(step_auc(doc_score(mass[is_dev], heads, ntok[is_dev], eta), gold[is_dev], valid[is_dev])))
                row = {"method": method if t is None else f"{method}(t={t})", "k": k, "eta": eta, "dev_auc": auc, "heads": heads}
                table.append(row)
                if best is None or auc > best["dev_auc"]:
                    best = row
    ev = ~is_dev
    L = mass.shape[1]
    layer = (2 * L) // 3                                                       # the depth E1 selected (layer 24 of 36)
    slot = np.tile(np.arange(1, mass.shape[3] + 1), (len(qid), 1)).astype(float)
    s_heads = doc_score(mass, best["heads"], ntok, best["eta"])
    s_layer = doc_score(mass, [(layer, h) for h in range(mass.shape[2])], ntok, 1.0)

    def feats(s, sl):                                                           # slot dummies + step-standardised log score
        ls = np.log(np.maximum(s, 1e-12))
        zs = (ls - ls.mean(1, keepdims=True)) / (ls.std(1, keepdims=True) + 1e-9)
        return np.stack([(sl == 2).ravel(), (sl == 3).ravel(), zs.ravel()], 1).astype(float)
    w = logistic(feats(s_heads[is_dev], slot[is_dev]), gold[is_dev].ravel().astype(float))
    s_combo = (w[0] + feats(s_heads, slot) @ w[1:]).reshape(s_heads.shape)
    per_q = {n: by_question(step_auc(s[ev], gold[ev], valid[ev]), qid[ev])
             for n, s in (("layer24", s_layer), ("heads", s_heads), ("rank", -slot), ("rank+heads", s_combo))}
    qs = sorted(per_q["rank"])
    V = {n: np.array([per_q[n][q] for q in qs]) for n in per_q}
    res = {"dataset": d, "chosen": {k: best[k] for k in ("method", "k", "eta", "dev_auc", "heads")},
           "dev": [{k: r[k] for k in ("method", "k", "eta", "dev_auc")} for r in sorted(table, key=lambda r: -r["dev_auc"])[:12]],
           "eval": {**{n: ci(v) for n, v in V.items()}, "heads_minus_layer24": ci(V["heads"] - V["layer24"]),
                    "rank+heads_minus_rank": ci(V["rank+heads"] - V["rank"]), "n_questions": len(qs)},
           "layer_histogram_of_chosen_heads": {str(l): sum(1 for x, _ in best["heads"] if x == l) for l in sorted({x for x, _ in best["heads"]})}}
    (ATT / f"e1_heads_{d}_e5.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"chosen": {k: res["chosen"][k] for k in ("method", "k", "eta", "dev_auc")}, "eval": res["eval"],
                      "layers": res["layer_histogram_of_chosen_heads"]}, indent=1))

    # attention file for the adapter trainer: the E1 records with a_layers["heads"] = head-selected mass (eta applied there)
    raw_heads = doc_score(mass, best["heads"], ntok, 0.0)
    key = {(q, int(t)): raw_heads[i] for i, (q, t) in enumerate(zip(qid, tt))}
    src = ATT / f"{d}_train_e5.attn.jsonl"
    src = src if src.exists() else Path(str(src) + ".gz")
    n = 0
    with open_text(src) as f, open(ATT / f"{d}_train_e5.attn_heads.jsonl", "w", encoding="utf-8") as g:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            for turn in rec.get("turns") or []:
                v = key.get((rec["qid"], turn.get("t")))
                if v is not None and len(turn.get("doc_ids") or []) <= len(v):
                    turn.setdefault("a_layers", {})["heads"] = [float(x) for x in v[:len(turn["doc_ids"])]]
                    n += 1
                turn.pop("phi_top_tokens", None)
            g.write(json.dumps(rec) + "\n")
    print(f"wrote {ATT / f'{d}_train_e5.attn_heads.jsonl'} ({n} steps with head-selected attention; eta for training: {best['eta']})")


if __name__ == "__main__":
    main()
