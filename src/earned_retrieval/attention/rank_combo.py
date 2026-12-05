"""E1 follow-up (docs/IDEAS.md, 2 Nov): does post-read attention add to the retriever's own rank as a gold detector?

Within a step the retriever's rank separates gold from non-gold better than attention does (0.88 / 0.84 vs 0.75 /
0.71), so the claim RQ3 can make is "attention adds to rank".  This fits, on the 200 development questions, a logistic
model of gold on [slot = 2, slot = 3, z] where z is the step-standardised log attention density of the chosen variant,
and compares on the remaining questions the within-step ROC-AUC of rank alone (-slot), attention alone, and the
combination; AUCs are averaged within a question and then over questions, with a paired bootstrap over questions.

    uv run python -m earned_retrieval.attention.rank_combo --dataset hotpotqa
Output: results/ours/attention/rank_combo_<dataset>_e5.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..eval.splits import dev_qids
from .analysis import _auc, collect

ROOT = Path(__file__).resolve().parents[3]


def features(rows: list[dict], key: str) -> np.ndarray:
    """[n, 3]: slot == 2, slot == 3, and the log attention score standardised within its step."""
    z = np.zeros(len(rows))
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["qid"], r["t"])].append(i)
    for idx in groups.values():
        v = np.log(np.maximum([rows[i]["scores"][key] for i in idx], 1e-12))
        z[idx] = (v - v.mean()) / (v.std() + 1e-9)
    slot = np.array([r["slot"] for r in rows])
    return np.stack([(slot == 2).astype(float), (slot == 3).astype(float), z], 1), groups


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 50) -> np.ndarray:
    Xb = np.hstack([np.ones((len(X), 1)), X])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):                                   # Newton steps
        p = 1 / (1 + np.exp(-Xb @ w))
        H = Xb.T @ (Xb * (p * (1 - p))[:, None]) + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, Xb.T @ (p - y) + l2 * w)
    return w


def question_aucs(rows, groups, score: np.ndarray) -> dict[str, float]:
    per_q = defaultdict(list)
    y = np.array([r["gold"] for r in rows])
    for (qid, _), idx in groups.items():
        yy = y[idx]
        if 0 < yy.sum() < len(idx):                         # steps with both gold and non-gold passages
            per_q[qid].append(_auc(yy.astype(bool), score[idx]))
    return {q: float(np.mean(v)) for q, v in per_q.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["hotpotqa", "musique"])
    ap.add_argument("--variant", default="L24/eta1", help="attention variant chosen in E1")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    d = a.dataset
    attn = ROOT / "results/ours/attention" / f"{d}_train_e5.attn.jsonl"
    if not attn.exists():
        import gzip
        import shutil
        with gzip.open(str(attn) + ".gz", "rb") as src, open(attn, "wb") as dst:   # analysis.collect reads plain jsonl
            shutil.copyfileobj(src, dst)
    c = collect(ROOT / "results/aggregated" / f"{d}_train_e5_subquery.jsonl.gz", attn)
    dev = dev_qids(c["trajs"].keys())
    dev_rows = [r for r in c["rows"] if r["qid"] in dev]
    ev_rows = [r for r in c["rows"] if r["qid"] not in dev]
    Xd, _ = features(dev_rows, a.variant)
    w = fit_logistic(Xd, np.array([r["gold"] for r in dev_rows], dtype=float))
    Xe, groups = features(ev_rows, a.variant)
    scores = {"rank": -np.array([float(r["slot"]) for r in ev_rows]), "attention": Xe[:, 2], "rank+attention": w[0] + Xe @ w[1:]}
    aucs = {k: question_aucs(ev_rows, groups, s) for k, s in scores.items()}
    qids = sorted(aucs["rank"])
    V = {k: np.array([aucs[k][q] for q in qids]) for k in aucs}
    idx = np.random.default_rng(0).integers(0, len(qids), size=(a.n_boot, len(qids)))
    ci = lambda v: [float(x) for x in np.percentile(v[idx].mean(1), [2.5, 97.5])]  # noqa: E731
    res = {"dataset": d, "variant": a.variant, "weights": {"intercept": w[0], "slot2": w[1], "slot3": w[2], "z_attention": w[3]},
           "n_dev_rows": len(dev_rows), "n_eval_questions": len(qids),
           "within_step_auc": {k: {"value": float(V[k].mean()), "ci95": ci(V[k])} for k in V},
           "rank+attention_minus_rank": {"value": float((V["rank+attention"] - V["rank"]).mean()), "ci95": ci(V["rank+attention"] - V["rank"])}}
    out = ROOT / "results/ours/attention" / f"rank_combo_{d}_e5.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
