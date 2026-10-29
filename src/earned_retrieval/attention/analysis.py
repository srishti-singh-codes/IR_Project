"""E1 go/no-go analysis (proposal Table 2, E1).

Inputs : trajectory jsonl (agent rollouts) + attention jsonl (teacher_forced.py)
Outputs: lucky share of correct answers (RQ1 premise), AUC of a_t / position-debiased a'_t for predicting gold
         membership of retrieved passages (RQ3 premise), shuffled-attention control, rank-1 heuristic.
Verdict: pivot if lucky share < 5% or AUC ~ 0.5.

Usage: python -m earned_retrieval.attention.analysis --traj X.jsonl --attn X.attn.jsonl --out results/ours/attention/e1.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..eval.metrics import label_trajectory


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    if len(set(y.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def collect(traj_path: Path, attn_path: Path, score_key: str = "a") -> dict:
    trajs = {json.loads(l)["qid"]: json.loads(l) for l in open(traj_path, encoding="utf-8")}
    rows = []  # one per (trajectory, turn, slot)
    for line in open(attn_path, encoding="utf-8"):
        at = json.loads(line)
        tr = trajs.get(at["qid"])
        if tr is None:
            continue
        gold = set(tr.get("gold_ids", []))
        for turn in at["turns"]:
            if not turn.get("has_next_step") or not turn.get("doc_ids"):
                continue
            for d, s, slot in zip(turn["doc_ids"], turn[score_key], turn["slots"]):
                rows.append({"qid": at["qid"], "t": turn["t"], "doc": d, "score": s, "slot": slot, "gold": int(d in gold)})
    return {"rows": rows, "trajs": trajs}


def analyse(rows: list[dict], seed: int = 0) -> dict:
    if not rows:
        return {"n_pairs": 0}
    slot_mean = defaultdict(list)
    for r in rows:
        slot_mean[r["slot"]].append(r["score"])
    slot_mean = {k: float(np.mean(v)) for k, v in slot_mean.items()}
    y = [r["gold"] for r in rows]
    a = [r["score"] for r in rows]
    a_deb = [r["score"] - slot_mean[r["slot"]] for r in rows]
    rank1 = [1.0 if r["slot"] == 1 else 0.0 for r in rows]
    # shuffled control: permute scores within each (qid, t) group
    rng = random.Random(seed)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["qid"], r["t"])].append(i)
    shuf = list(a)
    for idx in groups.values():
        vals = [a[i] for i in idx]
        rng.shuffle(vals)
        for i, v in zip(idx, vals):
            shuf[i] = v
    gold_rate_by_slot = defaultdict(list)
    for r in rows:
        gold_rate_by_slot[r["slot"]].append(r["gold"])
    return {
        "n_pairs": len(rows), "n_turns": len(groups), "gold_rate": float(np.mean(y)),
        "auc_attention": _auc(y, a), "auc_attention_debiased": _auc(y, a_deb),
        "auc_shuffled_control": _auc(y, shuf), "auc_rank1_heuristic": _auc(y, rank1),
        "slot_mean_attention": slot_mean,
        "gold_rate_by_slot": {k: float(np.mean(v)) for k, v in gold_rate_by_slot.items()},
    }


def run(traj_path: Path, attn_path: Path, out_json: Path, delta: float = 1.0, score_key: str = "a") -> dict:
    c = collect(traj_path, attn_path, score_key)
    labels = [label_trajectory(tr, delta) for tr in c["trajs"].values()]
    n_correct = sum(l["em"] for l in labels)
    lucky = sum(l["label"] == "lucky" for l in labels)
    res = {
        "traj": str(traj_path), "attn": str(attn_path), "n_traj": len(labels), "score_key": score_key,
        "EM": float(np.mean([l["em"] for l in labels])) if labels else float("nan"),
        "n_correct": int(n_correct), "n_lucky": int(lucky),
        "lucky_share_of_correct": (lucky / n_correct) if n_correct else float("nan"),
        "attention": analyse(c["rows"]),
    }
    att = res["attention"]
    auc = att.get("auc_attention_debiased", float("nan"))
    pivot_lucky = res["lucky_share_of_correct"] < 0.05 if n_correct else None
    pivot_auc = (abs(auc - 0.5) < 0.05) if auc == auc else None
    res["verdict"] = {"pivot_on_lucky_share(<5%)": pivot_lucky, "pivot_on_auc(~0.5)": pivot_auc,
                      "go": (pivot_lucky is False) and (pivot_auc is False)}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(markdown(res))
    return res


def markdown(res: dict) -> str:
    att = res["attention"]
    lines = [f"**E1** `{Path(res['traj']).name}` — n_traj={res['n_traj']}, EM={res['EM']:.3f}, "
             f"lucky/correct={res['lucky_share_of_correct']:.3f} ({res['n_lucky']}/{res['n_correct']})",
             "", "| signal | AUC (gold passage) |", "|---|---|"]
    for k, lab in (("auc_attention", "a_t raw"), ("auc_attention_debiased", "a'_t position-debiased"),
                   ("auc_shuffled_control", "shuffled control"), ("auc_rank1_heuristic", "rank-1 heuristic")):
        v = att.get(k, float("nan"))
        lines.append(f"| {lab} | {v:.3f} |" if v == v else f"| {lab} | n/a |")
    lines += ["", f"pairs={att.get('n_pairs', 0)} turns={att.get('n_turns', 0)} gold_rate={att.get('gold_rate', float('nan')):.3f}",
              f"verdict: {json.dumps(res['verdict'])}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--attn", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--score-key", default="a", choices=["a", "a_norm"])
    args = ap.parse_args()
    run(Path(args.traj), Path(args.attn), Path(args.out), args.delta, args.score_key)


if __name__ == "__main__":
    main()
