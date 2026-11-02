"""E1 go/no-go analysis (proposal §3.2 / §3.4 / §3.5, docs/TABLES.md Table 2).

Inputs : trajectory jsonl(.gz) (agent rollouts) + attention jsonl (teacher_forced.py)
Outputs: - lucky share of correct answers (RQ1 premise; coverage e = |U ∩ G| / |G| with delta = 1)
         - for the post-read attention signal (RQ3 premise), the proposal's selection on DEVELOPMENT questions
           (earned_retrieval.eval.splits.dev_qids: 200 per dataset) of the layer (floor(L/3), floor(L/2),
           floor(2L/3), all-layer mean) and the length exponent eta in {0, 1}, by within-step ROC-AUC on steps
           that contain both gold and non-gold passages; then, on the remaining (evaluation) questions:
             within-step AUC (mean over mixed steps)            <- the proposal's criterion
             pooled AUC, raw and position-debiased (per-slot mean subtracted)
             shuffled-within-step control (~0.5 by construction) and the rank-1 heuristic
           with question-level bootstrap intervals.
Verdict: pivot if lucky share < 5 %, or if the within-step AUC's 95 % interval includes 0.5.

Usage: python -m earned_retrieval.attention.analysis --traj X.jsonl.gz --attn X.attn.jsonl --out results/ours/attention/e1_X.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..eval.metrics import label_trajectory
from ..eval.splits import DEV_N, DEV_SEED, dev_qids
from ..paths import open_text


def _auc(y, s):
    """ROC-AUC as the Mann-Whitney statistic with average ranks for ties (identical to sklearn's
    roc_auc_score); nan unless both classes are present."""
    from scipy.stats import rankdata
    y, s = np.asarray(y, dtype=bool), np.asarray(s, dtype=float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def variants(turn: dict) -> dict[str, list[float]]:
    """Every (layer, eta) candidate for one step: 'all' plus each stored candidate depth, eta in {0, 1}."""
    out = {}
    lens = [max(1, L) for L in turn.get("doc_tokens", [1] * len(turn["a"]))]
    srcs = {"all": turn["a"], **{f"L{k}": v for k, v in (turn.get("a_layers") or {}).items()}}
    for name, a in srcs.items():
        out[f"{name}/eta0"] = list(a)
        out[f"{name}/eta1"] = [x / L for x, L in zip(a, lens)]
    return out


def collect(traj_path: Path, attn_path: Path) -> dict:
    with open_text(traj_path) as f:
        trajs = {r["qid"]: r for r in (json.loads(l) for l in f if l.strip())}
    rows = []  # one per (trajectory, turn, slot); "scores" holds every variant
    n_attn = 0
    for line in open(attn_path, encoding="utf-8"):
        at = json.loads(line)
        tr = trajs.get(at["qid"])
        if tr is None:
            continue
        n_attn += 1
        gold = set(tr.get("gold_ids", []))
        for turn in at["turns"]:
            if not turn.get("has_next_step") or not turn.get("doc_ids"):
                continue
            vs = variants(turn)
            for i, (d, slot) in enumerate(zip(turn["doc_ids"], turn["slots"])):
                rows.append({"qid": at["qid"], "t": turn["t"], "doc": d, "slot": slot, "gold": int(d in gold),
                             "scores": {k: v[i] for k, v in vs.items()}})
    return {"rows": rows, "trajs": trajs, "n_attn": n_attn}


def _groups(rows):
    g = defaultdict(list)
    for i, r in enumerate(rows):
        g[(r["qid"], r["t"])].append(i)
    return g


def _score_fn(key):
    """A score key names a stored variant; the two baselines are computed from the row itself:
    'baseline/position' = -slot (earlier passage scores higher), 'baseline/shuffled' = the variant's own values
    permuted within the step (~0.5 by construction, proposal §5.2)."""
    if key == "baseline/position":
        return lambda r: -float(r["slot"])
    return lambda r: r["scores"][key]


def step_aucs(rows, key, shuffle_seed: int | None = None) -> dict[str, list[float]]:
    """Per question: the ROC-AUC of every 'mixed' step (one that holds both a gold and a non-gold passage).
    With shuffle_seed the scores are permuted within each step (the shuffled-within-step control)."""
    f = _score_fn(key)
    rng = random.Random(shuffle_seed) if shuffle_seed is not None else None
    out = defaultdict(list)
    for (qid, _t), idx in _groups(rows).items():
        y = [rows[i]["gold"] for i in idx]
        if 0 < sum(y) < len(y):
            s = [f(rows[i]) for i in idx]
            if rng is not None:
                rng.shuffle(s)
            out[qid].append(_auc(y, s))
    return out


def within_step_auc(rows, key, shuffle_seed: int | None = None) -> tuple[float, int]:
    """Mean ROC-AUC over steps that contain both a gold and a non-gold passage; (nan, 0) if there is none."""
    aucs = [a for v in step_aucs(rows, key, shuffle_seed).values() for a in v]
    return (float(np.mean(aucs)) if aucs else float("nan")), len(aucs)


class _Arrays:
    """Column view of the rows for one score key, grouped by question (for the pooled bootstrap)."""

    def __init__(self, rows, key):
        qids = sorted({r["qid"] for r in rows})
        q_index = {q: i for i, q in enumerate(qids)}
        self.qids = qids
        self.q = np.fromiter((q_index[r["qid"]] for r in rows), dtype=np.int64, count=len(rows))
        self.slot = np.fromiter((r["slot"] for r in rows), dtype=np.int64, count=len(rows))
        self.gold = np.fromiter((r["gold"] for r in rows), dtype=bool, count=len(rows))
        f = _score_fn(key)
        self.score = np.fromiter((f(r) for r in rows), dtype=float, count=len(rows))
        order = np.argsort(self.q, kind="stable")
        bounds = np.searchsorted(self.q[order], np.arange(len(qids) + 1))
        self.rows_of_q = [order[bounds[i]:bounds[i + 1]] for i in range(len(qids))]

    def debiased_auc(self, sel) -> float:
        """Pooled AUC of (attention - per-slot mean attention) over the selected rows."""
        slot, score, gold = self.slot[sel], self.score[sel], self.gold[sel]
        means = np.bincount(slot, weights=score) / np.maximum(np.bincount(slot), 1)
        return _auc(gold, score - means[slot])


def pooled(rows, key, seed: int = 0) -> dict:
    if not rows:
        return {}
    slot_mean = defaultdict(list)
    for r in rows:
        slot_mean[r["slot"]].append(r["scores"][key])
    slot_mean = {k: float(np.mean(v)) for k, v in slot_mean.items()}
    y = [r["gold"] for r in rows]
    a = [r["scores"][key] for r in rows]
    a_deb = [r["scores"][key] - slot_mean[r["slot"]] for r in rows]
    rank1 = [1.0 if r["slot"] == 1 else 0.0 for r in rows]
    rng = random.Random(seed)
    shuf = list(a)
    for idx in _groups(rows).values():
        vals = [a[i] for i in idx]
        rng.shuffle(vals)
        for i, v in zip(idx, vals):
            shuf[i] = v
    return {"auc_attention": _auc(y, a), "auc_attention_debiased": _auc(y, a_deb),
            "auc_shuffled_control": _auc(y, shuf), "auc_rank1_heuristic": _auc(y, rank1),
            "slot_mean_attention": slot_mean}


def _percentiles(vals) -> list[float]:
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def bootstrap_ci(rows, key, n_boot: int = 1000, seed: int = 0) -> dict[str, list[float]]:
    """95 % intervals under resampling of QUESTIONS with replacement (paired, question-level, proposal §3.5) for
       within_step_auc        : the step AUCs are computed once; a resample is the mean over the resampled
                                questions' steps (exactly what within_step_auc returns on the resampled rows);
       auc_attention_debiased : recomputed per resample (the slot means move with the sample)."""
    arr = _Arrays(rows, key)
    per_q = step_aucs(rows, key)
    step_by_q = [np.asarray(per_q.get(q, []), dtype=float) for q in arr.qids]
    rng = np.random.default_rng(seed)
    n_q = len(arr.qids)
    ws, deb = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, n_q, size=n_q)
        aucs = np.concatenate([step_by_q[i] for i in pick]) if n_q else np.empty(0)
        if aucs.size:
            ws.append(float(aucs.mean()))
        v = arr.debiased_auc(np.concatenate([arr.rows_of_q[i] for i in pick]))
        if v == v:
            deb.append(v)
    return {"within_step_auc": _percentiles(ws), "auc_attention_debiased": _percentiles(deb)}


def run(traj_path: Path, attn_path: Path, out_json: Path, delta: float = 1.0, n_dev: int = DEV_N,
        n_boot: int = 1000) -> dict:
    c = collect(traj_path, attn_path)
    rows, trajs = c["rows"], c["trajs"]
    # --- RQ1 premise: label mix over every trajectory (uses only the rollouts, not the attention file)
    labels = {q: label_trajectory(tr, delta) for q, tr in trajs.items()}
    n = len(labels)
    n_correct = sum(l["em"] for l in labels.values())
    n_lucky = sum(l["label"] == "lucky" for l in labels.values())
    mix = {"EM=1": n_correct / n, "EM=1&Rec=1": sum(l["em"] == 1 and l["recall_traj"] >= 1 for l in labels.values()) / n,
           "EM=1&Rec<1": n_lucky / n,
           "EM=0&Rec=1": sum(l["em"] == 0 and l["recall_traj"] >= 1 for l in labels.values()) / n,
           "EM=0&Rec<1": sum(l["em"] == 0 and l["recall_traj"] < 1 for l in labels.values()) / n} if n else {}
    # --- RQ3 premise: development selection, then evaluation on the held-out questions
    dev = dev_qids(trajs.keys(), n_dev, DEV_SEED)
    dev_rows = [r for r in rows if r["qid"] in dev]
    ev_rows = [r for r in rows if r["qid"] not in dev]
    keys = sorted(rows[0]["scores"]) if rows else []
    dev_table = {k: within_step_auc(dev_rows, k) for k in keys}
    chosen = max(keys, key=lambda k: (dev_table[k][0] if dev_table[k][0] == dev_table[k][0] else -1)) if keys else None
    eval_table = {}
    for k in keys:
        ws, n_mixed = within_step_auc(ev_rows, k)
        eval_table[k] = {"within_step_auc": ws, "n_mixed_steps": n_mixed, **pooled(ev_rows, k)}
    ci = bootstrap_ci(ev_rows, chosen, n_boot) if chosen and ev_rows else {}
    baselines = {}
    if chosen and ev_rows:
        baselines = {"within_step_auc_position": within_step_auc(ev_rows, "baseline/position")[0],
                     "within_step_auc_shuffled": within_step_auc(ev_rows, chosen, shuffle_seed=0)[0],
                     "ci95_within_step_auc_position": bootstrap_ci(ev_rows, "baseline/position", n_boot)["within_step_auc"]}
    res = {
        "traj": str(traj_path), "attn": str(attn_path), "n_traj": n, "n_traj_with_attention": c["n_attn"],
        "delta": delta, "EM": (n_correct / n) if n else float("nan"),
        "n_correct": int(n_correct), "n_lucky": int(n_lucky),
        "lucky_share_of_correct": (n_lucky / n_correct) if n_correct else float("nan"),
        "label_mix": mix,
        "dev": {"n_questions": len(dev), "seed": DEV_SEED, "n_pairs": len(dev_rows),
                "within_step_auc_by_variant": {k: {"auc": v[0], "n_mixed_steps": v[1]} for k, v in dev_table.items()},
                "chosen_variant": chosen},
        "eval": {"n_questions": len({r["qid"] for r in ev_rows}), "n_pairs": len(ev_rows),
                 "n_steps": len(_groups(ev_rows)),
                 "gold_rate": float(np.mean([r["gold"] for r in ev_rows])) if ev_rows else float("nan"),
                 "by_variant": eval_table, "chosen": eval_table.get(chosen, {}), "ci95_chosen": ci,
                 "baselines": baselines},
    }
    pivot_lucky = (res["lucky_share_of_correct"] < 0.05) if n_correct else None
    lo = ci.get("within_step_auc", [float("nan"), float("nan")])[0]
    pivot_auc = (lo <= 0.5) if lo == lo else None
    res["verdict"] = {"pivot_on_lucky_share(<5%)": pivot_lucky, "pivot_on_auc(CI includes 0.5)": pivot_auc,
                      "go": (pivot_lucky is False) and (pivot_auc is False)}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(markdown(res))
    return res


def _f(v):
    return f"{v:.3f}" if isinstance(v, (int, float)) and v == v else "n/a"


def markdown(res: dict) -> str:
    mix = res.get("label_mix", {})
    lines = [f"**E1** `{Path(res['traj']).name}` — n_traj={res['n_traj']} (attention for {res['n_traj_with_attention']}), "
             f"EM={_f(res['EM'])}, lucky/correct={_f(res['lucky_share_of_correct'])} ({res['n_lucky']}/{res['n_correct']})",
             "", "| label | share |", "|---|---|"]
    lines += [f"| {k} | {100 * v:.1f} % |" for k, v in mix.items()]
    d, e = res["dev"], res["eval"]
    lines += ["", f"dev selection ({d['n_questions']} questions, within-step AUC on mixed steps):",
              "| variant | dev AUC | mixed steps |", "|---|---|---|"]
    for k, v in d["within_step_auc_by_variant"].items():
        mark = " **(chosen)**" if k == d["chosen_variant"] else ""
        lines.append(f"| {k}{mark} | {_f(v['auc'])} | {v['n_mixed_steps']} |")
    ch, ci, b = e.get("chosen", {}), e.get("ci95_chosen", {}), e.get("baselines", {})
    lines += ["", f"evaluation ({e['n_questions']} questions, {e['n_steps']} steps, {e['n_pairs']} pairs, gold rate {_f(e.get('gold_rate'))}), chosen variant `{d['chosen_variant']}`:",
              "| signal | AUC (gold passage) | 95 % CI |", "|---|---|---|",
              f"| within-step (proposal criterion) | {_f(ch.get('within_step_auc'))} | {_f(ci.get('within_step_auc', [float('nan')])[0])}–{_f(ci.get('within_step_auc', [0, float('nan')])[1])} |",
              f"| pooled raw a_t | {_f(ch.get('auc_attention'))} | |",
              f"| pooled position-debiased | {_f(ch.get('auc_attention_debiased'))} | {_f(ci.get('auc_attention_debiased', [float('nan')])[0])}–{_f(ci.get('auc_attention_debiased', [0, float('nan')])[1])} |",
              f"| pooled shuffled-within-step control | {_f(ch.get('auc_shuffled_control'))} | |",
              f"| pooled rank-1 heuristic | {_f(ch.get('auc_rank1_heuristic'))} | |",
              f"| within-step position baseline (-slot) | {_f(b.get('within_step_auc_position'))} | {_f(b.get('ci95_within_step_auc_position', [float('nan')])[0])}–{_f(b.get('ci95_within_step_auc_position', [0, float('nan')])[1])} |",
              f"| within-step shuffled control | {_f(b.get('within_step_auc_shuffled'))} | |",
              "", f"verdict: {json.dumps(res['verdict'])}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--attn", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--n-dev", type=int, default=DEV_N)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    run(Path(args.traj), Path(args.attn), Path(args.out), args.delta, args.n_dev, args.n_boot)


if __name__ == "__main__":
    main()
