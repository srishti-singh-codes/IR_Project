"""Training steps and label conditions for the query adapter, following the vetted drafts in
research/papers/rq_drafts/ (rq1_draft.pdf §2, rq3_draft.pdf §1.2).  Equation numbers below refer to them.

One *step* = one search turn of a logged trajectory: retrieval input x_it, the passages shown D_it (weak positives
P_it = Unique(D_it), RQ1 eq. 3), the question's gold ids G_i, the trajectory's correctness C_i and annotated
evidence coverage e_i (eq. 5), the gold passages newly acquired at this step (G1, eq. 28), and, when the E1
attention file has a usable aligned record, the post-read attention density of each shown passage (RQ3 eq. 7).
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from ..eval.metrics import label_trajectory
from ..paths import open_text

INPUTS = ("Qq", "q")


def format_input(question: str, sub_query: str, mode: str = "Qq") -> str:
    """x_it = Format(Q_i, q_it) (RQ1 eq. 7).  "Qq" is the repo's Q ⊕ q convention ("<Q> [SEP] <q>", the E5 "query: "
    prefix is added by the encoder); "q" is the sub-query alone, the input the trajectories were collected with."""
    return f"{question} [SEP] {sub_query}" if mode == "Qq" else sub_query


def load_trajs(path: Path | str) -> list[dict]:
    with open_text(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_attention(path: Path | str | None) -> dict[tuple[str, int], dict]:
    """(qid, turn index) -> the turn record written by attention/teacher_forced.py."""
    out: dict[tuple[str, int], dict] = {}
    if not path:
        return out
    with open_text(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            for ti, t in enumerate(rec.get("turns") or []):
                if t and t.get("doc_ids"):
                    out[(rec["qid"], t.get("t", ti))] = t
    return out


def attention_density(turn: dict, layer: str = "24", eta: float = 1.0) -> list[float]:
    """ã(d) = a_mass(d) / |Ω(d)|^eta at one depth (RQ3 eq. 6-7); E1 selected layer 24, eta = 1 on the dev split."""
    a = turn["a"] if layer == "all" else turn["a_layers"][str(layer)]
    lens = turn.get("doc_tokens") or [1] * len(a)
    return [x / max(1, n) ** eta for x, n in zip(a, lens)]


def build_steps(trajs: list[dict], attention: dict | None = None, input_mode: str = "Qq", delta: float = 1.0,
                layer: str = "24", eta: float = 1.0) -> tuple[list[dict], list[dict]]:
    """Returns (trajectories, steps).  trajectory: qid, C, e, faithful, lucky.  step: traj (index), qid, t, x,
    shown (distinct ids in E5 rank order), gold (ids), new_gold (ids), att (density per shown passage or None)."""
    T, S = [], []
    for r in trajs:
        lab = label_trajectory(r, delta)
        gold = list(r.get("gold_ids") or [])
        T.append({"qid": r["qid"], "C": int(lab["em"] == 1.0), "e": lab["recall_traj"],
                  "faithful": lab["label"] == "faithful", "lucky": lab["label"] == "lucky", "gold": gold})
        seen: set[str] = set()
        for ti, t in enumerate(r["turns"]):
            shown = list(dict.fromkeys(t.get("retrieved_ids") or []))
            if not t.get("sub_query") or not shown:
                continue
            att = None
            at = (attention or {}).get((r["qid"], ti))
            if at is not None and at.get("has_next_step") and list(at["doc_ids"]) == list(t["retrieved_ids"]) \
                    and (layer == "all" or str(layer) in (at.get("a_layers") or {})):
                dens = dict(zip(at["doc_ids"], attention_density(at, layer, eta)))
                if all(math.isfinite(v) for v in dens.values()):
                    att = [dens[d] for d in shown]
            S.append({"traj": len(T) - 1, "qid": r["qid"], "t": ti,
                      "x": format_input(r["question"], t.get("retrieval_query") or t["sub_query"], input_mode),
                      "shown": shown, "gold": gold, "new_gold": [d for d in shown if d in set(gold) and d not in seen],
                      "att": att})
            seen.update(shown)
    return T, S


# ----------------------------------------------------------------------------- RQ3 teacher weights
def teacher(scores: list[float], Ta: float) -> list[float]:
    """p_att(p) = softmax(ã(p) / T_a) over the step's positives (RQ3 eq. 8); equal scores give uniform weights."""
    m = max(scores)
    w = [math.exp((s - m) / Ta) for s in scores]
    z = sum(w)
    return [x / z for x in w]


def mix(p: list[float], beta: float) -> list[float]:
    """y(p; beta) = (1 - beta) / |P| + beta * p(p) (RQ3 eq. 11)."""
    n = len(p)
    return [(1 - beta) / n + beta * x for x in p]


def reciprocal_rank(n: int) -> list[float]:
    """p_rank(p) ∝ 1 / r(p), r = the frozen E5 rank of the shown passage (RQ3 eq. 20)."""
    w = [1.0 / (i + 1) for i in range(n)]
    z = sum(w)
    return [x / z for x in w]


def fixed_permutation(y: list[float], qid: str, t: int, seed: int = 0) -> list[float]:
    """One permutation per turn from a recorded seed and the turn's identifiers, reused all training (RQ3 eq. 22)."""
    idx = list(range(len(y)))
    random.Random(f"{seed}:{qid}:{t}").shuffle(idx)
    return [y[j] for j in idx]
