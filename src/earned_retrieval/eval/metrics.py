"""Metrics from proposal Section 6: EM, F1, gold-evidence recall (per turn / per trajectory),
correct-but-unsupported rate, search turns; plus the faithful / lucky / wrong labelling used by RQ1.

EM/F1 normalisation follows Search-R1 (verl/utils/reward_score/qa_em.py), i.e. SQuAD normalisation.
"""
from __future__ import annotations

import json
import re
import string
from collections import Counter
from pathlib import Path


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def is_yes_no(answers: list[str]) -> bool:
    """Every gold answer is "yes" or "no": such a string says nothing about which passage holds the answer."""
    a = [normalize_answer(x) for x in answers or []]
    return bool(a) and all(x in ("yes", "no") for x in a)


def answer_in_text(answers: list[str], normalized_text: str) -> bool:
    """Does a gold answer string occur, as whole words, in a text that normalize_answer was already applied to?
    ("ten" is not found in "often".)  Used for answer-bearing passage labels and the answer-hit retrieval metric."""
    t = f" {normalized_text} "
    return any(f" {a} " in t for a in map(normalize_answer, answers or []) if a)


def em(pred: str | None, golds: list[str]) -> float:
    if pred is None:
        return 0.0
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds))


def f1(pred: str | None, golds: list[str]) -> float:
    if pred is None:
        return 0.0
    best = 0.0
    pt = normalize_answer(pred).split()
    for g in golds:
        gt = normalize_answer(g).split()
        common = Counter(pt) & Counter(gt)
        ns = sum(common.values())
        if ns == 0:
            continue
        pr, rc = ns / len(pt), ns / len(gt)
        best = max(best, 2 * pr * rc / (pr + rc))
    return best


def gold_recall(retrieved: set[str], gold: list[str]) -> float:
    return len(retrieved & set(gold)) / len(gold) if gold else 0.0


def label_trajectory(rec: dict, delta: float = 1.0) -> dict:
    """faithful(tau) <=> EM=1 and overlap(D_1..n, E_gold) >= delta (proposal Sec. 1).
    lucky  = EM=1 but overlap < delta (correct answer without the evidence);  wrong = EM=0."""
    golds = rec.get("answers") or []
    gold_ids = rec.get("gold_ids") or []
    retrieved_all = set(i for t in rec["turns"] for i in t.get("retrieved_ids", []))
    e = em(rec.get("answer"), golds)
    rec_traj = gold_recall(retrieved_all, gold_ids)
    per_turn = [gold_recall(set(t.get("retrieved_ids", [])), gold_ids) for t in rec["turns"] if t.get("sub_query")]
    if e == 1 and rec_traj >= delta:
        label = "faithful"
    elif e == 1:
        label = "lucky"
    else:
        label = "wrong"
    return {"em": e, "f1": f1(rec.get("answer"), golds), "recall_traj": rec_traj, "recall_turns": per_turn,
            "unsupported": float(e == 1 and rec_traj == 0.0), "n_search": rec.get("n_search", len(per_turn)),
            "label": label, "has_answer": float(rec.get("answer") is not None)}


def summarize(path: Path, delta: float = 1.0) -> dict:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(label_trajectory(json.loads(line), delta))
    n = len(rows)
    if n == 0:
        return {"n": 0}
    mean = lambda k: sum(r[k] for r in rows) / n  # noqa: E731
    out = {"n": n, "EM": mean("em"), "F1": mean("f1"), "Rec": mean("recall_traj"),
           "Rec_turn": sum(x for r in rows for x in r["recall_turns"]) / max(1, sum(len(r["recall_turns"]) for r in rows)),
           "Uns": mean("unsupported"), "turns": mean("n_search"), "has_answer": mean("has_answer")}
    n_correct = sum(r["em"] for r in rows)
    out["lucky_share_of_correct"] = (sum(r["label"] == "lucky" for r in rows) / n_correct) if n_correct else 0.0
    out["labels"] = dict(Counter(r["label"] for r in rows))
    return out


def paired_bootstrap(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0) -> dict:
    import random
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return {"mean_diff": sum(diffs) / n_boot, "ci95": (diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)]),
            "p_b_le_a": sum(d <= 0 for d in diffs) / n_boot}
