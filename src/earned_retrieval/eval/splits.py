"""Development subsets carved out of the train split by question (docs/RQ1.md §"Dev split": 200 questions per
dataset for every hyper-parameter choice; proposal §3.5: "all choices use development data only").

The choice is deterministic: sort the qids, shuffle with a fixed seed, take the first n.  Every component that
needs development data (E1 layer / eta selection, E2 adapter early stopping, E3 lambda, ...) must call this so the
same questions are held out everywhere.
"""
from __future__ import annotations

import random
from collections.abc import Iterable

DEV_N = 200
DEV_SEED = 0


def dev_qids(qids: Iterable[str], n: int = DEV_N, seed: int = DEV_SEED) -> set[str]:
    ordered = sorted(set(qids))
    random.Random(seed).shuffle(ordered)
    return set(ordered[:n])
