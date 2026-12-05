"""Live (E4) versions of the replayed retrieval inputs that need no attention: B1 = "<Q> [SEP] <q_t>" and
B2 = B1 + the current reasoning r_t, whole sentences from its start, at most `budget` tokens of the retriever's
tokenizer (the same rule as history/replay.py, so a live run and its replay build the same string)."""
from __future__ import annotations

import threading

from .sources import SENT_SPLIT

LIVE_MODES = ("Qq", "Qq_reasoning")


class LiveInput:
    def __init__(self, retriever: str, budget: int = 64):
        from transformers import AutoTokenizer
        from ..retrieval.encoders import REGISTRY
        self.tok, self.budget, self.lock = AutoTokenizer.from_pretrained(REGISTRY[retriever].hf_id), budget, threading.Lock()

    def n_tokens(self, text: str) -> int:
        with self.lock:                                     # fast tokenizers are not safe across threads
            return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def build(self, mode: str, question: str, sub_query: str, reasoning: str | None = None) -> str:
        base = f"{question} [SEP] {sub_query}"
        if mode == "Qq" or not reasoning:
            return base
        kept, used = [], 0
        for s in (x.strip() for x in SENT_SPLIT.split(reasoning.strip())):
            n = self.n_tokens(s) if s else 0
            if s and used + n <= self.budget:
                kept.append(s)
                used += n
        return f"{base} [SEP] {' '.join(kept)}" if kept else base
