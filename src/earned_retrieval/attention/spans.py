"""Locate the structural spans of a logged Search-R1 trajectory (`raw` field) in character and token space.

A trajectory string looks like
    <chat template / prompt ... Question: Q?\n ... <|im_start|>assistant\n>
    <think>r_1</think>\n<search>q_1</search>\n\n<information>Doc 1(Title: ..) ..\nDoc 2(..) ..\nDoc 3(..) ..\n</information>\n\n
    <think>r_2</think>\n<search>q_2</search> ... <think>r_n</think>\n<answer>A</answer>
The 3B-it v0.3 agent frequently emits "<think]" instead of "<think>", so tag matching is tolerant.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

Span = tuple[int, int]  # [start, end) in characters

SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL)
INFO_RE = re.compile(r"<information>(.*?)</information>", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
DOC_RE = re.compile(r"Doc (\d+)\(Title: ")
THINK_OPEN_RE = re.compile(r"<think[>\]]")
THINK_CLOSE_RE = re.compile(r"</think[>\]]")


@dataclass
class TurnSpans:
    t: int
    reasoning: Span            # r_t  (text before <search>, inside <think> if present)
    sub_query: Span            # q_t  (inside <search>…</search>)
    search_block: Span         # <search>…</search> incl. tags
    information: Span | None   # <information>…</information> incl. tags
    docs: list[Span] = field(default_factory=list)      # one per "Doc i(…)" entry, in slot order
    doc_ids: list[str] = field(default_factory=list)
    next_step: Span | None = None                        # generated tokens after </information> up to next </search> / </answer>
    history: Span = (0, 0)                               # s_t: everything generated before q_t
    next_reasoning: Span | None = None                   # r_{t+1}: the <think> text right after </information> (proposal's J_t source)


@dataclass
class TrajSpans:
    gen_start: int
    question: Span | None
    turns: list[TurnSpans]
    final_answer: Span | None


def _generation_start(raw: str) -> int:
    i = raw.rfind("<|im_start|>assistant\n")
    if i >= 0:
        return i + len("<|im_start|>assistant\n")
    j = raw.find("Question:")
    if j >= 0:
        k = raw.find("\n", j)
        return k + 1 if k >= 0 else j
    return 0


def _question_span(raw: str, gen_start: int, question: str | None) -> Span | None:
    if question:
        i = raw.find(question.strip().rstrip("?"), 0, gen_start)
        if i >= 0:
            end = raw.find("\n", i)
            return (i, end if end >= 0 else gen_start)
    j = raw.find("Question:", 0, gen_start)
    if j >= 0:
        end = raw.find("\n", j)
        return (j + len("Question:"), end if end >= 0 else gen_start)
    return None


def parse_char_spans(raw: str, retrieved_ids: list[list[str]] | None = None, question: str | None = None) -> TrajSpans:
    gen_start = _generation_start(raw)
    searches = [m for m in SEARCH_RE.finditer(raw, gen_start)]
    infos = [m for m in INFO_RE.finditer(raw, gen_start)]
    turns: list[TurnSpans] = []
    prev_end = gen_start
    for t, sm in enumerate(searches):
        # reasoning: text between previous block end and <search>, narrowed to <think>…</think> if present
        r0, r1 = prev_end, sm.start()
        seg = raw[r0:r1]
        mo = THINK_OPEN_RE.search(seg)
        mc = THINK_CLOSE_RE.search(seg)
        if mo:
            r0_, r1_ = r0 + mo.end(), (r0 + mc.start()) if mc and mc.start() > mo.end() else r1
            reasoning = (r0_, r1_)
        else:
            reasoning = (r0, r1)
        # information block following this search
        info = next((im for im in infos if im.start() >= sm.end()), None)
        info_span = (info.start(), info.end()) if info else None
        docs: list[Span] = []
        if info:
            body0, body1 = info.start(1), info.end(1)
            starts = [body0 + dm.start() for dm in DOC_RE.finditer(raw[body0:body1])]
            for i, s in enumerate(starts):
                e = starts[i + 1] if i + 1 < len(starts) else body1
                docs.append((s, e))
        ids = (retrieved_ids[t] if retrieved_ids and t < len(retrieved_ids) else [])[: len(docs)]
        # next-step tokens
        next_step = None
        if info:
            ns0 = info.end()
            nxt_search = searches[t + 1] if t + 1 < len(searches) else None
            nxt_ans = ANSWER_RE.search(raw, ns0)
            cands = [c for c in (nxt_search.end() if nxt_search else None, nxt_ans.end() if nxt_ans else None) if c]
            ns1 = min(cands) if cands else len(raw)
            if ns1 > ns0:
                next_step = (ns0, ns1)
        turns.append(TurnSpans(t, reasoning, (sm.start(1), sm.end(1)), (sm.start(), sm.end()), info_span, docs, ids,
                               next_step, (gen_start, sm.start())))
        prev_end = info.end() if info else sm.end()
    ans = None
    answers = list(ANSWER_RE.finditer(raw, gen_start))
    if answers:
        ans = (answers[-1].start(1), answers[-1].end(1))
    # r_{t+1}: the reasoning the agent wrote after reading turn t's passages (next turn's reasoning span, or, after the
    # last search, the <think> text between </information> and <answer>)
    for i, tu in enumerate(turns):
        if tu.information is None:
            continue
        if i + 1 < len(turns):
            tu.next_reasoning = turns[i + 1].reasoning
        else:
            r0 = tu.information[1]
            am = ANSWER_RE.search(raw, r0)
            r1 = am.start() if am else len(raw)
            tu.next_reasoning = _narrow_think(raw, r0, r1)
    return TrajSpans(gen_start, _question_span(raw, gen_start, question), turns, ans)


def _narrow_think(raw: str, r0: int, r1: int) -> Span | None:
    """Narrow [r0, r1) to the text inside <think>…</think> when the tags are present; None if empty."""
    seg = raw[r0:r1]
    mo = THINK_OPEN_RE.search(seg)
    mc = THINK_CLOSE_RE.search(seg)
    if mo:
        a = r0 + mo.end()
        b = (r0 + mc.start()) if mc and mc.start() > mo.end() else r1
    else:
        a, b = r0, r1
    return (a, b) if b > a else None


# ------------------------------------------------------------------ char -> token mapping
class TokenMap:
    """Maps character spans to token index ranges via a fast tokenizer's offset mapping."""

    def __init__(self, tokenizer, raw: str, max_len: int | None = None):
        enc = tokenizer(raw, return_offsets_mapping=True, add_special_tokens=False)
        self.input_ids = enc["input_ids"]
        self.offsets = enc["offset_mapping"]
        self.truncated = False
        if max_len and len(self.input_ids) > max_len:
            self.input_ids = self.input_ids[:max_len]
            self.offsets = self.offsets[:max_len]
            self.truncated = True
        self.n = len(self.input_ids)
        self.char_end = self.offsets[-1][1] if self.offsets else 0

    def span(self, cs: Span | None) -> tuple[int, int] | None:
        """Token range [a, b) covering char span [s, e); None if it is empty or beyond the truncation point."""
        if cs is None:
            return None
        s, e = cs
        if e <= s or s >= self.char_end:
            return None
        a = next((i for i, (ts, te) in enumerate(self.offsets) if te > s), None)
        if a is None:
            return None
        b = a
        for i in range(a, self.n):
            if self.offsets[i][0] < e:
                b = i + 1
            else:
                break
        return (a, b) if b > a else None
