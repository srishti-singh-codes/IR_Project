"""The history H_t = (r_1:t, q_1:t-1, D_1:t-1) of a logged trajectory as text units (research/papers/rq_drafts/
rq2_draft.pdf §1.1, 1.2.1, 1.2.3).  Shared by the attention extraction (which tokens are eligible sources, which
word a token belongs to) and by the replay (which complete sentences can be handed to the retriever).

Eligible source text: every reasoning segment up to and including the current one, the earlier sub-queries, and the
title and body of every passage shown at an earlier step.  The original question, the system prompt, the current
query and all formatting (<think>, <search>, <information>, "Doc i(Title: ", the closing parenthesis) are excluded.
"""
from __future__ import annotations

import re
from bisect import bisect_right

from ..attention.spans import DOC_RE, Span, TrajSpans

SENT_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
WORD_RE = re.compile(r"\S+")
STOPWORDS = frozenset("""a an the and or but if then else of to in on at by for with from into over under about as is are was were be been being
am do does did doing have has had having i me my we our you your he him his she her it its they them their this that these those there here
what which who whom whose when where why how not no nor so than too very can could should would will shall may might must also just only
need needs find search information question answer first next now let step based think""".split())


def _trim(raw: str, s: int, e: int) -> Span:
    while s < e and raw[s].isspace():
        s += 1
    while e > s and raw[e - 1].isspace():
        e -= 1
    return s, e


def _doc_parts(raw: str, span: Span) -> tuple[Span, Span]:
    """Split 'Doc i(Title: <title>) <body>' into (title, body) character spans; parentheses in the title are balanced."""
    s, e = span
    m = DOC_RE.match(raw, s)
    if not m:
        return (s, s), _trim(raw, s, e)
    i, depth = m.end(), 1
    while i < e and depth:
        depth += {"(": 1, ")": -1}.get(raw[i], 0)
        i += 1
    return _trim(raw, m.end(), i - 1 if depth == 0 else i), _trim(raw, i, e)


def segments(raw: str, spans: TrajSpans, k: int) -> list[dict]:
    """Source segments available before retrieval step k (index into spans.turns), in original order."""
    out = []
    for u in spans.turns[:k]:
        out.append({"type": "reasoning", "turn": u.t, "span": _trim(raw, *u.reasoning)})
        out.append({"type": "query", "turn": u.t, "span": _trim(raw, *u.sub_query)})
        for di, d in enumerate(u.docs):
            title, body = _doc_parts(raw, d)
            pid = u.doc_ids[di] if di < len(u.doc_ids) else None
            out.append({"type": "title", "turn": u.t, "span": title, "pid": pid})
            out.append({"type": "passage", "turn": u.t, "span": body, "pid": pid})
    cur = spans.turns[k]
    out.append({"type": "reasoning", "turn": cur.t, "span": _trim(raw, *cur.reasoning)})
    return [s for s in out if s["span"][1] > s["span"][0]]


def sentences(raw: str, segs: list[dict]) -> list[dict]:
    """Complete sentences of the history, in source order; a title or an earlier query is one unit."""
    out = []
    for si, seg in enumerate(segs):
        s, e = seg["span"]
        if seg["type"] in ("title", "query"):
            cuts = [(s, e)]
        else:
            cuts, a = [], s
            for m in SENT_SPLIT.finditer(raw, s, e):
                cuts.append((a, m.start()))
                a = m.end()
            cuts.append((a, e))
        for a, b in cuts:
            a, b = _trim(raw, a, b)
            if b > a:
                out.append({"span": (a, b), "text": raw[a:b], "type": seg["type"], "turn": seg["turn"], "seg": si})
    return out


def words(raw: str, segs: list[dict]) -> list[Span]:
    """Whitespace-delimited words of the eligible source text, as character spans in source order."""
    return [(m.start(), m.end()) for seg in segs for m in WORD_RE.finditer(raw, seg["span"][0], seg["span"][1])]


def is_content_word(text: str) -> bool:
    core = re.sub(r"^\W+|\W+$", "", text).lower()
    return bool(core) and any(c.isalnum() for c in core) and core not in STOPWORDS


def clean_word(text: str) -> str:
    return re.sub(r"^\W+|\W+$", "", text)


def token_words(offsets: list[tuple[int, int]], raw: str, word_spans: list[Span], lo: int, hi: int) -> list[int]:
    """For tokens lo..hi-1: index of the word that contains the token's first non-space character, or -1."""
    starts = [w[0] for w in word_spans]
    out = []
    for ti in range(lo, hi):
        s, e = offsets[ti]
        while s < e and raw[s].isspace():
            s += 1
        j = bisect_right(starts, s) - 1
        out.append(j if s < e and j >= 0 and s < word_spans[j][1] else -1)
    return out
