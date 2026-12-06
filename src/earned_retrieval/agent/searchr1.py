"""Frozen Search-R1 agent rollouts with full trajectory logging. Runs on CUDA, MPS and CPU.

Mirrors third_party/Search-R1/infer.py (prompt, stop sequences, <information> template) but:
  * batches questions, records every turn (reasoning r_t, sub-query q_t, retrieved ids D_t, answer A),
  * calls the retriever in-process (no HTTP) or via a Search-R1-compatible /retrieve server,
  * supports the Table 1(c) input conditions: subquery | +past_queries | +reasoning | ... (history modes),
  * optional "exclude read passages" (hard M_t penalty).
Trajectories are written as jsonl so the attention pass (attention/), labelling (eval/) and adapter training
(adapter/) can replay them without re-running the agent.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests
import torch
import transformers

from ..data.build_corpus import SEARCH_R1_PROMPT
from ..device import get_device, get_dtype, empty_cache

DEFAULT_AGENT = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3"
STOP_SEQS = ["</search>", " </search>", "</search>\n", " </search>\n", "</search>\n\n", " </search>\n\n", "</answer>"]
INFO_TEMPLATE = "\n\n{output_text}<information>{search_results}</information>\n\n"
HISTORY_MODES = ("subquery", "past_queries", "reasoning", "Qq", "Qq_reasoning", "attention", "attention_penalty", "oracle")


@dataclass
class Turn:
    reasoning: str
    sub_query: str | None
    retrieved_ids: list[str] = field(default_factory=list)
    retrieval_query: str | None = None


@dataclass
class Trajectory:
    qid: str
    question: str
    turns: list[Turn]
    answer: str | None
    raw: str
    n_search: int
    stopped: str  # eos | max_turns | max_tokens


class StopOnSequence(transformers.StoppingCriteria):
    """String-level stop: decode the last few generated tokens and stop once '</search>' appears.
    (Token-id matching, as in Search-R1/infer.py, misses merged tokens such as '>\n\n' and lets the agent run on.)"""

    def __init__(self, seqs, tok, window: int = 8):
        self.tok, self.window = tok, window
        self.strings = sorted({s.strip() for s in seqs})

    def __call__(self, input_ids, scores, **kw):
        tail = self.tok.decode(input_ids[0, -self.window:], skip_special_tokens=False)
        return any(s in tail for s in self.strings)


def _last(pattern, text):
    m = re.findall(pattern, text, re.DOTALL)
    return m[-1].strip() if m else None


def passages_to_string(hits: list[dict]) -> str:
    s = ""
    for i, h in enumerate(hits):
        c = h["document"]["contents"]
        title, text = c.split("\n")[0], "\n".join(c.split("\n")[1:])
        s += f"Doc {i + 1}(Title: {title}) {text}\n"
    return s


class Retriever:
    """Either an in-process index (BM25Index / DenseIndex) or an HTTP /retrieve endpoint."""

    def __init__(self, index=None, url: str | None = None, topk: int = 3):
        self.index, self.url, self.topk = index, url, topk

    def __call__(self, query, question=None, reasoning=None, past_queries=None, exclude=None, verbatim=False):
        """verbatim=True: `query` is the complete retriever input (history/live.py); it is encoded as it is."""
        if verbatim:
            if self.url:
                raise ValueError("history modes Qq / Qq_reasoning need the in-process index")
            return self.index.search([query], topk=self.topk, exclude=[set(exclude or [])])[0]
        if self.url:
            payload = {"queries": [query], "topk": self.topk, "return_scores": True, "questions": [question],
                       "reasonings": [reasoning], "past_queries": [past_queries or []],
                       "exclude_ids": [sorted(exclude or [])]}
            return requests.post(self.url, json=payload, timeout=600).json()["result"][0]
        q = query
        if hasattr(self.index, "encoder"):
            q = self.index.encoder.format_query(query, question=question, reasoning=reasoning, past_queries=past_queries)
        return self.index.search([q], topk=self.topk, exclude=[set(exclude or [])])[0]


class SearchR1Agent:
    """The frozen agent loop. Token generation is delegated to an engine (agent/engines.py):
    transformers (in-process HF), openai (vllm-metal / vLLM server), mlx (in-process on Apple Silicon)."""

    def __init__(self, model_id: str = DEFAULT_AGENT, device=None, dtype: str = "auto",
                 max_new_tokens: int = 512, max_turns: int = 4, temperature: float = 0.0, seed: int = 0,
                 engine: str = "transformers", engine_url: str = "", engine_model: str = "", model_path: str = ""):
        from .engines import GenConfig, make_generator
        self.device = device or get_device()
        self.dtype = get_dtype(self.device, dtype)
        self.tok = transformers.AutoTokenizer.from_pretrained(model_id)  # chat template + token counts, all engines
        self.max_new_tokens, self.max_turns, self.temperature, self.seed = max_new_tokens, max_turns, temperature, seed
        cfg = GenConfig(max_new_tokens=max_new_tokens, temperature=temperature, seed=seed)
        self.gen = make_generator(engine, model_id, cfg, device=self.device, dtype=self.dtype, tok=self.tok,
                                  server_url=engine_url, server_model=engine_model, model_path=model_path)
        self.engine = engine

    def build_prompt(self, question: str) -> str:
        q = question.strip()
        if not q.endswith("?"):
            q += "?"
        p = SEARCH_R1_PROMPT.format(question=q)
        if self.tok.chat_template:
            p = self.tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
        return p

    def _generate(self, prompt: str) -> tuple[str, bool]:
        return self.gen.generate(prompt)

    def run(self, qid: str, question: str, retriever: Retriever, history_mode: str = "subquery",
            exclude_read: bool = False, gold_ids: list[str] | None = None, block_gold: bool = False,
            empty_search: bool = False) -> Trajectory:
        prompt = self.build_prompt(question)
        turns, read, past_q, stopped = [], set(), [], "max_turns"
        blocked = set(gold_ids or []) if block_gold else set()     # evidence-blocked condition: gold is never returned
        for t in range(self.max_turns + 1):
            text, is_eos = self._generate(prompt)
            # the released 3B-it v0.3 agent writes "<think]" about 80 % of the time (same on every engine)
            reasoning = _last(r"<think[>\]](.*?)</think>", text) or text.strip()
            if "</answer>" in text:
                is_eos = True  # the released agent sometimes keeps generating after its answer; stop there
            if is_eos or t == self.max_turns:
                turns.append(Turn(reasoning, None))
                stopped = "eos" if is_eos else "max_turns"
                prompt += text
                break
            sq = _last(r"<search>(.*?)</search>", text)
            if sq is None:
                turns.append(Turn(reasoning, None))
                stopped = "max_tokens"
                prompt += text
                break
            kw = {}
            if history_mode in ("past_queries",):
                kw["past_queries"] = list(past_q)
            if history_mode in ("reasoning",):
                kw["reasoning"] = reasoning
            if history_mode in ("oracle",) and gold_ids:
                kw["question"] = question  # oracle selection is implemented in history/ at replay time
            if hasattr(retriever, "index") and getattr(getattr(retriever.index, "encoder", None), "name", "") == "agentic-r":
                kw["question"] = question
            rq = sq
            if empty_search:           # closed-book condition: every search comes back empty (<information></information>)
                hits = []
            elif history_mode in ("Qq", "Qq_reasoning"):
                rq = retriever.live_input.build(history_mode, question, sq, reasoning)
                hits = retriever(rq, exclude=(read | blocked) if exclude_read else (blocked or None), verbatim=True)
            else:
                hits = retriever(sq, exclude=(read | blocked) if exclude_read else (blocked or None), **kw)
                enc = getattr(getattr(retriever, "index", None), "encoder", None)
                if enc is not None and hasattr(enc, "format_query"):
                    rq = enc.format_query(sq, **kw)          # log the text the retriever actually encoded
            ids_ = [h["document"]["id"] for h in hits]
            read.update(ids_)
            past_q.append(sq)
            turns.append(Turn(reasoning, sq, ids_, rq))
            prompt += INFO_TEMPLATE.format(output_text=text, search_results=passages_to_string(hits))
        answer = _last(r"<answer>(.*?)</answer>", prompt)
        return Trajectory(qid, question, turns, answer, prompt, sum(1 for u in turns if u.sub_query), stopped)


class _Locked:
    """Serialises calls to an in-process retriever when several agent threads share it (MPS/CUDA ops are not
    thread-safe across Python threads; retrieval is a few ms, so the lock costs nothing)."""

    def __init__(self, inner):
        self.inner, self.lock = inner, threading.Lock()
        self.index = getattr(inner, "index", None)
        self.live_input = getattr(inner, "live_input", None)

    def __call__(self, *a, **kw):
        with self.lock:
            return self.inner(*a, **kw)


class _Progress:
    """One plain line per finished question (works in log files and `tee`, unlike tqdm's carriage returns):
    [12/125] 5a7d5c17 em=1 rec=1.00 turns=2 12.6s | EM 0.583 Rec 0.875 | 3.1 min elapsed, ETA 24.8 min"""

    def __init__(self, total: int, done_before: int, label: str):
        self.total, self.done_before, self.label = total, done_before, label
        self.n = self.em = self.rec = 0.0
        self.secs: list[float] = []
        self.slow = 0
        self.t0 = time.time()
        self.lock = threading.Lock()
        print(f"[rollout] {label}: {total} to do ({done_before} already in file)", flush=True)

    def step(self, rec: dict, lab: dict) -> None:
        with self.lock:
            self.n += 1
            self.em += lab["em"]
            self.rec += lab["recall_traj"]
            el = time.time() - self.t0
            eta = el / self.n * (self.total - self.n)
            self.secs.append(rec["secs"])
            med = sorted(self.secs)[len(self.secs) // 2]
            flag = ""
            if len(self.secs) >= 5 and med > 0 and rec["secs"] > 5 * med:
                self.slow += 1
                flag = f"  ⚠ {rec['secs'] / med:.0f}x median (machine asleep or server stalled?)"
            print(f"[{int(self.n)}/{self.total}] {rec['qid'][:8]} em={int(lab['em'])} rec={lab['recall_traj']:.2f} "
                  f"turns={rec['n_search']} {rec['secs']:.1f}s | EM {self.em / self.n:.3f} Rec {self.rec / self.n:.3f} "
                  f"| {el / 60:.1f} min elapsed, ETA {eta / 60:.1f} min{flag}", flush=True)

    def close(self) -> None:
        el = time.time() - self.t0
        med = sorted(self.secs)[len(self.secs) // 2] if self.secs else 0
        print(f"[rollout] {self.label}: done {int(self.n)}/{self.total} in {el / 60:.1f} min "
              f"({el / max(1, self.n):.1f} s/q wall-clock, median record {med:.1f} s); "
              f"EM {self.em / max(1, self.n):.3f} Rec {self.rec / max(1, self.n):.3f}"
              + (f"; {self.slow} question(s) > 5x median: timings of this run are NOT usable for the cost table" if self.slow else ""),
              flush=True)


def run_dataset(agent: SearchR1Agent, retriever: Retriever, examples: list[dict], out_path: Path,
                history_mode: str = "subquery", exclude_read: bool = False, resume: bool = True,
                meta: dict | None = None, workers: int = 1, block_gold: bool = False,
                empty_search: bool = False) -> list[Trajectory]:
    """Append one json record per question to out_path (resumable by qid). `meta` (machine / engine / commit /
    chunk …, see paths.run_meta) is merged into every record so merged chunk results stay attributable.
    `workers > 1` runs that many questions concurrently; only meaningful for a server engine (openai), where the
    server batches them. Records are then written in completion order (the aggregator merges by qid)."""
    from ..eval.metrics import label_trajectory
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if resume and out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            first = None
            for l in f:
                r = json.loads(l)
                first = first or r
                done.add(r["qid"])
        want = (meta or {}).get("corpus_tag")
        have = first.get("corpus_tag") if first else None
        if done and want and have != want and not os.environ.get("ER_ALLOW_CORPUS_MISMATCH"):
            raise RuntimeError(f"{out_path} holds {len(done)} records from corpus {have!r} but this run uses {want!r}: "
                               f"retrieval differs between corpora, so they must not be mixed. Move the file to "
                               f"results/archive/<old corpus tag>/ (or set ER_ALLOW_CORPUS_MISMATCH=1 to force).")
    todo = [ex for ex in examples if ex["id"] not in done]
    if workers > 1 and not agent.gen.supports_concurrency:
        print(f"[rollout] engine {agent.engine} runs single-stream; ignoring --workers {workers}")
        workers = 1
    if workers > 1:
        retriever = _Locked(retriever)
    label = f"{out_path.parent.name}/{out_path.stem} {history_mode} engine={agent.engine}" + (f" x{workers}" if workers > 1 else "")
    prog = _Progress(len(todo), len(done), label)
    trajs, wlock = [], threading.Lock()

    failed = []

    def one(ex):
        t0 = time.time()
        try:
            tr = agent.run(ex["id"], ex["question"], retriever, history_mode, exclude_read, ex.get("gold_ids"), block_gold,
                           empty_search)
        except Exception as e:  # noqa: BLE001 - log, skip, retry on the next resume
            failed.append(ex["id"])
            print(f"[error] {ex['id']}: {type(e).__name__}: {str(e)[:200]} (skipped; rerun the command to retry)", flush=True)
            return None
        rec = {"qid": tr.qid, "question": tr.question, "answer": tr.answer, "n_search": tr.n_search,
               "stopped": tr.stopped, "turns": [vars(u) for u in tr.turns], "raw": tr.raw,
               "gold_ids": ex.get("gold_ids", []), "answers": ex.get("answers", []),
               "history_mode": history_mode, "exclude_read": exclude_read, "block_gold": block_gold,
               "empty_search": empty_search, "secs": round(time.time() - t0, 1),
               **(meta or {})}
        with wlock:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            trajs.append(tr)
        prog.step(rec, label_trajectory(rec))
        if workers == 1:
            empty_cache(agent.device)
        return tr

    if workers == 1:
        for ex in todo:
            one(ex)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, todo))
    prog.close()
    if failed:
        print(f"[rollout] {len(failed)} question(s) failed and are NOT in the file: {failed[:10]}{' …' if len(failed) > 10 else ''}",
              flush=True)
    return trajs
