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
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests
import torch
import transformers
from tqdm import tqdm

from ..data.build_corpus import SEARCH_R1_PROMPT
from ..device import get_device, get_dtype, empty_cache

DEFAULT_AGENT = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3"
STOP_SEQS = ["</search>", " </search>", "</search>\n", " </search>\n", "</search>\n\n", " </search>\n\n", "</answer>"]
INFO_TEMPLATE = "\n\n{output_text}<information>{search_results}</information>\n\n"
HISTORY_MODES = ("subquery", "past_queries", "reasoning", "attention", "attention_penalty", "oracle")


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

    def __call__(self, query, question=None, reasoning=None, past_queries=None, exclude=None):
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
    def __init__(self, model_id: str = DEFAULT_AGENT, device=None, dtype: str = "auto",
                 max_new_tokens: int = 512, max_turns: int = 4, temperature: float = 0.0, seed: int = 0):
        self.device = device or get_device()
        self.dtype = get_dtype(self.device, dtype)
        self.tok = transformers.AutoTokenizer.from_pretrained(model_id)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=self.dtype).to(self.device).eval()
        self.eos = [151645, 151643]  # Qwen2.5 <|im_end|>, <|endoftext|>
        self.stop = transformers.StoppingCriteriaList([StopOnSequence(STOP_SEQS, self.tok)])
        self.max_new_tokens, self.max_turns, self.temperature, self.seed = max_new_tokens, max_turns, temperature, seed

    def build_prompt(self, question: str) -> str:
        q = question.strip()
        if not q.endswith("?"):
            q += "?"
        p = SEARCH_R1_PROMPT.format(question=q)
        if self.tok.chat_template:
            p = self.tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
        return p

    @torch.no_grad()
    def _generate(self, prompt: str) -> tuple[str, bool]:
        ids = self.tok.encode(prompt, return_tensors="pt").to(self.device)
        gen_kw = dict(max_new_tokens=self.max_new_tokens, stopping_criteria=self.stop, pad_token_id=self.tok.eos_token_id)
        if self.temperature > 0:
            torch.manual_seed(self.seed)
            gen_kw.update(do_sample=True, temperature=self.temperature)
        else:
            gen_kw.update(do_sample=False)
        out = self.model.generate(ids, attention_mask=torch.ones_like(ids), **gen_kw)
        new = out[0][ids.shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True), out[0][-1].item() in self.eos

    def run(self, qid: str, question: str, retriever: Retriever, history_mode: str = "subquery",
            exclude_read: bool = False, gold_ids: list[str] | None = None) -> Trajectory:
        prompt = self.build_prompt(question)
        turns, read, past_q, stopped = [], set(), [], "max_turns"
        for t in range(self.max_turns + 1):
            text, is_eos = self._generate(prompt)
            reasoning = _last(r"<think>(.*?)</think>", text) or text.strip()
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
            hits = retriever(sq, exclude=read if exclude_read else None, **kw)
            ids_ = [h["document"]["id"] for h in hits]
            read.update(ids_)
            past_q.append(sq)
            turns.append(Turn(reasoning, sq, ids_, sq))
            prompt += INFO_TEMPLATE.format(output_text=text, search_results=passages_to_string(hits))
        answer = _last(r"<answer>(.*?)</answer>", prompt)
        return Trajectory(qid, question, turns, answer, prompt, sum(1 for u in turns if u.sub_query), stopped)


def run_dataset(agent: SearchR1Agent, retriever: Retriever, examples: list[dict], out_path: Path,
                history_mode: str = "subquery", exclude_read: bool = False, resume: bool = True,
                meta: dict | None = None) -> list[Trajectory]:
    """Append one json record per question to out_path (resumable by qid). `meta` (machine / engine / commit /
    chunk …, see paths.run_meta) is merged into every record so merged chunk results stay attributable."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if resume and out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["qid"] for l in f}
    trajs = []
    with open(out_path, "a", encoding="utf-8") as f:
        for ex in tqdm(examples, desc=f"rollout[{history_mode}]"):
            if ex["id"] in done:
                continue
            t0 = time.time()
            tr = agent.run(ex["id"], ex["question"], retriever, history_mode, exclude_read, ex.get("gold_ids"))
            rec = {"qid": tr.qid, "question": tr.question, "answer": tr.answer, "n_search": tr.n_search,
                   "stopped": tr.stopped, "turns": [vars(u) for u in tr.turns], "raw": tr.raw,
                   "gold_ids": ex.get("gold_ids", []), "answers": ex.get("answers", []),
                   "history_mode": history_mode, "exclude_read": exclude_read, "secs": round(time.time() - t0, 1),
                   **(meta or {})}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            trajs.append(tr)
            empty_cache(agent.device)
    return trajs
