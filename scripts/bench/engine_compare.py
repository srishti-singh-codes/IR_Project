"""Run the full Search-R1 agent loop on N questions with one of three token generators and log trajectories.

Everything except the generator is shared with earned_retrieval.agent.searchr1: prompt, stop strings,
<information> template, E5 retriever (in-process), answer extraction, metrics.

  python engine_compare.py --engine hf|mlx|vllm --n 12 --out <jsonl>
"""
import argparse, json, re, sys, time
sys.path.insert(0, "/Users/srishti/Github/IR_Project/src")
from pathlib import Path
from earned_retrieval.agent.searchr1 import (STOP_SEQS, INFO_TEMPLATE, DEFAULT_AGENT, Retriever, SearchR1Agent,
                                             passages_to_string, _last)
from earned_retrieval.retrieval.server import build_retriever
from earned_retrieval.eval.metrics import label_trajectory

ROOT = Path("/Users/srishti/Github/IR_Project")
STOPS = sorted({s.strip() for s in STOP_SEQS})
MLX_MODEL = "/private/tmp/claude-501/-Users-srishti-Github-IR-Project/d71f9567-49cd-4a81-b974-e099911e2bb7/scratchpad/mlx/searchr1-3b-it-bf16"


class Gen:
    """generate(prompt_text) -> (new_text, hit_eos)"""
    def __init__(self, engine, max_new=512):
        self.engine, self.max_new = engine, max_new
        import transformers
        self.tok = transformers.AutoTokenizer.from_pretrained(DEFAULT_AGENT)
        if engine == "hf":
            self.agent = SearchR1Agent(DEFAULT_AGENT, max_new_tokens=max_new)
        elif engine == "mlx":
            sys.path.insert(0, "/private/tmp/claude-501/-Users-srishti-Github-IR-Project/d71f9567-49cd-4a81-b974-e099911e2bb7/scratchpad/mlx/.venv/lib/python3.11/site-packages")
            from mlx_lm import load, stream_generate
            from mlx_lm.sample_utils import make_sampler
            self.model, self.mtok = load(MLX_MODEL)
            self.stream_generate, self.sampler = stream_generate, make_sampler(temp=0.0)
        elif engine == "vllm":
            import requests
            self.requests = requests
            self.url = "http://localhost:8011/v1/completions"

    def __call__(self, prompt):
        if self.engine == "hf":
            return self.agent._generate(prompt)
        if self.engine == "mlx":
            text, eos = "", False
            for r in self.stream_generate(self.model, self.mtok, prompt=prompt, max_tokens=self.max_new, sampler=self.sampler):
                text += r.text
                if r.finish_reason == "stop":
                    eos = True
                if any(s in text for s in STOPS):
                    break
            return text, eos
        r = self.requests.post(self.url, json={"model": "searchr1", "prompt": prompt, "max_tokens": self.max_new,
                                              "temperature": 0, "stop": STOPS, "include_stop_str_in_output": True}, timeout=900).json()
        c = r["choices"][0]
        return c["text"], c["finish_reason"] == "stop" and not any(c["text"].rstrip().endswith(s) for s in ["</search>"])


def run(engine, n, out, max_turns=4):
    exs = [json.loads(l) for l in open(ROOT / "downloadable_files/data/hotpotqa/test.jsonl", encoding="utf-8")][:n]
    idx = build_retriever("e5", ROOT / "downloadable_files/data/union/corpus.jsonl", ROOT / "downloadable_files/indexes/union")
    ret = Retriever(index=idx, topk=3)
    gen = Gen(engine)
    build_prompt = SearchR1Agent.build_prompt.__get__(gen, Gen) if engine != "hf" else gen.agent.build_prompt
    # borrow build_prompt: needs .tok
    with open(out, "w", encoding="utf-8") as f:
        for ex in exs:
            t0 = time.time()
            prompt = build_prompt(ex["question"])
            turns, read, stopped, gen_tokens = [], set(), "max_turns", 0
            for t in range(max_turns + 1):
                text, is_eos = gen(prompt)
                gen_tokens += len(gen.tok.encode(text))
                reasoning = _last(r"<think>(.*?)</think>", text) or text.strip()
                if "</answer>" in text:
                    is_eos = True
                if is_eos or t == max_turns:
                    turns.append({"reasoning": reasoning, "sub_query": None, "retrieved_ids": [], "prompt_tokens": len(gen.tok.encode(prompt))})
                    stopped = "eos" if is_eos else "max_turns"; prompt += text; break
                sq = _last(r"<search>(.*?)</search>", text)
                if sq is None:
                    turns.append({"reasoning": reasoning, "sub_query": None, "retrieved_ids": [], "prompt_tokens": len(gen.tok.encode(prompt))})
                    stopped = "max_tokens"; prompt += text; break
                hits = ret(sq)
                ids_ = [h["document"]["id"] for h in hits]; read.update(ids_)
                turns.append({"reasoning": reasoning, "sub_query": sq, "retrieved_ids": ids_, "prompt_tokens": len(gen.tok.encode(prompt))})
                prompt += INFO_TEMPLATE.format(output_text=text, search_results=passages_to_string(hits))
            answer = _last(r"<answer>(.*?)</answer>", prompt)
            rec = {"engine": engine, "qid": ex["id"], "question": ex["question"], "answer": answer, "answers": ex["answers"],
                   "gold_ids": ex["gold_ids"], "turns": turns, "n_search": sum(1 for u in turns if u["sub_query"]),
                   "stopped": stopped, "secs": round(time.time() - t0, 1), "gen_tokens": gen_tokens, "raw": prompt}
            rec.update(label_trajectory(rec))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(f"[{engine}] {ex['id'][:8]} {rec['secs']:6.1f}s turns={rec['n_search']} em={rec['em']} rec={rec['recall_traj']:.2f} ans={answer!r}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--engine", required=True); ap.add_argument("--n", type=int, default=12); ap.add_argument("--out", required=True)
    a = ap.parse_args(); run(a.engine, a.n, a.out)
