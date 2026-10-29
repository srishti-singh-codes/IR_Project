"""MLX-only version of engine_compare.py, runnable from the mlx venv (no torch): the retriever is reached over
HTTP (`er serve --retriever e5 --port 8000`). Prompt, stop strings, <information> template and answer extraction
are copied verbatim from earned_retrieval.agent.searchr1 / data.build_corpus. Metrics are added afterwards.
"""
import argparse, json, re, time, requests
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

SEARCH_R1_PROMPT = (
    "Answer the given question. You must conduct reasoning inside <think> and </think> first every time you "
    "get new information. After reasoning, if you find you lack some knowledge, you can call a search engine "
    "by <search> query </search> and it will return the top searched results between <information> and "
    "</information>. You can search as many times as your want. If you find no further external knowledge "
    "needed, you can directly provide the answer inside <answer> and </answer>, without detailed "
    "illustrations. For example, <answer> Beijing </answer>. Question: {question}\n")
INFO_TEMPLATE = "\n\n{output_text}<information>{search_results}</information>\n\n"
STOPS = ["</answer>", "</search>"]
MLX_MODEL = "/private/tmp/claude-501/-Users-srishti-Github-IR-Project/d71f9567-49cd-4a81-b974-e099911e2bb7/scratchpad/mlx/searchr1-3b-it-bf16"


def _last(pattern, text):
    m = re.findall(pattern, text, re.DOTALL)
    return m[-1].strip() if m else None


def passages_to_string(hits):
    s = ""
    for i, h in enumerate(hits):
        c = h["document"]["contents"]
        title, text = c.split("\n")[0], "\n".join(c.split("\n")[1:])
        s += f"Doc {i + 1}(Title: {title}) {text}\n"
    return s


def retrieve(q):
    return requests.post("http://localhost:8000/retrieve", json={"queries": [q], "topk": 3, "return_scores": True}, timeout=600).json()["result"][0]


def main(n, out, max_turns=4, max_new=512):
    model, tok = load(MLX_MODEL)
    sampler = make_sampler(temp=0.0)
    exs = [json.loads(l) for l in open("/Users/srishti/Github/IR_Project/downloadable_files/data/hotpotqa/test.jsonl")][:n]
    with open(out, "w") as f:
        for ex in exs:
            t0 = time.time()
            q = ex["question"].strip(); q = q if q.endswith("?") else q + "?"
            prompt = tok.apply_chat_template([{"role": "user", "content": SEARCH_R1_PROMPT.format(question=q)}], add_generation_prompt=True, tokenize=False)
            turns, stopped, gen_tokens = [], "max_turns", 0
            for t in range(max_turns + 1):
                text, is_eos = "", False
                for r in stream_generate(model, tok, prompt=prompt, max_tokens=max_new, sampler=sampler):
                    text += r.text
                    if r.finish_reason == "stop":
                        is_eos = True
                    if any(s in text for s in STOPS):
                        break
                gen_tokens += len(tok.encode(text))
                reasoning = _last(r"<think>(.*?)</think>", text) or text.strip()
                ptoks = len(tok.encode(prompt))
                if "</answer>" in text:
                    is_eos = True
                if is_eos or t == max_turns:
                    turns.append({"reasoning": reasoning, "sub_query": None, "retrieved_ids": [], "prompt_tokens": ptoks}); stopped = "eos" if is_eos else "max_turns"; prompt += text; break
                sq = _last(r"<search>(.*?)</search>", text)
                if sq is None:
                    turns.append({"reasoning": reasoning, "sub_query": None, "retrieved_ids": [], "prompt_tokens": ptoks}); stopped = "max_tokens"; prompt += text; break
                hits = retrieve(sq)
                turns.append({"reasoning": reasoning, "sub_query": sq, "retrieved_ids": [h["document"]["id"] for h in hits], "prompt_tokens": ptoks})
                prompt += INFO_TEMPLATE.format(output_text=text, search_results=passages_to_string(hits))
            answer = _last(r"<answer>(.*?)</answer>", prompt)
            rec = {"engine": "mlx", "qid": ex["id"], "question": ex["question"], "answer": answer, "answers": ex["answers"], "gold_ids": ex["gold_ids"],
                   "turns": turns, "n_search": sum(1 for u in turns if u["sub_query"]), "stopped": stopped, "secs": round(time.time() - t0, 1), "gen_tokens": gen_tokens, "raw": prompt}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(f"[mlx] {ex['id'][:8]} {rec['secs']:6.1f}s turns={rec['n_search']} ans={answer!r}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=12); ap.add_argument("--out", required=True)
    a = ap.parse_args(); main(a.n, a.out)
