"""Build the Phase 1 datasets in the Graph-R1 setting (proposal Section 5).

For each of HotpotQA and MuSiQue we sample 1,500 train and 500 test questions and build the corpus as the
union of all candidate paragraphs (gold + distractors) of the sampled questions.  Gold evidence is therefore
native to the corpus (no mapping needed) and distractors keep retrieval hard.  ~60K passages in total.

Sources (public, Hugging Face):
  * HotpotQA distractor setting  : hotpotqa/hotpot_qa (config "distractor"); 10 paragraphs/question, 2 gold.
  * MuSiQue (answerable)         : dgslibisey/MuSiQue; 20 paragraphs/question, 2-4 gold.

Outputs (data/processed/<dataset>/):
  corpus.jsonl   {"id": str, "contents": '"Title"\nText', "title": str, "text": str}   (Search-R1 corpus format)
  train.jsonl / test.jsonl
      {"id", "question", "answer", "answers": [...], "gold_ids": [...], "candidate_ids": [...], "type"/"n_hops"}
  train.parquet / test.parquet  Search-R1 / veRL prompt format (for upstream training code on CUDA boxes)

Passage ids are deterministic: sha1(title + text)[:16], so identical paragraphs shared across questions dedupe.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

SEARCH_R1_PROMPT = (
    "Answer the given question. You must conduct reasoning inside <think> and </think> first every time you "
    "get new information. After reasoning, if you find you lack some knowledge, you can call a search engine "
    "by <search> query </search> and it will return the top searched results between <information> and "
    "</information>. You can search as many times as your want. If you find no further external knowledge "
    "needed, you can directly provide the answer inside <answer> and </answer>, without detailed "
    "illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"
)


def pid(title: str, text: str) -> str:
    return hashlib.sha1((title.strip() + "\x1f" + text.strip()).encode("utf-8")).hexdigest()[:16]


def contents(title: str, text: str) -> str:
    return f'"{title.strip()}"\n{text.strip()}'


# ----------------------------------------------------------------------------- HotpotQA
def _hotpot_examples(split: str):
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split, trust_remote_code=True)
    for ex in ds:
        titles = ex["context"]["title"]
        sents = ex["context"]["sentences"]
        paras = [(t, "".join(s)) for t, s in zip(titles, sents)]
        gold_titles = set(ex["supporting_facts"]["title"])
        yield {
            "id": ex["id"],
            "question": ex["question"].strip(),
            "answer": ex["answer"].strip(),
            "answers": [ex["answer"].strip()],
            "type": ex["type"],
            "level": ex["level"],
            "paras": paras,
            "gold": [p for p in paras if p[0] in gold_titles],
        }


# ----------------------------------------------------------------------------- MuSiQue
def _musique_examples(split: str):
    ds = load_dataset("dgslibisey/MuSiQue", split=split)
    for ex in ds:
        if "answerable" in ex and ex["answerable"] is False:
            continue
        paras = [(p["title"], p["paragraph_text"]) for p in ex["paragraphs"]]
        gold = [(p["title"], p["paragraph_text"]) for p in ex["paragraphs"] if p["is_supporting"]]
        answers = [ex["answer"].strip()] + [a.strip() for a in ex.get("answer_aliases", []) or []]
        yield {
            "id": ex["id"],
            "question": ex["question"].strip(),
            "answer": ex["answer"].strip(),
            "answers": list(dict.fromkeys(a for a in answers if a)),
            "n_hops": len(ex.get("question_decomposition", []) or []),
            "paras": paras,
            "gold": gold,
        }


# ----------------------------------------------------------------------------- 2WikiMultiHopQA
def _twowiki_examples(split: str, pool: int = 20000):
    """2WikiMultiHopQA (Ho et al., 2020) from the Hub mirror framolfese/2WikiMultihopQA: 10 paragraphs per question,
    2 or 4 of them gold (the titles in supporting_facts).  The train split has 167K questions; a fixed, seeded pool of
    `pool` of them is materialised so the sampler below does not hold the whole split in memory."""
    ds = load_dataset("framolfese/2WikiMultihopQA", split=split)
    if len(ds) > pool:
        ds = ds.shuffle(seed=0).select(range(pool))
    for ex in ds:
        titles, sents = ex["context"]["title"], ex["context"]["sentences"]
        paras = [(t, " ".join(x.strip() for x in s)) for t, s in zip(titles, sents)]
        gold_titles = set(ex["supporting_facts"]["title"])
        if not ex.get("answer") or not gold_titles:
            continue
        yield {
            "id": ex["id"],
            "question": ex["question"].strip(),
            "answer": ex["answer"].strip(),
            "answers": [ex["answer"].strip()],
            "type": ex["type"],
            "n_hops": len(gold_titles),
            "paras": paras,
            "gold": [p for p in paras if p[0] in gold_titles],
        }


SOURCES = {
    "twowiki": {"train": ("train", _twowiki_examples), "test": ("validation", _twowiki_examples)},
    "hotpotqa": {"train": ("train", _hotpot_examples), "test": ("validation", _hotpot_examples)},
    "musique": {"train": ("train", _musique_examples), "test": ("validation", _musique_examples)},
}


def _sample(gen, n: int, seed: int, hard_only: bool = False):
    pool = [ex for ex in tqdm(gen, desc="  scanning") if (not hard_only or ex.get("level", "hard") == "hard")]
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:n]


def build(dataset: str, out_dir: Path, n_train: int = 1500, n_test: int = 500, seed: int = 0,
          hotpot_hard_only: bool = False) -> dict:
    out = out_dir / dataset
    out.mkdir(parents=True, exist_ok=True)
    corpus: dict[str, dict] = {}
    stats = {"dataset": dataset}
    for split, n in (("train", n_train), ("test", n_test)):
        src_split, fn = SOURCES[dataset][split]
        print(f"[{dataset}/{split}] loading {src_split} …")
        exs = _sample(fn(src_split), n, seed + (0 if split == "train" else 1),
                      hard_only=(hotpot_hard_only and dataset == "hotpotqa"))
        rows, prompt_rows = [], []
        for i, ex in enumerate(exs):
            cand_ids = []
            for t, x in ex["paras"]:
                p = pid(t, x)
                corpus.setdefault(p, {"id": p, "contents": contents(t, x), "title": t.strip(), "text": x.strip()})
                cand_ids.append(p)
            gold_ids = [pid(t, x) for t, x in ex["gold"]]
            row = {k: v for k, v in ex.items() if k not in ("paras", "gold")}
            row.update({"gold_ids": gold_ids, "candidate_ids": cand_ids, "split": split})
            rows.append(row)
            prompt_rows.append({
                "data_source": dataset,
                "prompt": [{"role": "user", "content": SEARCH_R1_PROMPT.format(question=ex["question"])}],
                "ability": "fact-reasoning",
                "reward_model": {"style": "rule", "ground_truth": {"target": ex["answers"]}},
                "extra_info": {"split": split, "index": i, "id": ex["id"], "gold_ids": gold_ids},
            })
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        pd.DataFrame(prompt_rows).to_parquet(out / f"{split}.parquet")
        stats[f"n_{split}"] = len(rows)
        stats[f"gold_per_q_{split}"] = sum(len(r["gold_ids"]) for r in rows) / max(1, len(rows))
    with open(out / "corpus.jsonl", "w", encoding="utf-8") as f:
        for p in corpus.values():
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    stats["n_passages"] = len(corpus)
    with open(out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    return stats


def merge_corpora(out_dir: Path, datasets=("hotpotqa", "musique")) -> int:
    """Union corpus across datasets (one shared index for both benchmarks, as in the proposal)."""
    seen = {}
    for d in datasets:
        with open(out_dir / d / "corpus.jsonl", encoding="utf-8") as f:
            for line in f:
                p = json.loads(line)
                seen.setdefault(p["id"], p)
    (out_dir / "union").mkdir(exist_ok=True, parents=True)
    with open(out_dir / "union" / "corpus.jsonl", "w", encoding="utf-8") as f:
        for p in seen.values():
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[union] {len(seen)} passages")
    return len(seen)
