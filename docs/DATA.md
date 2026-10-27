# Data

Built by `uv run er build-data` (seed 0) into `data/processed/`. Nothing in `data/` is committed.

## Construction (proposal §5, Graph-R1 setting)

| | HotpotQA | MuSiQue |
|---|---|---|
| Source | `hotpotqa/hotpot_qa`, config `distractor` | `dgslibisey/MuSiQue` (answerable subset) |
| Train questions | 1,500 sampled from `train` (90,447) | 1,500 sampled from `train` (19,938) |
| Test questions | 500 sampled from `validation` (7,405) | 500 sampled from `validation` (2,417) |
| Candidate paragraphs / q | 10 (2 gold) | 20 (2–4 gold) |
| Corpus | union of candidate paragraphs of the 2,000 sampled questions | same |

`data/processed/union/corpus.jsonl` is the union over both datasets (one shared index). Passage ids are
`sha1(title + text)[:16]`, so a paragraph shared by several questions appears once; gold ids point into the
same corpus, so gold-evidence recall needs no mapping. Actual counts are in `data/processed/<dataset>/stats.json`.

## Formats

* `corpus.jsonl` — `{"id", "contents": "\"Title\"\nText", "title", "text"}` (Search-R1 / FlashRAG corpus format).
* `{train,test}.jsonl` — `{"id", "question", "answer", "answers", "gold_ids", "candidate_ids", "type"|"n_hops", "split"}`.
* `{train,test}.parquet` — veRL prompt rows (`prompt`, `reward_model.ground_truth.target`, `extra_info.gold_ids`).
* `data/indexes/union/` — `bm25s/`, `<retriever>.npy` (passage embeddings), `<retriever>_Flat.index` (faiss-cpu).

## Phase 2 (not built here)

wiki-18 (21M passages, DPR 2018) + 2Wiki / NQ / PopQA / Bamboogle from `RUC-NLPIR/FlashRAG_datasets`
(`third_party/FlashRAG`, `third_party/Search-R1/scripts/download.py`), BrowseComp-Plus from `Tevatron/browsecomp-plus`.
