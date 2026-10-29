# Data

Built by `uv run er build-data` (seed 0) into `downloadable_files/data/`. Nothing in `data/` is committed.

## Size (v2 build, 29 Oct 2026)

The proposal's 500 test / 1,500 train per dataset (v1) was replaced by **2,000 test / 5,000 train**, the sizes the
power analysis in [IDEAS.md](IDEAS.md) gives for non-noisy results (3-point EM and 2-point recall effects detectable;
smallest adapter label cell ≈ 2,500 pairs). The sampler shuffles the whole source split with the seed and takes a
prefix, so the v1 questions are exactly the first 500 / 1,500 of each v2 split and keep their chunk assignments.
The corpus, however, is the union of all sampled questions' candidate paragraphs, so it grew with the sample; v1
trajectories (44,666-passage corpus) are archived under `results/archive/union-n44666-aa714a82/` and are not mixed
with v2 rows (every record carries `corpus_tag`; the rollout refuses to resume a file from another corpus).

## Construction (proposal §5, Graph-R1 setting)

| | HotpotQA | MuSiQue |
|---|---|---|
| Source | `hotpotqa/hotpot_qa`, config `distractor` | `dgslibisey/MuSiQue` (answerable subset) |
| Train questions | **5,000** sampled from `train` (90,447) | **5,000** sampled from `train` (19,938) |
| Test questions | **2,000** sampled from `validation` (7,405) | **2,000** sampled from `validation` (2,417) |
| Candidate paragraphs / q | 10 (2 gold) | 20 (2–4 gold) |
| Corpus | union of candidate paragraphs of the 7,000 sampled questions: 63,242 | 59,193; union over both: **122,003** |

`downloadable_files/data/union/corpus.jsonl` is the union over both datasets (one shared index). Passage ids are
`sha1(title + text)[:16]`, so a paragraph shared by several questions appears once; gold ids point into the
same corpus, so gold-evidence recall needs no mapping. Actual counts are in `downloadable_files/data/<dataset>/stats.json`.

## Formats

* `corpus.jsonl` — `{"id", "contents": "\"Title\"\nText", "title", "text"}` (Search-R1 / FlashRAG corpus format).
* `{train,test}.jsonl` — `{"id", "question", "answer", "answers", "gold_ids", "candidate_ids", "type"|"n_hops", "split"}`.
* `{train,test}.parquet` — veRL prompt rows (`prompt`, `reward_model.ground_truth.target`, `extra_info.gold_ids`).
* `downloadable_files/indexes/union/` — `<corpus>-n<N>-<fingerprint>__<retriever>__v1.npy` (passage embeddings, row i =
  corpus line i), `.faiss` (faiss-cpu IndexFlatIP, for upstream code), `…__bm25s-k0.9-b0.4__v1/` (bm25s). The fingerprint
  hashes the ordered passage ids, so an index only loads against the corpus it was built from. v1 corpus tag
  `union-n44666-aa714a82` (44,666 passages); **v2 corpus tag `union-n122003-724357a3` (122,003 passages)**.
* `downloadable_files/chunks/` — seeded 4-way split of each split's question ids (+ 50-question test overlap), one JSON per
  chunk, `CHUNKS.md` claim sheet. `er rollout --chunk <name>` runs exactly those questions into `results/chunks/<name>/`.

## Phase 2 (not built here)

wiki-18 (21M passages, DPR 2018) + 2Wiki / NQ / PopQA / Bamboogle from `RUC-NLPIR/FlashRAG_datasets`
(`third_party/FlashRAG`, `third_party/Search-R1/scripts/download.py`), BrowseComp-Plus from `Tevatron/browsecomp-plus`.
