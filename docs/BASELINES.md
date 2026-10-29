# Baselines and cited code

All repos are pinned as git submodules under `third_party/` (`git submodule update --init`). "Phase" says when
the proposal uses them. "Mac" says whether the *upstream* code runs on Apple Silicon as released — in every case
our `src/earned_retrieval` reimplements the part we need so that it runs on MPS/CUDA/CPU.

| Repo (submodule) | Paper | Phase | Table-1 role | Upstream stack | Mac? | How we use it |
|---|---|---|---|---|---|---|
| `Search-R1` ([PeterGriffinJin/Search-R1](https://github.com/PeterGriffinJin/Search-R1)) | Jin et al., COLM 2025 [6] | 1 | the frozen agent | veRL + vLLM 0.6.3, faiss-gpu retrieval server | no | agent checkpoint `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3`; prompt/stop logic ported to `agent/searchr1.py`; our `/retrieve` server is API-compatible with `retrieval_server.py` |
| `Graph-R1` ([LHRLAB/Graph-R1](https://github.com/LHRLAB/Graph-R1)) | ICML 2026 | 1 | dataset setting | veRL, FAISS, OpenAI API for hypergraph | no | defines the corpus construction we follow (`qa_train/dev/test.json` + `corpus.jsonl`); their TeraBox dump is not scriptable, so `data/build_corpus.py` rebuilds the same setting from the HF sources |
| `Agentic-R` ([8421BCD/Agentic-R](https://github.com/8421BCD/Agentic-R)) | Liu et al., Findings ACL 2026 [7] | 1 | Table 1(a) row | FlashRAG + vLLM 0.10, faiss-gpu, tevatron | no | retriever `liuwenhan/Agentic-R_e5` (E5 fine-tune, input `query: <Q> [SEP] <sub-query>`) in `retrieval/encoders.py` key `agentic-r` |
| `Critic-R` ([zarif98sjs/Critic-R](https://github.com/zarif98sjs/Critic-R)) | Alam, Salemi, Zamani, Findings EMNLP 2026 [1] | 1 (Critic-Embed), 2 (Critic-R-Zero) | Table 1(a) row | Search-R1 fork + stella-400M retriever server, vLLM critic (72B) | no | retriever `zarif98sjs/Critic-Embed` (stella_en_400M_v5, `s2p_query` prompt) key `critic-embed`; Critic-R-Zero needs the critic LLM → Phase 2 on CUDA |
| `EarlyKnowledgeAlignment` ([yxzwang/EarlyKnowledgeAlignment](https://github.com/yxzwang/EarlyKnowledgeAlignment)) | Wang et al., arXiv 2512.20144 [12] | 2 (ablation) | retrieve-before-plan ablation | Graph-R1 stack | no | `get_knowledge.py` logic (top-k early knowledge prepended to the prompt) is simple to replay on our corpus |
| `LRAT` ([Yuqi-Zhou/LRAT](https://github.com/Yuqi-Zhou/LRAT)) | Zhou et al., SIGIR 2026 [14] | 2 | released retriever row | uv, tevatron, FlagEmbedding | partly (uv) | checkpoint `Yuqi-Zhou/LRAT-multilingual-e5-large`; "all trajectories" label baseline C1′ follows their finding that incorrect trajectories still help |
| `ITER` ([ielab/ITER](https://github.com/ielab/ITER)) | Chen et al., arXiv 2608.27912 [2] | 2 | released retriever + redundancy negatives | tevatron-style training | partly | history-conditioned query format (question + reasoning + sub-query + past sub-queries) informs the `+ past sub-queries` condition |
| `AgentIR` ([texttron/AgentIR](https://github.com/texttron/AgentIR)) | Chen et al., arXiv 2603.04384 [4] | 1 (input format), 2 (model) | `+ reasoning (AgentIR-style)` condition | uv, Qwen3-4B embedder | yes (4B fp16 fits 16 GB) | key `agentir` in `encoders.py` (last-token pooling, instruction prefix); Phase 1 only borrows the *input format* for E5 |
| `BrowseComp-Plus` ([texttron/BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus)) | Chen et al., ACL 2026 [3] | 2 | benchmark | uv, pyserini (Java 21) | partly | HF dataset `Tevatron/browsecomp-plus` (+ corpus); not used in Phase 1 |
| `FlashRAG` ([RUC-NLPIR/FlashRAG](https://github.com/RUC-NLPIR/FlashRAG)) | toolkit | 2 | wiki-18 corpus / indexes, dataset dumps | faiss, vLLM | partly | `RUC-NLPIR/FlashRAG_datasets` gives wiki-18 (21M) + 2Wiki/NQ/PopQA/Bamboogle for Phase 2 |
| `DRAGIN` ([oneal2000/DRAGIN](https://github.com/oneal2000/DRAGIN)) | Su et al., ACL 2024 [10] | 1 (idea) | attention-based token selection | Elasticsearch | no | its attention-weight query formulation (`src/generate.py`) is the reference for φ(s_t) in `attention/` |
| `HAConvDR` ([fengranMark/HAConvDR](https://github.com/fengranMark/HAConvDR)) | Mo et al., Findings ACL 2024 [8] | 1 (idea) | oracle history selection | ANCE, pyserini | no | the "keep a turn only if it improves retrieval" pseudo-relevance rule defines our oracle selection row |
| `FiD` ([facebookresearch/FiD](https://github.com/facebookresearch/FiD)) | Izacard & Grave, ICLR 2021 [5] | 1 (idea) | reader→retriever distillation | transformers 3.0.2 | no | cross-attention-as-relevance-label recipe generalised to multi-turn agents in C4 |

Not cloned: **PathRouter** [11] (arXiv 2606.16409) has no public code as of 2026-10-27 — we use its reported
lucky-share numbers (42% HotpotQA / 47% MuSiQue for Qwen2.5-7B) as the motivation statistic only;
**REPLUG** [9] has no official release; **Zhao & Huang** [13] (CAICE 2026) has no public code found.

## Reproduction notes / caveats

* **Critic-Embed** ships only the fine-tuned stella backbone. Its training script pools the last token with no
  projection, but the released *inference* server (`search-r1/search/retrieval_server__stella400M.py`) uses masked
  mean pooling followed by the base model's `2_Dense_768` projection and `max_length=256`, with the instruction
  "Given a query, retrieve relevant passages that answer the query." We follow the inference server, loading the
  projection from `NovaSearch/stella_en_400M_v5`. On MPS/CPU the stella remote code is run with
  `use_memory_efficient_attention=False, unpad_inputs=False` (xformers is CUDA-only); numerics are identical.
* **Agentic-R** was released for a 7B Search-R1 agent trained with it; we run it under the common frozen 3B
  agent, which is exactly the policy-shift setting the proposal (RQ4) is about.
* **Corpus size**: the union of candidate paragraphs of 2×2,000 questions is 44,666 unique passages after
  deduplicating paragraphs shared across questions (the proposal estimated ~60K before dedup).
* **BM25** is `bm25s` (k1=0.9, b=0.4, English stopwords) rather than Pyserini/Lucene, to avoid a Java dependency;
  scores differ slightly from Search-R1's pyserini server but the ranking family is the same.

## Running the upstream code on a CUDA box (reference numbers)

Each submodule keeps its own conda recipe; see its README. Shared pieces we already provide:

* Corpus in Search-R1 format: `downloadable_files/data/union/corpus.jsonl` (`id`, `contents`).
* Prompt parquet in veRL format: `downloadable_files/data/<dataset>/{train,test}.parquet` (usable by Search-R1 /
  Graph-R1 / Agentic-R training scripts without change).
* A `/retrieve` server (`uv run er serve --retriever <name>`) that answers the Search-R1 request schema, so
  `third_party/Search-R1/infer.py`, `third_party/Critic-R/search-r1/critic-r/sr1_inference.py` and
  Agentic-R's FlashRAG `search-r1` pipeline can be pointed at our 60K corpus without faiss-gpu.
