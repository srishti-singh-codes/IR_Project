# Start here: a five-day on-ramp

For a teammate who knows basic IR (inverted index, BM25, precision/recall) and basic neural networks
(layers, gradients, embeddings) but has not read the papers and has not seen this repository.
Each day is two to four hours. Links point into this repo and the team hub
(https://claude.ai/artifact/XGQ8F46dHdcwBxbi2DRCqE#notes).

---

## Day 0 (30 minutes): the project in plain words

A **search agent** is a language model that answers a hard question by searching several times: it writes a
bit of reasoning, writes a search query, reads the three passages a retriever returns, and repeats until it
answers. Ours is Search-R1 (a 3-billion-parameter Qwen model) and we never change it. It is **frozen**.

The **retriever** is the thing we study. Today it only sees the agent's latest query. We think the agent's
own behaviour already contains three free signals that a better retriever could use:

1. **Evidence.** When the agent answers correctly, did it actually read the gold passages, or did it get lucky
   (answered from memory)? Training a retriever on lucky runs teaches it the wrong passages. (RQ1)
2. **History.** When the agent writes a query like "where did she study?", the entity it means is somewhere
   earlier in its own history. The model's **attention** while writing the query points at exactly those
   earlier words. We can hand those words to the retriever, with no training. (RQ2)
3. **Attention as a label.** After reading three passages, the agent's attention while writing its next
   reasoning tells us which passage it used. That is a free relevance label, no human and no judge model. (RQ3)

RQ4 asks whether a retriever tuned under one agent still helps a different agent.

Phase 1 (this course) tests these at small scale: two benchmarks (HotpotQA, MuSiQue), a 44,666-passage
corpus, four frozen retrievers, and the only trained object is a 25K-parameter "adapter" on the query vector.

Read next: the proposal, two pages:
[research/papers/IR_Project_Proposal.pdf](../research/papers/IR_Project_Proposal.pdf). Do not worry about the
symbols yet; Day 1 covers them.

---

## Day 1: the maths you need, in order

Read Part I of the tutorial, [docs/tutorial/main.pdf](tutorial/main.pdf), in this order. Each section has a
worked example. After each one, answer the self-check without looking.

| Section | What you learn | Self-check |
|---|---|---|
| 1 Vectors | dot product, cosine, normalisation | Why does normalising passage vectors turn cosine into a dot product? |
| 2 Softmax | scores to a distribution, temperature | What happens to softmax(s/τ) as τ → 0? |
| 3 Tokens | tokenizer, embedding matrix, the L×d matrix | How many rows does X have for a 500-token prompt? |
| 4 Transformer and attention | Q, K, V, the L×L attention matrix, causal mask, multi-head | In the 3-token example, why is row 1 of A equal to (1,0,0)? |
| 4.2 Attention as a signal | a_t(d) and φ(s_t) defined from the attention matrices; position bias | Which rows and which columns of A give a_t(d)? Which give φ? |
| 4.3 Generation | greedy vs sampling, stop sequences, teacher forcing | Why is one teacher-forced pass enough to read the attention the agent had while generating? |
| 5.1 BM25 | the formula, IDF, length normalisation, k1 and b | Why does BM25 miss "director" vs "directed by"? |
| 5.2 Bi-encoder | encode once, pool, compare; prefixes matter | What breaks if you encode an E5 query without "query: "? |
| 5.3 InfoNCE | the contrastive loss; in-batch and hard negatives | Where do positives and negatives come from in C1, C2, C3, C4? |
| 5.4 Adapter | q' = norm(q + BAq), zero-init, 24,576 params | Why can the adapter never hurt at initialisation? What can it not learn? |
| 6 Search-R1 and RL | the agent loop; outcome reward; PPO vs GRPO; retriever fixed during training | Why does training the agent against one retriever create the policy-shift problem? |
| 7 Metrics | EM, F1, gold recall, unsupported rate, faithful/lucky/wrong, AUC, bootstrap | A run has EM=1 and trajectory recall 0.5 with δ=1. What label does it get? |

If attention is new to you, spend the most time on Section 4; everything else in the project is built on it.

---

## Day 2: the papers, in the order that makes them easy

Read Part III of the tutorial first (one page per paper: problem, method, result, what we take), and Part V for the method we will actually run and the corrections to the proposal. Then read
the PDFs in [research/papers/litreture survey/](../research/papers/litreture%20survey/) in this order, each
with one question in mind. Detailed notes with formulas and the team's design discussion are in
[research/notes/paper_deep_dives.md](../research/notes/paper_deep_dives.md); the full list with venues and code
links is [research/notes/papers.md](../research/notes/papers.md).

1. **Search-R1** (not in the folder; arXiv 2503.09516). *Question: what does one trajectory look like, and what
   is fixed during training?* You only need Sections 2 and 3.
2. **AgentIR** (`1AgentIR.pdf`). *What does the retriever see, and how much of the gain needs no training?*
   Look for the frozen "reasoning + query" row; it is our strongest training-free baseline.
3. **Agentic-R** (`2AgenticR.pdf`). *How do they decide a passage was useful to the agent, and what happened
   under a different agent?* Note the input format `Q [SEP] q_t`.
4. **Critic-R** (`CriticR.pdf`). *What does the critic read, and which ablation shows that post-read reasoning
   carries the signal?* That ablation is our motivation for RQ3.
5. **LRAT** (`3LRAT_….pdf`). *Which agent behaviours become labels, and why do incorrect trajectories still help?*
6. **ITER** (`ITER ….pdf`). *What is a redundancy negative, and what goes into the history-conditioned query?*
7. **Attention-Driven Keyword Extraction** (`Attention Driven keyword extraction ….pdf`). *How are attention
   entropy and top-K words used to pick keywords, and why do keywords alone hurt the dense retriever?* This is
   the closest ancestor of our φ(s_t).
8. **EKA** (`Multi-hop Reasoning via Early Knowledge Alignment.pdf`). *What is retrieved before planning, and
   what is the Graph-R1 setting?* It is our ablation and our dataset construction.
9. **PathRouter** (`Pathrouter.pdf`). *How is reward aliasing defined, and what exactly is their
   unsupported-answer statistic?* We reuse the idea as a data filter, not as RL.
10. Skim **SIRA** and **Revisiting Text Ranking in Deep Research** ([notes](../research/notes/survey_extra.md))
    for the wider framing; they are not baselines.

Older background (read if curious): FiD-KD (attention as a label, 2021), REPLUG, DRAGIN, HAConvDR. One
paragraph each in the tutorial.

---

## Day 3: run the code and look inside a trajectory

Follow [docs/GUIDE.md](GUIDE.md) Section 6, in this order (a Mac with 16 GB is enough):

```bash
bash scripts/setup_env.sh
uv run er info                                   # should print device=mps or cuda
uv run er build-data                             # ~3 min
uv run er download-models                        # agent 6 GB + three retrievers
uv run er build-index --retriever bm25           # 40 s
uv run er retrieval-eval --retriever bm25 --dataset hotpotqa
uv run er rollout --dataset hotpotqa --retriever bm25 --limit 3 --tag mine
```

Then open the trajectory file it wrote under `results/baselines/` and find, for one question:

- the prompt (the Search-R1 instructions plus the question),
- each turn's `<think>` reasoning r_t and `<search>` sub-query q_t,
- the `<information>` block with the three passages D_t (their ids are in `retrieved_ids`),
- the `<answer>`, and the `gold_ids` field.

Now compute by hand what `er evaluate` reports for that question: EM, gold recall per turn and per
trajectory, and the faithful/lucky/wrong label. Matching your hand computation to the metrics file is the
point of Day 3.

Optional: run the attention pass on your three trajectories and look at `a` (one score per passage per
turn) and `phi_top_tokens` (the history words the query attended to):

```bash
HF_HUB_OFFLINE=1 uv run python -m earned_retrieval.attention.teacher_forced --traj results/baselines/hotpotqa_test_bm25_subquery_mine.jsonl --out results/ours/attention/mine.attn.jsonl --layers last8
```

---

## Day 4: how the code maps to the research questions

| Research question | Module | Script | What "done" means |
|---|---|---|---|
| E1 go/no-go (RQ1, RQ3) | `attention/` | `scripts/experiments/e1_attention.sh` | lucky share and AUC on 1,500 train questions per dataset |
| E2 labels (RQ1, RQ3) | `adapter/` | `e2_adapter.sh` | Table 1(b): recall@3 for C1, C1′, C2, C3, C4, three seeds |
| E3 history (RQ2) | `history/` | `e3_history.sh` | Table 1(c): six input conditions plus shuffled control |
| E4 live (RQ1–3) | `agent/` + `er rollout` | `e4_live.sh` | Table 1(a): EM/F1/Rec/Uns for four retrievers and ours |
| RQ4 | `configs/checkpoints.yaml` agents B1–B4 | `rq4_policy_shift.sh` | A-trained adapter under agent B |

Read the module docstrings (each `__init__.py`) before the code; they state the design in a paragraph.
[docs/EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) has the commands, costs and timeline;
[docs/BASELINES.md](BASELINES.md) says what each upstream repo in `third_party/` is for and why none of them
runs on a Mac as released.

---

## Day 5: pick a piece and post on the board

1. Choose one row of the Day 4 table (the Milestone report lists a suggested split in Section 6).
2. Run its script with `LIMIT=20` first; check the metrics json it writes.
3. Post on the hub's Notes board: what you ran, the numbers, what surprised you, what is blocked.
4. Open a branch, make the change, push, and link the commit in your note.

---

## Frequently asked

**Do I need a GPU?** Not for Days 0–4. Rollouts take about a minute per question on an M-series Mac; the full
500-question runs and E1's 3,000 trajectories go to the shared GPU, where the same commands run unchanged.

**Why not use the authors' code?** All 13 upstream repos need vLLM, faiss-gpu or flash-attn (NVIDIA only).
We reimplemented the pieces we need in one package that runs on Mac and CUDA and kept the originals as
submodules for reference. See GUIDE.md Section 3.

**What is "frozen" and why does it matter?** No weights of the agent or the encoder are updated. It is what
makes the research questions answerable: if the agent also changed, no row of Table 1 would be attributable to
the retriever. Tutorial Part IV argues this and lays out what unfreezing would cost.

**Where do I write things?** Code and docs in the repo (pull request); running commentary on the hub's Notes
board; reading notes in `research/notes/`.
