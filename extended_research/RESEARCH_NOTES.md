# Research notes for the extended experiments

Written 5 Dec 2026. Everything below comes from web searches and from the reference repositories in `third_party/`.
Unless a line says "verified in the repository", I read abstracts, search summaries or a page's HTML through a
fetch tool, not the full paper, so check the paper before citing a number.

## 1. Attention from selected heads (for the RQ2 and RQ3 follow-up)

The report averages all 16 heads of one layer (layer 24 of 36). The attention-reranking literature of 2025–2026 has
moved to selecting a small set of heads on a few labelled examples.

| paper | how a head is scored | how many heads | detection data | code |
|---|---|---|---|---|
| **QRHead** (Zhang et al., EMNLP 2025, arXiv:2506.09944) | QRScore: attention from the query tokens to the tokens of the **gold** document, averaged over query tokens, summed over the document, averaged over examples (eq. 2–4). Non-gold documents are not subtracted. | top **16** for models under 10B parameters, 32 for a 70B model | 70 examples (LongMemEval); only gold-document labels needed | github.com/princeton-pli/QRHead |
| **CoRe heads** (Tran et al., arXiv:2510.02219, NeurIPS 2026 poster) | contrastive: softmax of the gold document's mass against the hard negatives' masses, with a temperature (eq. 6) | "less than 1 % of the heads"; the paper is inconsistent (88 in one place, "fewer than 10" and a peak at 9 in another) | 1,000 NQ examples, 1 positive + 49 hard negatives | github.com/linhhtran/CoRe-Reranking |
| Selective-ICR ("Where Relevance Emerges", SIGIR 2026, arXiv:2602.22591) | uses only the high-signal layers | layers, not heads | | not checked |
| RouteHead (SIGIR 2026, arXiv:2604.24608) | a small router picks heads per query | query-dependent | | not checked |
| ReAttn (arXiv:2602.19969), HeadRank (arXiv:2604.17237) | correct biases of raw attention (a few tokens absorbing mass; lexical overlap; flattened middle documents) | | | not checked |

Details that matter for us:

- At inference a document's score is the mean (QRHead eq. 5) or sum (CoRe eq. 8) of the selected heads' masses.
- QRHead subtracts the score obtained with a null query ("N/A") as a calibration. We do not apply it: our "query" is the
  agent's own generated text, and there is no natural null version of it.
- CoRe reports that the useful heads sit in the **middle** layers and that pruning the last layers costs almost nothing.
  Our development questions chose layer 24 (two thirds of the depth) over 12 and 18 for layer averages.
- CoRe's temperature was grid-searched per model (0.001 for some models, 0.1 for others). We search {0.01, 0.1} on the
  development questions.

**What we implement** (`src/earned_retrieval/attention/head_scores.py`, `head_select.py`, job `20_heads.sh`): per-head
document masses with the same prediction-aligned rows as everywhere else; head ranking by the QR score and by the CoRe
score on the 200 development questions; K ∈ {4, 8, 16, 32} and the length exponent chosen by development within-step
AUC (the E1 criterion); evaluation on held-out questions against the layer-24 average, the retriever's rank, and
rank + heads; then the RQ3 adapter conditions and the RQ2 replay again with head-selected attention. For RQ2 the
"documents" are the passages shown at earlier steps and the "query" is the search query the agent writes.

## 2. Evidence-blocked rollouts (a causal version of "lucky")

**LiveBrowseComp** (arXiv:2605.28721, May 2026) diagnoses "intrinsic knowledge dependence" with three protocols:
closed-book answering, **evidence-blocked search** (on BrowseComp-Plus, the evidence and gold documents are removed from
the index, leaving irrelevant and hard-negative documents), and trajectory analysis. Reported: blocked scores fall
*below* closed-book scores for every model (average pass@4 26.1 closed-book against 6.2 blocked), and evidence-use
rates stay under one third even when the evidence is retrieved.

Related: "Retrieval, Reward, and Training Protocols: What Matters in Training Search Agents?" (arXiv:2605.27881) reports
that when supporting documents are missing from the corpus, the agent can earn reward by guessing from memory, which
adds noise to policy optimisation. That is our "lucky" trajectory on the agent-training side.
"When Is Enough Not Enough? Illusory Completion in Search Agents" (arXiv:2602.07549) and VERITAS (arXiv:2510.13272)
study correct answers reached without verified evidence.

**What we implement** (`er rollout --block-gold`, job `21_blockgold.sh`): the gold passages of each question can never
be returned; everything else is unchanged. We report EM with and without blocking, and the blocked EM separately for
questions whose normal run was faithful, lucky or wrong. We do not run a closed-book condition: the Search-R1 agent
decides by itself when to search, and removing the search tool would change its prompt.
What it can show: how much of the agent's accuracy does not depend on the annotated evidence. What it cannot show:
whether the agent used the evidence when it was there.

## 3. Fine-tuning recipes of the cited papers (for the "full fine-tuning" ablation)

| | Agentic-R (Liu et al., 2026) | LRAT (Zhou et al., SIGIR 2026) |
|---|---|---|
| base retriever | **e5-base-v2** (the encoder we use) | multilingual-e5-large-instruct, Qwen3-Embedding-0.6B |
| loss | contrastive over 1 positive + sampled negatives + in-batch (and cross-device) negatives | InfoNCE weighted by reasoning length |
| temperature | 0.01 | 0.02 |
| learning rate | 2e-5 | 1e-6 |
| batch | 32 per GPU on 8 GPUs | 32 |
| group size | 16 passages per query | 10 |
| epochs | 2 | 2 |
| max length | 512 | 512 |
| query input | `question [SEP] sub-query` | — |
| source | **verified in the repository**: `third_party/Agentic-R/tevatron/scripts/train_agentic-R.sh` | fetched summary of the paper; not verified |

We use the Agentic-R recipe (`src/earned_retrieval/adapter/finetune.py`, job `03_finetune.sh`) because it fine-tunes the
same encoder. Differences forced by one 8 GB GPU: 16 queries per batch instead of 8 × 32, maximum length 256 (the
length our index is built with), negatives from the frozen retriever's top 100 (they sample among 20 labelled
candidates). LRAT also reports that results "generally improve as the training dataset grows" and that gains persist
for very large agents (summary-sourced); our data-share ablation (10 / 25 / 50 / 100 % of the trajectories) asks the
same question at our scale.

## 4. RLHF and reward modelling, as far as it touches this project

I found no paper that trains a dense retriever for a search agent with a reward model learned from human feedback.
What exists splits into three groups.

**Reward models for retrieval, RLHF-inspired**
- **Reward-RAG** (arXiv:2410.03780): builds a reward model from relevance feedback, with a critic LLM prompted to imitate
  human preferences from a small set of examples, and fine-tunes the retriever on the data that model labels.
- **RAG-Reward** (arXiv:2501.13264): reward models and RLHF for the *generator* of a RAG system; releases 35K preference
  annotations.
- **R3** (arXiv:2510.24652): reinforcement learning inside the RAG loop for the retriever, with answer correctness as
  the signal; reports a 5.2 % improvement.

**Reward design and credit assignment for search agents** (the agent is trained, not the retriever)
- "Beyond Outcome Rewards: Constructing and Assigning Retrieval Credit for Search Agents" (arXiv:2610.10179, Oct 2026)
  and CASI (arXiv:2610.20293, Oct 2026): credit for individual retrieval calls. Only fragments seen.
- CW-GRPO (arXiv:2604.14267): an LLM judge scores each search round and rescales the outcome advantage.
  RICE-PO (arXiv:2605.26352), PiCA (arXiv:2605.09287): critic-free and pivot-based step rewards.
- "Retrieval, Reward, and Training Protocols" (arXiv:2605.27881): the retrieval environment matters more than the RL
  algorithm; the plain outcome reward is competitive; process-level credit can over-correct.
- VERITAS (arXiv:2510.13272): faithfulness terms in the reward. PathRouter (cited in our report): down-weights shortcut
  successes in the reward.

**Implicit human feedback**
- LRAT frames agent trajectories the way learning-to-rank framed click logs: browsing actions as implicit feedback.
- A March 2026 post on training arXiv retrieval agents suggests user clicks as a future training signal; no results.

**How this relates to our questions.** RQ1's conditions are the retriever-side analogue of reward shaping: C1 is the
plain outcome signal, C2 and C3 gate or re-weight it by evidence, exactly what PathRouter and VERITAS do to the agent's
reward. Our result (no gain from gating) is in line with the finding of arXiv:2605.27881 that the simple outcome signal
is hard to beat. An RLHF version of our study would replace the annotated-evidence label by a learned reward model of
passage usefulness (Reward-RAG, or Critic-R's critic, which we cite). We have no human preference data, so this stays a
note; it is not among the queued experiments.

## 5. Papers from October–November 2026 found in the scan

- **T-Search** (arXiv:2610.06782): an LLM fine-tuned to act as the retriever; releases benchmarks with gold evidence.
- **CORE** (arXiv:2611.07859): training-free coarse-to-fine search with context management that suppresses repeated
  snippets; evaluated on BrowseComp-Plus variants. Close to our read-passage demotion.
- **Agentic Systems Need Multi-Run Evaluation** (arXiv:2611.31266): retrieval is the largest source of run-to-run
  divergence (43.9 %). Supports the single-machine baseline and the extra seeds.
- **RMIT-ADM+S at TREC RAG 2026** (arXiv:2611.16425): in its ablations the writer model and adjacent-chunk expansion
  mattered most.
- **Beyond Semantic Similarity: Performance and Costs of Agentic Retrieval** (arXiv:2610.05750).
- **Can Search Agents Correct Their Own Errors?** (arXiv:2611.30243): only fragments seen.
- Earlier in 2026 and close to our adapter: **Navigation-Informed Embeddings** (arXiv:2608.15956), adapting a deployed
  dense retriever from agent search traces without labels or judges.

Nothing found tests evidence-coverage filtering of retriever training data, or attention as retriever supervision for
a search agent. The searches were limited, so this is "not found", not "does not exist".

## 6. Datasets and benchmarks

- **2WikiMultiHopQA** (Ho et al., 2020): 10 paragraphs per question, 2 or 4 gold; same format as HotpotQA; loaded from
  the Hub mirror `framolfese/2WikiMultihopQA` (checked on the laptop). Used as the third dataset (job `10_twowiki.sh`).
- **AgenticRAGTracer** (arXiv:2602.19127, ACL 2026 Findings): 1,305 questions with hop-level annotations; would allow
  turn-specific relevance. Not used yet.
- **BrowseComp-Plus** (ACL 2026): 830 queries, 100K long web documents, evidence labelled; what the newest retriever
  papers report on. No train split, and a 3B agent reading three passages is not built for it. Not used.
- BRIGHT-Pro, InfoSeek-Eval, LiveBrowseComp, TREC RAG 2026: no passage-level gold for a multi-hop agent on a small fixed
  corpus. Not used.

## Sources

https://arxiv.org/abs/2506.09944 · https://arxiv.org/abs/2510.02219 · https://arxiv.org/pdf/2602.22591 ·
https://arxiv.org/abs/2604.24608 · https://arxiv.org/html/2602.19969 · https://arxiv.org/abs/2604.17237 ·
https://arxiv.org/pdf/2605.28721 · https://arxiv.org/pdf/2605.27881 · https://arxiv.org/html/2602.07549v1 ·
https://arxiv.org/html/2510.13272v2 · https://arxiv.org/html/2601.11888v1 · https://arxiv.org/abs/2604.04949 ·
https://arxiv.org/abs/2410.03780 · https://arxiv.org/html/2501.13264v2 · https://arxiv.org/html/2510.24652v1 ·
https://arxiv.org/pdf/2610.10179 · https://arxiv.org/pdf/2610.20293 · https://arxiv.org/html/2604.14267v2 ·
https://arxiv.org/pdf/2610.06782 · https://arxiv.org/pdf/2611.07859 · https://arxiv.org/abs/2611.31266 ·
https://arxiv.org/pdf/2611.16425 · https://arxiv.org/pdf/2610.05750 · https://arxiv.org/pdf/2611.30243 ·
https://arxiv.org/pdf/2608.15956 · https://arxiv.org/abs/2602.19127 · https://aclanthology.org/2026.acl-long.1023/
