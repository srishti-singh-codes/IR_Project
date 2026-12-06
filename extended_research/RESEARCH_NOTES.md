# Research notes for the extended experiments

Written 5 Dec 2026; section 7 added 6 Dec after the ten papers of the literature survey were read in full.
Sections 1 to 6 come from web searches and from the reference repositories in `third_party/`.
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

## 7. The ten papers of the literature survey, read in full (6 Dec 2026, evening)

The PDFs are in `research/papers/litreture survey/`. Each was read end to end, appendices included, against a fixed
list of questions, and the statements below were then checked against the text. Page numbers are PDF pages.
Sections 1 to 6 above are still from abstracts unless they say otherwise, and the papers named there that are not
among these ten (LiveBrowseComp, arXiv:2605.27881, QRHead, CoRe and the others) remain unchecked.

### What each paper does, in the terms of our questions

| paper | what is trained | which trajectories are kept | what a positive is | retriever input | what is reported |
|---|---|---|---|---|---|
| **AgentIR** (arXiv:2603.04384) | Qwen3-Embedding-4B, LoRA | correct final answer only: 250 of 500 rollouts, 5,238 instances (p6, p17). Not ablated. | top of an LLM reranking that is shown the true answer, with the gold documents prepended to the candidates | current reasoning + query | accuracy, recall over the whole trajectory. No seeds, no tests. |
| **ITER** (arXiv:2608.27912) | Qwen3-Embedding-0.6B and 4B | correct only: 20,893 of 40,000 (p7). Not ablated. | documents opened after the search and judged relevant by an LLM verifier. Negatives in three tiers; "redundancy" negatives are documents opened earlier and judged relevant. | question + sub-query + earlier sub-queries. Reasoning is a variant, not the default. | task success, search recall. McNemar tests. |
| **LRAT** (arXiv:2604.04949) | Qwen3-Embedding-0.6B, multilingual-e5-large-instruct | completed and judged correct: 26,482 of 34,619 (p6, p7) | browsed documents that an LLM judge says the next reasoning step uses; weighted by the length of that reasoning | sub-query only | success, evidence recall on BrowseComp-Plus. One agent seed, no tests. |
| **Agentic-R** (Findings of ACL 2026) | e5-base-v2 | no trajectory filter; the label is per passage | top candidate if the agent, continued from that passage alone, answers correctly (GAC = 1) and an LLM relevance score is at least 60 (p4, p5) | question [SEP] sub-query | EM only. No retrieval metric, no seeds, no tests. |
| **Critic-R** (arXiv:2606.00590) | stella_en_400M_v5 | correct final answer only (p4). Not ablated. | document sets a critic LLM accepted; sets it rejected in the same call are negatives | sub-query + an instruction rewritten by the critic | EM and F1 only. No tests. |
| **PathRouter** (arXiv:2606.16409) | the agent (GRPO); no retriever | — | — | the agent's query | F1, EM, evidence overlap |
| **Early Knowledge Alignment** (arXiv:2512.20144) | the agent (RL); no retriever | — | — | the question alone, once, before planning | EM, F1 |
| **SIRA** (arXiv:2605.06647) | nothing | — | — | BM25 with LLM expansions | Recall@10, nDCG@10 |
| **Revisiting Text Ranking in Deep Research** (SIGIR 2026) | nothing | — | — | the agent's query; an LLM rewrite with or without the reasoning | recall, accuracy |
| **ADKE** (Zhao and Huang, CAICE 2026) | nothing | — | — | LLM rewrite, attention keywords, or both | MRR, MAP, NDCG@3, Recall |

### What it means for our results

**RQ1 (evidence filter against answer filter).** None of the ten tests it. Four papers keep only trajectories with a
correct final answer (AgentIR, ITER, LRAT, Critic-R) and none of them compares that filter with another one, with
one exception: LRAT's Table 3 (p15) trains on 10K correct and on 10K incorrect trajectories. BrowseComp-Plus success
for three agents: base 9.0 / 38.2 / 43.9, incorrect 10.7 / 43.6 / 50.6, correct 11.8 / 45.3 / 52.6. Wrong-answer
trajectories give most of the gain, and the authors say so. That is the nearest published result to ours and it
points the same way: the quality label on a trajectory matters little. Agentic-R's label ablation (p8) removes the
answer-correctness part or the relevance part of its per-passage label: average EM 42.26, 41.14, 40.60, no retrieval
metric and no intervals. PathRouter applies the same distinction as ours to the agent's reward, not to a retriever:
a "shortcut" or "lucky" success (answer correct, evidence overlap below 0.1) gets its advantage scaled by 0.5; that
weight is never isolated from the other parts of the method (p4, p7).

**Lucky answers (job 21).** PathRouter measures shortcut successes at 23, 27 and 16 % of its GRPO baseline's
trajectories on HotpotQA, 2Wiki and MuSiQue (Figure 3, p7; 40 to 48 % of the correct ones by my arithmetic) and says
they come from parametric memory, on the strength of three cases and no evidence-removed condition (p13 to p16). Our
blocked run tests that assumption for Search-R1 3B and finds reading, not recall. Two things in the papers agree with
our reading: LRAT reports that with a 30B agent accuracy falls to zero when no evidence document was browsed (p8,
observational), and PathRouter's UAR metric (share of answer tokens absent from every retrieved passage, p5) is the
same idea as our string test. PathRouter also has closed-book rows (3B, GRPO without retrieval: F1 25.3, 28.5, 8.1,
p6), far above our 0.5 to 0.7 % exact match when the answer string is never shown. The settings differ too much to
compare, but it suggests a run we do not have: the same agent with a search tool that returns nothing.

**Demotion (jobs 04, 05).** ITER is the closest work and its result leans the other way. In its trajectories 52.1 %
of the top-10 results from the second search on had appeared before (p5). Teaching the retriever to demote documents
the agent has already opened ("redundancy negatives") raises BrowseComp-Plus success from 40.8 to 46.6 and search
recall from .561 to .636; on the Wikipedia benchmark (InfoSeek-Eval) the same change is worth 0.7 points (p15). Our
hard filter raised coverage and not exact match. The differences: learned demotion against a hard filter at
inference; an agent that can reopen earlier documents against one that cannot; long web documents against Wikipedia
paragraphs. Our result should be stated as holding for a hard filter on this agent, and ITER cited next to it.

**RQ2 (what the retriever is given).** The papers agree with our ranking of inputs and disagree with our null for
large instruction-following embedders. AgentIR's Table 3 (p10), with a retriever fine-tuned for each input: the
current reasoning is best; earlier turns add nothing; adding the retrieved documents hurts. ITER's Table 3 (p15):
adding visited documents or the agent's notes on them lowers recall; reasoning helps with the training agent and
lowers recall with five unseen agents (p13, p14). Agentic-R: removing the question costs 0.7 EM, adding earlier
queries costs up to 6 points with another agent (p8, p15). Against our statement that reasoning does not help an
untuned retriever: AgentIR's Table 2 (p9) gives the untuned Qwen3-Embedding-4B with reasoning +6.2, +4.9, −0.2 and
+3.1 points of trajectory recall for four agents, and Revisiting Text Ranking gets +3.7 recall for an untuned 8B
embedder when the reasoning passes through an LLM rewrite, with no gain from the rewrite alone and a loss for BM25
(p9). Neither separates evidence the agent has not yet seen from evidence it re-finds, and none of the ten splits any
input effect by search turn. Our null is therefore a statement about E5-base on Wikipedia multi-hop questions.

**RQ3 (weights on positives) and attention.** No paper uses attention as supervision. The nearest thing is the
reasoning-length weight of LRAT and ITER: in LRAT's ablation it adds +0.4, +3.5 and −0.7 points for three agents and
is presented as a gain (Figure 7, p14). ADKE supports two of our observations by analogy: heads chosen on validation
data beat the layer average (BM25 MRR 44.6 against 42.9), and with a dense retriever attention keywords alone do not
beat the plain LLM rewrite (ANCE MRR 36.8 against 37.2; only rewrite plus keywords does, 39.5; p6).

**Whether the retriever changes the answers.** On Wikipedia multi-hop questions the published gains are small and
untested: Critic-Embed over its base, +1.4, +1.3 and +0.6 EM on HotpotQA, 2Wiki and MuSiQue (p7); Agentic-R over E5,
+0.5 to +5.3 EM (p7). On BrowseComp-Plus the retriever matters a great deal: accuracy 0.406 to 0.572 across retrievers,
0.689 with reranking (Revisiting Text Ranking, p6, p8). The same paper reports accuracy 0.346, 0.422 and 0.421 for
one agent and retriever under three versions of the serving library (p5), which is the run-to-run noise our
single-machine baseline and seeds were meant to control.

**Early Knowledge Alignment** retrieves once with the question alone before the agent plans and retrains the agent
with those passages in its prompt (p4); it never joins the question to a sub-query. It is not evidence for or against
our finding that the question helps the first search and hurts later ones.

**The submitted report's related-work statements** were compared with the above and hold, with one imprecision:
ITER's default input is the question, the sub-query and the earlier sub-queries; the reasoning is a variant.

**Recipes.** The LRAT settings in section 3 are now checked against the paper (temperature 0.02, learning rate 1e-6,
batch 32, group size 10, 2 epochs, maximum length 512; p13). ITER uses the same.
