# Survey additions — two papers added by the project lead

Notes written from the plain-text extractions of the arXiv versions (SIRA v3, 24 Aug 2026; Meng and Ou, SIGIR '26 version v2). Numbers are copied from the cited tables; nothing was re-run. Our setting for comparison: frozen Search-R1 3B, top-3 passages per call, 44,666-passage union corpus (HotpotQA + MuSiQue), BM25 / E5 / Agentic-R / Critic-Embed, metrics EM, F1, Rec., Uns.

---

## 15. SIRA — Superintelligent Retrieval Agent (Yang, Han, Ma, Chen, Shrivastava; Meta / Rice) — arXiv 2605.06647

**Problem.** Agentic search treats the retriever as a black box and compensates by querying repeatedly and reading snippets, so later queries are conditioned on earlier results (the authors' "retrieval-context advantage"). They ask how far retrieval can go if the LLM must commit to one corpus-aware retrieval action before seeing any result.

**Method.** Training-free, frozen LLM (Qwen3.6-35B-A3B-FP8), BM25 only.
- *Corpus side (offline):* the LLM proposes search vocabulary absent from each document (aliases, abbreviations); terms pass a document-frequency (DF) filter and are added to the index as atomic n-grams.
- *Query side (online):* the LLM writes an "expected-response sketch" (terms the answer document should contain, explicitly not the answer itself). Terms are kept only if $0 < \mathrm{DF}(t) \le \tau\,|C|$, where $\mathrm{DF}(t)$ is the number of documents containing $t$, $|C|$ the corpus size and $\tau$ a threshold (value not given in the text).
- *Single call:* $\mathrm{score}(d)=\mathrm{BM25}(q_{orig},d)+w\cdot\mathrm{BM25}(q_{exp},d)$, with $q_{exp}$ the filtered expansion and $w$ the expansion weight (value not given).
- For BrowseComp-Wikipedia the corpus-side LLM enrichment is replaced by Wikipedia category tokens, and the agent may issue several BM25 calls under a 100-page budget (not strictly one-shot).

**Experiments and headline numbers.**
- *Ten BEIR sets, Table 2.* Avg Recall@10: SIRA 0.691, E5-base-v2 0.648, SPLADE 0.625, Search-R1 (E5) 0.616, BM25 0.530. Avg NDCG@10: SIRA 0.572, E5 0.543, Search-R1 (E5) 0.522, BM25 0.425. Best Recall@10 on 8 of 10 sets. HotpotQA R@10: SIRA 0.754, E5 0.728, Search-R1 (E5) 0.671. NQ R@10: SIRA 0.788, Search-R1 (E5) 0.789.
- *Answer coverage, Figure 3.* Gold answer string appears in the retrieved text: NQ 84.7 / HotpotQA 77.6 at top-10 (80.4 / 73.1 at top-5), compared with best reported end-to-end accuracies of 71.2 (HiPRAG, NQ) and 69.0 (E-GRPO, HotpotQA). Baseline numbers are copied from other papers.
- *BrowseComp-Wikipedia (new, 232 queries, 25.6M pages), Table 3.* SIRA with Claude 4.6 Opus: Recall@1/10/100 = 9.70 / 15.27 / 36.14; best Perplexity agent per budget (up to 100 turns, Claude 4.6 Opus or GPT-5.4): 3.02 / 6.90 / 32.33.

**Limitations.**
- No ablations (DF filter, corpus enrichment, $w$) and no latency or cost numbers, despite efficiency being a selling point; no variance or significance tests.
- The comparison is uneven: SIRA uses a 35B LLM that offline-enriches the corpus; the Search-R1 baseline is a released checkpoint (size not stated in the text) that was trained on NQ and HotpotQA. How multi-round Recall@10 is computed for Search-R1 is not stated.
- Answer coverage is string containment, not supporting evidence, and is compared against generated-answer accuracy from other papers; the authors acknowledge the mismatch.
- The "one query" claim holds for BEIR only. Section 3.1 says top-k candidates are picked "based on relevance with the query" after BM25, without saying how.
- Untested on corpora outside the LLM's pretraining distribution.

**Relevance to Earned-Not-Lucky.**
- *Baselines.* Not a drop-in baseline: the frozen LLM is not our agent, and the method needs 35B-scale offline enrichment. A cheap cousin is worth one footnote-level row at most (DF-filtered query expansion on BM25). Do not add it to Table 1(a).
- *Framing and RQ2.* It argues the opposite design philosophy (pre-commit, no reading) from RQ2 (condition the retriever on history and reasoning). Its useful point for us is that Search-R1 (E5) loses to plain E5 on average (0.616 vs 0.648 R@10): agent sub-queries can be worse retrieval inputs than the original question. That supports the premise that the retriever-side input is a lever, and gives a sanity row: retrieve with the original question $Q$ only (one-shot, no agent).
- *Metrics.* Answer-string coverage is precisely the kind of signal that can be "lucky" (answer string present, passage not supporting). Keep gold-passage Rec. and Uns. and cite this paper as the case where coverage is used instead.
- *Terminology.* Treat "agentic retrieval" here as a design where the LLM controls the retrieval action. Do not let it redefine our "frozen agent, trainable retrieval side" framing.

---

## 16. Revisiting Text Ranking in Deep Research (Meng, Ou, MacAvaney, Dalton; Edinburgh / Glasgow) — SIGIR '26, arXiv 2602.21456

**Problem.** Deep-research agents are usually built on opaque web-search APIs, so it is unclear whether standard text-ranking findings (neural beats BM25, deeper reranking helps, reasoning rerankers help) hold when the consumer of the ranking is an LLM agent issuing its own queries. Three questions: RQ1 retrieval unit (document vs passage) and retriever family; RQ2 reranking (retriever, reranker, depth); RQ3 mismatch between agent-issued queries and the questions rankers were trained on.

**Method.** A reproducibility study on BrowseComp-Plus (830 queries, 100,195 documents), plus a passage corpus the authors build (2.77M passages of at most 250 words, spaCy split, title prepended; Max-P maps passage scores back to documents for evaluation). Agents: gpt-oss-20b and GLM-4.7-Flash (30B), ReAct loop, top-5 returned per search, documents truncated to 512 tokens. Retrievers: BM25 (Pyserini, $k_1=0.9$, $b=0.4$), SPLADE-v3, RepLLaMA, Qwen3-Embed-8B, ColBERTv2. Pointwise rerankers: monoT5-3B, RankLLaMA-7B, Rank1-7B (reasoning), depths 10 / 20 / 50. Their one new method is query-to-question (Q2Q): an LLM rewrites the agent's query $q_t$ into a natural-language question, $\tilde q_t=g(q_t)$, or $\tilde q_t=g(q_t,s_t)$ when it also sees the agent's latest reasoning trace $s_t$.

**Experiments and headline numbers** (gpt-oss-20b unless stated; Recall / Accuracy).
- *Passage vs document, Table 3.* BM25 on passages 0.616 / 0.572 (best of all settings) against 0.366 / 0.259 on documents. SPLADE-v3 0.545 / 0.516, ColBERTv2 0.552 / 0.521, Qwen3-Embed-8B 0.470 / 0.417 (passages). Passages also raised the completion rate (0.980 vs 0.824 for SPLADE-v3), since agents hit the context limit less often.
- *BM25 sensitivity, Table 7.* Indexing only the first 512 document tokens: 0.642 / 0.513; $k_1=10, b=1$: 0.647 / 0.506. Parameters were tuned on the evaluation queries (acknowledged).
- *Reranking, Table 8.* BM25 + monoT5 ($d=50$): 0.716 / 0.689 with 27.57 search calls, versus 0.616 / 0.572 / 30.97 without reranking (+16% recall, +20% accuracy, 11% fewer calls). Depth helps monotonically. Rank1 (reasoning) shows no clear edge over monoT5 or RankLLaMA. GLM-4.7-Flash (Table 9): BM25 0.581 / 0.445 rises to 0.696 / 0.586 with monoT5 at $d=50$.
- *Q2Q, Tables 11 and 13 (Rank1 with Q+R: 0.617 / 0.580 to 0.638 / 0.613).* With the reasoning trace (Q+R), SPLADE-v3 goes 0.545 / 0.516 to 0.585 / 0.557 (significant, paired t-test); Qwen3-Embed-8B 0.470 / 0.417 to 0.507 / 0.459. Question-only rewriting does not help, and any rewriting hurts BM25 (0.616 / 0.572 to 0.583 / 0.557 with Q+R).

**Limitations.** Two agents only, both large reasoning models issuing web-style quoted queries; three rerankers, all pointwise and trained on MS MARCO; BrowseComp-Plus only; BM25 tuned on test queries; no cost accounting for the extra reranker or Q2Q LLM calls; GLM runs omit some configurations for compute reasons.

**Relevance to Earned-Not-Lucky.**
- *Baselines.* This is the strongest argument yet to add a cross-encoder reranker row to Table 1(a): reranking improves both recall and answer accuracy and cuts search calls, and it needs no training. It attacks the same failure our adapter targets (wrong passages in the top-3) from the scoring side. Suggest E5 top-20 reranked to top-3 with a small cross-encoder that runs on MPS (the paper used monoT5-3B; a smaller model is our choice, untested here), reported with Rec. and turns.
- *Interaction with labels.* A reranker changes which passages the agent reads, so faithful / lucky labels change too. Run the labelling on reranked rollouts as a separate condition, never mixed into the E1 labelled set.
- *RQ2.* Q+R helping while Q-only does not matches our "+ reasoning" input condition. Their gain comes from an LLM rewrite, ours from encoding the reasoning, so it is supporting evidence rather than a replication.
- *Caution.* Their agents issue quoted, keyword-style queries, which favour BM25. Search-R1 3B typically asks short natural-language sub-questions (to be checked on our trajectories), so the mismatch finding may not carry over; our BM25 row already uses the same $k_1$, $b$ on passages, where they report low length-normalisation sensitivity.
- *Metrics.* Adopt their completion rate (answers before the turn or context limit) as an extra column, and cite their BrowseComp-Plus numbers as context for Phase 2.
