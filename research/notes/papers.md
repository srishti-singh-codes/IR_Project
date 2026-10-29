# Related work — reading list (proposal references)

| # | Paper | Venue | Code / model | Role in our project |
|---|---|---|---|---|
| 1 | Critic-R: Improving Agentic Search using Instruction-tuned Retrievers with NL Introspective Feedback (Alam, Salemi, Zamani) | Findings EMNLP 2026, arXiv 2606.00590 | github.com/zarif98sjs/Critic-R, HF zarif98sjs/Critic-Embed | Table 1(a) Critic-Embed row; critic labels (Phase 2); ablation shows post-read reasoning carries the signal → RQ3 |
| 2 | ITER: Interaction-Aware Retrieval for Agentic Search (Chen et al.) | arXiv 2608.27912 | github.com/ielab/ITER, HF ielabgroup/iter | redundancy negatives; history-conditioned query; Phase 2 |
| 3 | BrowseComp-Plus (Chen et al.) | ACL 2026, arXiv 2508.06600 | github.com/texttron/BrowseComp-Plus | Phase 2 benchmark |
| 4 | AgentIR: Reasoning-Aware Retrieval for Deep Research Agents (Chen et al.) | arXiv 2603.04384 | github.com/texttron/AgentIR, HF Tevatron/AgentIR-4B | `+ reasoning` input condition; Phase 2 model |
| 5 | Distilling Knowledge from Reader to Retriever (Izacard & Grave) | ICLR 2021 | github.com/facebookresearch/FiD | attention-as-label precedent (C4) |
| 6 | Search-R1 (Jin et al.) | COLM 2025, arXiv 2503.09516 / 2505.15117 | github.com/PeterGriffinJin/Search-R1, HF PeterJinGo/search-r1-v03 | the frozen agent |
| 7 | Agentic-R: Learning to Retrieve for Agentic Search (Liu et al.) | Findings ACL 2026, arXiv 2601.11888 | github.com/8421BCD/Agentic-R, HF liuwenhan/Agentic-R_e5 | Table 1(a) row; `Q [SEP] q_t` input; policy-shift finding (RQ4) |
| 8 | History-Aware Conversational Dense Retrieval (Mo et al.) | Findings ACL 2024 | github.com/fengranMark/HAConvDR | oracle history selection rule |
| 9 | REPLUG (Shi et al.) | NAACL 2024 | — | single-turn LM-feedback retriever training |
| 10 | DRAGIN (Su et al.) | ACL 2024 | github.com/oneal2000/DRAGIN | attention-based token selection for queries (φ) |
| 11 | PathRouter (Wang et al.) | arXiv 2606.16409 | no code | lucky-answer statistics (42% / 47%); Graph-R1 setting |
| 12 | Multi-hop Reasoning via Early Knowledge Alignment (Wang et al.) | arXiv 2512.20144 | github.com/yxzwang/EarlyKnowledgeAlignment | retrieve-before-plan ablation |
| 13 | Attention-Driven Keyword Extraction for Conversational RAG (Zhao & Huang) | CAICE 2026 | no code found | attention keyword selection, human turns |
| 14 | Learning to Retrieve from Agent Trajectories — LRAT (Zhou et al.) | SIGIR 2026, arXiv 2604.04949 | github.com/Yuqi-Zhou/LRAT, HF Yuqi-Zhou/LRAT-Train | "all trajectories" label baseline C1′; browse signals; Phase 2 |
| 15 | Superintelligent Retrieval Agent — SIRA (Yang et al., Meta/Rice) | arXiv 2605.06647 | github.com/facebookresearch/sira | one-shot LLM-controlled BM25 beats E5 on BEIR; Search-R1 (E5) < plain E5 on avg R@10; counter-framing to RQ2, answer-coverage metric caveat; not a baseline row (notes: survey_extra.md) |
| 16 | Revisiting Text Ranking in Deep Research (Meng, Ou, MacAvaney, Dalton) | SIGIR 2026, arXiv 2602.21456 | github.com/ChuanMeng/text-ranking-in-deep-research | reranking helps frozen-agent recall/accuracy and cuts search calls → candidate cross-encoder baseline row; Q+R rewriting supports `+ reasoning` condition; BM25 strong on passages (notes: survey_extra.md) |

Also pinned: Graph-R1 (github.com/LHRLAB/Graph-R1, ICML 2026) for the dataset setting, FlashRAG for wiki-18.
