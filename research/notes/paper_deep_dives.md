# Paper deep dives: ADKE, EKA, PathRouter

Team reference for the three papers behind RQ2/RQ3 (attention), the EKA ablation, and the RQ1 label-routing idea.
Sources: the three papers (text extractions), and the project lead's three ChatGPT walkthroughs (ADKE chat with the
long design recommendation; EKA chat; PathRouter chat). Every number below was checked against the paper text; where
the chat and the paper differ, the paper wins and the difference is noted.

---

## 1. ADKE: Attention-Driven Keyword Extraction for Conversational RAG (Zhao & Huang, CAICE 2026)

### Problem
Conversational search needs a self-contained retrieval query from a dialogue history. LLM query rewriting (a) omits
keywords from earlier turns and (b) hallucinates terms not in the history. ADKE's claim: the attention the rewriting
LLM pays to the history *while writing the rewrite* already says which history words matter, so keywords can be
recovered at no extra generation cost.

### Method step by step
Notation: the LLM reads history $H$ and produces rewrite tokens $i=1..m$. $A^{(l,h)}_{ij}$ is the attention from
output token $i$ to history token $j$ at layer $l$, head $h$. $\mathcal{D}_{\text{non-stop}}$ is the set of
non-stopword history tokens.

1. **Aggregate attention into a per-history-token importance score.** Two options:
   - Layer average: $A^{(l)}_{ij} = \tfrac{1}{H}\sum_h A^{(l,h)}_{ij}$, then $s^{(l)}_j = \sum_{i=1}^{m} A^{(l)}_{ij}$ (Eq. 5).
   - Expert heads: per head $s^{(l,h)}_j = \sum_i A^{(l,h)}_{ij}$ (Eq. 6); evaluate each head's retrieval accuracy on a
     validation set, keep the top-$K$ heads $\mathcal{E}$, and ensemble $s_j = \tfrac{1}{|\mathcal{E}|}\sum_{(l,h)\in\mathcal{E}} s^{(l,h)}_j$ (Eq. 7).
2. **Choose which output tokens to extract from, by attention entropy (AE).** Renormalise each output token's attention
   over non-stopword history: $\tilde A^{(l,h)}_{ij} = A^{(l,h)}_{ij} / \sum_{k\in\mathcal{D}_{\text{non-stop}}} A^{(l,h)}_{ik}$ (Eq. 10);
   entropy $\mathcal{H}_i = -\sum_{j\in\mathcal{D}_{\text{non-stop}}} \tilde A_{ij}\log \tilde A_{ij}$ (Eq. 11);
   keep the top-$\alpha$% output tokens by entropy, $\mathcal{T}_{\text{selected}} = \text{top}_\alpha(\{t_i\}, \mathcal{H}_i)$ (Eq. 12).
   High entropy = diffuse attention across turns = informative ("integration" tokens); low entropy = narrowly
   syntactic. Score then uses only those rows: $s_j = \sum_{i\in\mathcal{T}_{\text{selected}}} A_{ij}$ (Eq. 13).
3. **Top-K keywords per selected token, then union.** $\mathcal{K}_i = \text{topK}(\{w_j\}, A_{ij})$ (Eq. 8),
   $\mathcal{K} = \bigcup_{i\in\mathcal{T}_{\text{selected}}}\mathcal{K}_i$ with deduplication (Eq. 9); $w_j$ is the word of token $j$.
4. **Hybrid retrieval.** Either keywords alone, $\text{Retrieve}(\mathcal{K})$, or the hybrid
   $q''_n = q'_n \oplus \mathcal{K}$, $\mathcal{D}_{\text{hybrid}} = \text{Retrieve}(q''_n)$ (Eqs. 15–16), where $q'_n$ is the LLM rewrite.
5. **Keyword-based context compression (KBC) for generation.** Keep a turn iff its summed importance exceeds a
   validation-tuned threshold: $H_{\text{compressed}} = \{(q_i,r_i) \mid \sum_{j\in(q_i,r_i)} s_j > \theta\}$ (Eq. 17).

### Experiments and numbers
- Dataset CORAL (multi-turn conversational RAG); rewriters Qwen2.5 0.5B/1.5B/3B/7B; retrievers BM25 and ANCE;
  metrics MRR, MAP, NDCG@3, Recall@20/100.
- Table 1 (Qwen2.5-1.5B): BM25 rewrite NDCG@3 33.1 -> layer-avg keywords 35.1 -> expert ensemble 36.7 -> hybrid 37.1
  (Recall@20 60.5 -> 67.7). ANCE rewrite 29.8 -> layer-avg keywords **27.8** (worse) -> expert ensemble 29.1 -> hybrid 31.9.
- $K=3$ keywords per token is best (NDCG@3 35.2), declining beyond. Highest-entropy tokens beat lowest-entropy;
  optimum 50–70%, peak NDCG@3 35.8 at 60%.
- Best single layers at 60–70% depth: 0.5B layer 20 (33.8), 1.5B layer 17 (34.9), 3B layer 22 (35.7), 7B layer 15 (36.4).
  Head spread is large (Qwen-7B layer 15: best head 35.2, worst 12.7). Scale adds only 2–3 NDCG@3 points 0.5B -> 7B.
- Table 2 (generation, Qwen-7B): KBC BLEU-1/ROUGE-L/Cit.Rec/Cit.Prec 26.4/17.9/15.3/33.8 vs raw history 23.3/15.1/14.3/27.5.

### Limitations and caveats the chat flagged
- One dataset, one model family; the authors admit layer/head choices may not transfer; extraction is uniform across turns.
- Keywords alone can hurt a dense retriever (ANCE); the paper's own evidence supports hybrid, not replacement.
- "Zero additional cost" holds only if attention is already materialised; with fused attention kernels it is not.
- 60%, K=3 and the layer picks are empirical settings for human dialogue; none is known to hold for a Search-R1 agent
  whose "history" is its own reasoning, previous queries and retrieved passages.
- Bag-of-words extraction loses negation and relations ("not the founder" -> "founder").

### What we take for our project
The pre-search signal of RQ2: attention from the agent's generated sub-query tokens $q_t$ back to its history
$s_t$, entropy-based row selection, top-3 attended words per row, dedupe, and the hybrid rule "intact $q_t$ plus a
short selected context". We replace the rewriting LLM with the agent itself (no extra call), reconstruct spans
rather than word bags, and treat $\alpha$, $K$, layer/heads and the 64-token budget as a dev-set grid.

---

## 2. EKA: Multi-hop Reasoning via Early Knowledge Alignment

### Problem
Iterative RAG agents (Search-R1, Graph-R1) write their first plan and first query before seeing any corpus evidence,
so the plan rests on parametric guesses: a wrong bridge entity, an over-packed query, or a wrong assumption about
how facts are phrased in the corpus. Once in the history, the error propagates ("plan failure"); a *successful*
search for the wrong entity's birthday still leads to the wrong answer.

### Method step by step
1. **Initial retrieval with the raw question** before any generation: $P_0 = \text{Retrieve}(q, D, k)$ (Eq. 5), with
   $q$ the question, $D$ the corpus, $k$ passages, $P_0=\{p_1,\dots,p_k\}$.
2. **Insert $P_0$ in the agent's native observation format** (`<knowledge>...</knowledge>` for Graph-R1; Algorithm 1
   has a typo opening with `</knowledge>`), so the first reasoning segment is $z_1\sim\pi_\theta(\cdot\mid q,P_0)$
   instead of $\pi_\theta(\cdot\mid q)$.
3. **Run the unchanged loop**: think -> `<query>` -> retrieve -> think ... -> `<answer>`, up to the turn limit. EKA
   prescribes no new rewriting, stopping, reranking or loss; "alignment" means grounding, not an embedding loss.
4. **Two modes.** (a) EKA during RL training: rollouts start from $(q,P_0)$ and the backbone's PPO/GRPO runs
   unchanged. (b) Training-free EKA: steps 1–3 at inference on a frozen checkpoint. Only (b) applies to us.
5. **Entropy argument (Appendix C).** With $V_t = H(A^\star\mid Q,\mathcal H_t)$ the remaining answer uncertainty,
   $V_{t-1}-V_t = I(A^\star;P_t\mid Q,\mathcal H_{t-1})$; EKA starts from $\mathcal H_0=\{P_0\}$.

### Experiments and numbers
- Graph-R1 setting (dataset-specific corpora, BGE retriever; 2Wiki, HotpotQA, MuSiQue, NQ, PopQA, TriviaQA),
  Qwen2.5-7B/14B-Instruct. Table 2 average F1: Search-R1-GRPO 43.80 -> 55.44 (+11.64); Search-R1-PPO 46.23 -> 53.90
  (+7.67); Graph-R1-7B 57.82 -> 60.65 (+2.83); Graph-R1-14B 64.85 -> 66.23 (+1.38). Not uniform: Search-R1-GRPO NQ EM
  38.34 -> 34.37 while NQ F1 43.79 -> 48.97. Graph-R1 average R-S 60.40 -> 64.90.
- Search-R1 setting (full Wikipedia, E5, train on NQ+HotpotQA), Table 4 F1: NQ 39.30 -> 49.80, TriviaQA 61.00 -> 66.10,
  PopQA 39.70 -> 48.90, HotpotQA 37.00 -> 45.70, 2Wiki 41.40 -> 42.70, MuSiQue 14.60 -> 20.90, Bamboogle 36.80 -> 39.50;
  average 38.50 -> 44.80 (+6.30).
- Training-free, Table 5 (F1): Qwen2.5-32B-Instruct 2Wiki 13.73 -> 18.17, MuSiQue 8.29 -> 13.04, TriviaQA 23.65 -> 27.84;
  Qwen3-235B-A30B HotpotQA 37.80 -> 48.82, MuSiQue 19.93 -> 28.17, TriviaQA 38.55 -> 44.72. Gains on all six datasets.
- Table 6 turns (Graph-R1): average 3.26 -> 2.22 (-1.04, about 32%); NQ 3.06 -> 1.52. Figure 4: R-S stays higher even
  when $P_0$ is excluded from the measured context. EKA-wiki (initial evidence from full Wikipedia) is worse than EKA
  but above baseline on average; swapping BGE for E5 keeps the gain.

### Limitations and caveats the chat flagged
- R-S is cosine similarity between retrieved and gold context embeddings, not Recall@k; the paper's "retrieval
  precision" language overstates what was measured.
- Fewer turns is not lower cost: the initial search and its tokens are outside the turn count.
- Trained-mode gains must not be read as the expected gain for a frozen checkpoint; the case study (Tables 10–11) mixes
  tool-format errors with plan failure, so it does not isolate decomposition.
- Appendix C is not a proof: Eq. 13 assumes every later EKA retrieval is at least as informative as the baseline's
  (false when $P_0$ already resolves the answer); Eq. 10 omits $I(A^\star;P_0\mid Q)$; Eq. 15 uses Fano as an upper
  bound on error, whereas Fano gives the lower bound $P_e \ge (H(A^\star\mid Q,\mathcal H_T)-1)/\log_2|\mathcal A|$.
  Token entropy of $\pi_\theta$ and uncertainty about $A^\star$ differ; lower output entropy can be confidently wrong.
- No equal-budget comparison, no seeds or intervals, no study of misleading $P_0$ or of $k$.

### What we take for our project
One extra retrieval call with the raw question, $k_0=3$, inserted as an ordinary observation, counted against the
5-call budget (no-EKA: 0+5, EKA: 1+4), tested as a 2x2 factorial against attention-selected input with the
interaction $\Delta = (Y_D-Y_C)-(Y_B-Y_A)$. Requires live rollouts, not replay. Report evidence found *after* $P_0$
separately.

---

## 3. PathRouter: Aligning Rewards with Retrieval Quality in Agentic Graph RAG (Wang et al., 2026)

### Problem
Outcome-only RL for search agents has **answer-path reward aliasing**: a correct answer from parametric memory with
useless retrieval ("shortcut", Figure 1b: F1 1.00, overlap 0.04) earns the same reward as one built on retrieved
evidence, and a wrong answer with good evidence is punished like a total failure. Scalar trajectory reward also gives
**search-update ambiguity**: it never says which query to change.

### Method step by step
1. **Two diagnostics per sampled trajectory** $\tau_i=((r_1,q_1,o_1),\dots,(r_T,q_T,o_T),a)$:
   $C_i = \mathbb 1[\text{EM}(a_i,a^*)>0 \lor \text{F1}(a_i,a^*)\ge\theta_C]$ (Eq. 1) and
   $P_i = \tfrac{1}{|S_{gt}|}\sum_{s\in S_{gt}} \text{F1}(\text{retrieved}(\tau_i), s)$ (Eq. 2): mean token-F1 between
   the concatenation of all retrieved passages and each gold supporting passage $s$. Thresholds $\theta_C=0.5$,
   $\theta_P=0.1$ (Table 5; stable in [0.05,0.2], degrades at 0.3 when 88% of trajectories qualify for KL).
2. **Route** into four cells (Eq. 3): $C\uparrow P\uparrow$ faithful success, $C\uparrow P\downarrow$ shortcut,
   $C\downarrow P\uparrow$ evidence-present reasoning failure, $C\downarrow P\downarrow$ joint failure.
3. **Route-conditioned advantage scaling** $\tilde A(\tau_i) = w_{\text{route}}(C_i,P_i)\cdot\hat A(\tau_i)$ (Eq. 4),
   with $w_{\text{full}}/w_{\text{down}}/w_{\text{preserve}} = 1.0/0.5/0.3$ for faithful and joint failure / shortcut /
   evidence-present failure. The sign still comes from the group-normalised reward; weights only rescale magnitude.
4. **Selective gold-evidence teacher.** For $I_{\text{low}}=\{i: P_i<\theta_P\}$ only, the frozen reference model
   scores the student's own prefix with gold passages appended: student $\pi_\theta(\cdot\mid q,G,r_{<t})$ (Eq. 5),
   teacher $\pi_{\text{ref}}(\cdot\mid q,G,S_{gt},r_{<t})$ (Eq. 6). Forward KL over the teacher's top-$K_{\text{vocab}}=128$
   tokens, restricted to reasoning and query tokens $\mathcal T^{rq}_i$ (observations and the answer are masked):
   $\mathcal L_{TKL} = \tfrac{1}{|I_{\text{low}}|}\sum_{i\in I_{\text{low}}}\tfrac{1}{|\mathcal T^{rq}_i|}\sum_{t} D_{KL}(p^K_{\text{ref}}\,\|\,p^K_\theta)$ (Eq. 7),
   with linear warm-up $\lambda_T(s)=\bar\lambda_T\min(1,s/W)$, $\bar\lambda_T=0.1$, $W=20$.
5. **Reward** $R(\tau_i)=r_a+\alpha r_p+r_s$ (Eq. 8), $r_a=\text{F1}(a_i,a^*)$, $r_p=P_i$, $\alpha=0.5$,
   $r_s=r_e+r_l+r_o+r_d$ (exploration bonus +0.2, lazy penalty -0.25, timeout -0.5, redundancy -0.1).
6. **Objective** $\mathcal L=\mathcal L_{GRPO}+\lambda_T(s)\mathcal L_{TKL}$ (Eq. 11), GRPO group $K=32$, $T=5$ turns
   in training ($T_{\text{inf}}=10$), 3 epochs, lr $10^{-6}$. Gold is used only in training.

### Experiments and numbers
- Six datasets (HotpotQA, 2Wiki, MuSiQue, NQ, PopQA, TriviaQA), Qwen2.5-1.5B/3B/7B-Instruct, Graph-R1 as primary
  baseline. Metrics: F1, EM, GPT-4o-mini judge (G-E), SF-F1 ($=P_i$), and **UAR = fraction of answer tokens absent
  from every retrieved passage** (Appendix A).
- Table 1, 7B average: Graph-R1 F1 57.82 -> 62.74, EM 48.57 -> 53.26, G-E 76.23 -> 78.72; HotpotQA F1 +7.4, MuSiQue
  +8.2. Average F1 +3.1 at 3B (51.26 -> 54.32), +3.2 at 1.5B (40.09 -> 43.31). Without teacher KL: 60.36 at 7B,
  54.22 at 3B (TKL is capacity-sensitive; route scaling is scale-robust).
- Table 2 ablation (7B, HotpotQA F1): removing $r_e$ or $r_l$ collapses turns to 1.0 (F1 43.5/48.2); uniform KL
  63.18 < no KL 65.93 < selective KL 70.13; no route scaling 66.82; 1-D routing 67.53 (answer-only) / 66.87
  (path-only). KL on answer tokens raises MuSiQue UAR 39.95 -> 46.23. Table 3: a 7B teacher for a 1.5B student hurts.
- Figure 3 trajectory mix (7B, Base -> Ours): HotpotQA faithful 32.0 -> 39.1, shortcut 23.4 -> 20.3; MuSiQue faithful
  18.8 -> 29.7, shortcut 16.4 -> 11.7, joint failure 41.4 -> 28.1. Figure 4: OOD transfer ratio 95.7% average.

### Limitations and caveats the chat flagged
- The mechanism is RL policy training (advantage scaling, teacher KL); it cannot be applied to a frozen agent. Only
  the diagnosis and the "selective trust in supervision" idea transfer. There is no public code.
- $P_i$ is lexical overlap against gold text, a proxy; our restricted corpus can use passage-ID coverage instead.
- A route is a trajectory label, not a passage label: a shortcut trajectory can still contain a valid bridge passage,
  and an evidence-present failure contains good retrieval. The weights (1.0/0.5/0.3) scale signed advantages and have
  no justification as retrieval-loss weights.
- **The proposal's "42%/47% of correct answers have no gold support" must be re-derived.** Those numbers reproduce
  exactly from Figure 3 Base rows: HotpotQA $23.4/(32.0+23.4)=42.2\%$ and MuSiQue $16.4/(18.8+16.4)=46.6\%$, i.e.
  the share of *correct-by-$\theta_C$* trajectories whose token overlap is below $\theta_P=0.1$ for Graph-R1-7B on
  dataset-specific corpora. They are not "EM-correct with zero annotated gold passages", and UAR is a third, different
  quantity. Measure our own rate.

### What we take for our project
The 2x2 taxonomy as **offline data routing** for the query adapter: $C(\tau)=\mathbb 1[\text{EM}=1]$,
$E(\tau)=|U(\tau)\cap G_Q|/|G_Q|$ over unique retrieved passage IDs (including $D_0$), $P(\tau)=\mathbb 1[E(\tau)=1]$
for the main analysis, continuous $E$ and zero-vs-partial in supplements. Cells: $C{=}1,P{=}1$ strong
pseudo-supervision; $C{=}1,P{=}0$ audit, reduce trust; $C{=}0,P{=}1$ keep gold positives; $C{=}0,P{=}0$ only verified
local positives. Route the *reliability of attention pseudo-labels*, $w_{\text{att}}(\tau)=1$ if $C{=}1,E{=}1$,
$\omega\in\{0.5,1\}$ if $C{=}0,E{=}1$, 0 if $E<1$, keeping gold positives across outcomes. UAR and SF-F1 become
secondary metrics; the redundancy penalty is precedent for our $M_t$ penalty.

---

## 4. Combined method recommended in the design chat (ADKE chat, sections 9–19)

Sections 1–8 fixed: frozen agent and encoders; two attention signals (pre-search $q_t\to s_t$ for input selection,
post-read $r_{t+1}\to D_t$ for offline supervision only); AgentIR-style $r_t\oplus q_t$ on a frozen retriever as the
mandatory baseline; normalised entropy with a mass check; span reconstruction; soft repeat penalty
$s'(d)=s(d)-\lambda\mathbb 1[d\in M_t]$, $\lambda\in\{0,0.02,0.05\}$; post-read $a_{\text{mass}}$ and
$a_{\text{density}}$ with tempered, uniform-blended soft targets; randomised-order position calibration; PathRouter
as data filtering with $C=\text{EM}$, $P=$ gold coverage. Sections 9–19:

1. **Train only the query adapter.** $\hat z_t=\text{normalize}(z_t+UVz_t)$, $U\in\mathbb R^{768\times16}$,
   $V\in\mathbb R^{16\times768}$, 24,576 parameters, document vectors untouched (no reindex). Initialise one factor
   randomly (`down`, std 0.02) and the other to zero (`up`); zero-initialising both gives zero gradient to both. Train on
   cached embeddings; $p_\theta(d\mid x_t)=\exp(z_t^\top v_d/T_r)/\sum_{d'\in C_t}\exp(z_t^\top v_{d'}/T_r)$;
   $\mathcal L=-\sum_{\tau,t}w_\tau\sum_{d\in D_t}y_t(d)\log p_\theta(d\mid x_t)+\eta\|UVz_t\|_2^2$, with $w_\tau$ the
   trajectory filter/weight and $y_t$ the chosen target. Cleanest first run: $C_t=D_t$ (preferences among exposed
   passages only; unseen passages get no zero label). Contrastive variant adds sampled negatives, identical across
   conditions, excluding known supports and duplicates. Starting grid: batch 128, lr $3\times10^{-4}$ and $10^{-3}$,
   1–5 epochs, dev early stopping, 3 seeds. The adapter cannot recover information omitted before encoding, so input
   selection is evaluated separately.
2. **Factorial design separating trajectory eligibility from passage targets.** Conditions: All/exposure,
   Correct/exposure, Evidence/exposure (correct + full coverage, uniform over exposed), Evidence/attention,
   optional All/attention, plus a gold-positive reference for headroom. Comparisons: Correct/exposure vs
   Evidence/exposure = effect of filtering; Evidence/exposure vs Evidence/attention = effect of attention targets;
   All/attention vs Evidence/attention = does filtering help the attention teacher. Match example count, steps,
   hop count, turn and difficulty distribution, else "filtering helps" may mean "easier questions". Attention targets
   need no new annotation; evidence filtering still uses benchmark annotations.
3. **EKA as a controlled initialisation ablation.** $D_0=\text{Retrieve}(Q)$ in native observation format; 2x2
   with attention input; equal total budget (5 vs 1+4 calls, 3 passages each); report total coverage and coverage
   *after* $D_0$; analyse whether attention amplifies misleading $D_0$. No graph infrastructure needed.
4. **Theory as hypothesis.** Input selection is constrained state compression,
   $\phi^*=\arg\max_{|\phi(s_t)|\le B}\mathbb E[\text{EvidenceGain}(R(q_t\oplus\phi(s_t)))]$, with attention a
   heuristic; post-read attention is a noisy estimator
   $a_t(d)=\text{Utility}_t(d)+\text{Position}+\text{Length}+\text{Other}+\epsilon$ (FiD-KD precedent); a frozen policy
   still yields different trajectories when retrieval changes, so replay cannot establish answer gains. EKA's
   identity $H(A^*\mid Q,D_0)=H(A^*\mid Q)-I(A^*;D_0\mid Q)$ motivates but does not guarantee. ADKE's attention
   entropy and EKA's generation entropy are different variables; no contradiction.
5. **Attention extraction is the main engineering risk.** Full storage $\propto LHn^2$; hooks that sum then discard do
   not avoid the peak. Generate with efficient inference, replay exact tokenised prefixes with teacher forcing,
   extract only selected layers/heads/rows, reduce immediately to word and passage scores, store summaries. Better:
   recompute selected rows $A_{\text{sel}}=\text{softmax}(Q_{\text{sel}}K^\top/\sqrt{d_h}+M)$ from Q/K tensors
   (RoPE, GQA mapping, padding, causal mask; 4 heads x 64 rows x 8,192 keys is about 8 MiB FP32), validated against
   eager attention on short inputs with a pinned Transformers version. Fix two conventions: "query-token row" = the
   row that *predicted* the token, same offline and live; replay the context the agent actually saw, including
   truncation. Live: an extra prefix pass per query is acceptable initially if its latency is counted.
6. **Staged workflow.** Start from the Search-R1 inference loop and swap the retrieval interface (optional EKA call;
   loop: agent continues to action; log post-read attention; on search, `select_history` with query attention,
   format, E5 encode, optional adapter, score corpus, penalise seen IDs, top-3, append, count call;
   `finish_under_fixed_budget` identical across conditions). Six stages: corpus prep (dedup, canonical IDs, support
   maps); baseline runner with token/span metadata; attention extraction; retrieval replay; adapter training; live
   evaluation. Log token IDs, spans, passage IDs, raw queries, scores, truncation, generation params, costs; keep gold
   outside the inference controller.
7. **Experiment order.** (i) 100-question pilot: rollout time/memory, extraction time, correct and supported
   frequencies, post-read discrimination vs rank/overlap/length and a position-only baseline (within-question, not
   pooled AUC), order sensitivity, survivors of strict filtering; if attention does not beat the baselines,
   prioritise RQ2. (ii) Frozen replay of inputs: $q_t$; $Q\oplus q_t$; $r_t\oplus q_t$ (AgentIR-style); previous
   queries $+q_t$; recent context $+q_t$; random/shuffled selection; attention-selected $+q_t$; $+$ repeat penalty;
   matched input budgets; DRAGIN adapted at the agent's search boundaries as a required baseline. (iii) Adapter label
   experiments with input fixed, then combine best input and best labels. (iv) Live rollouts for the strongest
   baseline and the two best variants chosen on dev; screen the EKA factorial on dev first.
8. **One intervention experiment.** Remove an attended entity/claim $c$ from the retriever context only,
   $\Delta(c)=\text{Recall@}k(x_t)-\text{Recall@}k(x_t\setminus c)$, vs random spans of matched length, stratified by
   supported fact / incorrect hypothesis / unresolved hypothesis / redundant context. Smaller subset: remove a passage
   from the agent's context and regenerate. (The PathRouter chat adds bridge-entity replacement before query
   generation, supporting-passage removal before first consumption, and $\Delta_{\log p}(d)$ as a cheap diagnostic.)
9. **Four metric groups.** Answer (EM, F1); retrieval (Recall@3, candidate Recall@20, trajectory coverage,
   full-support coverage $\mathbb 1[G_Q\subseteq D_{0:T}]$); evidence-conditioned outcomes (correct+full/partial/zero
   support, with $U_{\text{cond}}=\#\{C{=}1,P{=}0\}/\#\{C{=}1\}$ *and* the unconditional rate); cost (calls, tokens,
   attention overhead, latency, peak memory). Count only evidence actually exposed. Bootstrap over questions, not turns.
10. **Positioning.** Acknowledge FiD-KD (attention-derived retriever supervision), DRAGIN (attention-based
    multi-round query formulation), AgentIR's frozen ablation, ITER (history and redundancy), LRAT (post-browse
    reasoning; its v1 pipeline filters by correctness) and Attrieval. Contribution statement: temporally separated
    uses of decoder attention in frozen search agents, tested under evidence-aware trajectory selection, matched
    budgets and interventions. Released AgentIR/Critic-Embed are external references with their own indexes.
11. **Compute.** 60k x 768 x 4 B = 184 MB of vectors; rollouts and extraction dominate. Split: 1,300 fit / 200 dev /
    500 eval per dataset; 3,000 fit+dev trajectories; up to 3 live settings on 1,000 questions.
    $H_{GPU}=(N_{\text{roll}}t_{\text{roll}}+N_{\text{replay}}t_{\text{replay}})/3600+H_{\text{emb}}+H_{\text{other}}$;
    6,000 rollouts at 8 s = 13.3 h, at 20 s = 33.3 h, so 15–25 GPU-h holds only at favourable measured throughput;
    prefer 24 GB. Priority order: training-free selection vs matched baselines; attention and coverage diagnostics;
    cached adapter runs; a few live comparisons; EKA interaction last. Final shape: RQ2 the core, RQ3 a measured
    weak-supervision study, PathRouter filtering the controlled link, EKA an explicit ablation.

---

## 5. Corrections to our proposal

1. **AgentIR already has a training-free result**: reasoning+query on a frozen retriever lifts Tongyi-DR 48.67 -> 55.54
   (trained: 66.27). "Reasoning-aware input needs retriever training" is false; $r_t\oplus q_t$ is a mandatory baseline.
2. **42%/47% statistic**: PathRouter Figure 3 Base rows (shortcut share among $\theta_C$-correct trajectories at
   $\theta_P=0.1$ token overlap), not EM-correct with zero gold passages; UAR is a third quantity. Re-measure on our
   own trajectories with explicit denominators.
3. **C3 "lucky negatives"**: absence of annotated evidence is not absence of useful evidence; a passage is negative
   only on a local relevance decision (matched query state, not gold or equivalent, not a bridge passage,
   sample-audited). Defer C3 until reliable pairs exist; wrong negatives can sink the adapter study.
4. **"Faithful"/"lucky" wording**: say "correct with full annotated coverage" / "correct without annotated support".
5. **Per-slot debiasing**: a slot-mean subtraction is insufficient because rank correlates with relevance; calibrate
   with randomised-order dev runs and check score stability across positions.
6. **Adapter init**: one factor zero, the other random (both zero kills gradients); the code already does this.
7. **"Attention is free"**: no extra model, but extraction has real memory/time cost; budget it.
8. **Novelty claims**: drop "attention selection only shown for human dialogue or single-pass RAG" (DRAGIN, Attrieval);
   the repeat penalty alone is not novel (ITER); LRAT filters by correctness; AgentIR's DR-Synth does use gold.
9. **EKA expectations**: trained-mode gains (+6 to +12 F1) are not the frozen expectation; count $D_0$ in the budget.
10. **Compute estimate** is conditional on pilot-measured rollout time; disclose that the checkpoint saw NQ/HotpotQA.
