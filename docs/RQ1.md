# RQ1 in depth: evidence-filtered supervision for the retriever

RQ1 (proposal): *Does training only on faithful trajectories, with passages from lucky ones as hard negatives,
beat correctness-filtered training at matched data size?*

After the design review (tutorial Part V, `research/notes/paper_deep_dives.md` §5) the question we will actually
answer is slightly sharper:

> When a retriever is trained from a frozen agent's own trajectories, does **selecting trajectories by evidence
> coverage** (the agent actually retrieved the gold passages) give a better retriever than selecting by **answer
> correctness** alone, or by **nothing** (all trajectories), at the same number of training pairs?

Everything below is organised as: theory → data → baselines → code → what we borrow → what to run → risks.

---

## 1. Theory

### 1.1 Objects

A trajectory of the frozen agent on question $Q$ with gold answer $A^*$ and gold supporting passages $G_Q$:

$$\tau=(r_1,q_1,D_1,\dots,r_n,q_n,D_n,A),\qquad D_t=\text{top-}3\text{ passages returned for sub-query }q_t .$$

Two trajectory-level diagnostics (PathRouter's $C$ and $P$, adapted to our corpus where gold passages are
*native*, so we use passage ids instead of token overlap):

$$C(\tau)=\mathbb 1[\mathrm{EM}(A,A^*)=1],\qquad
E(\tau)=\frac{|\,\bigcup_t D_t\cap G_Q\,|}{|G_Q|}\in[0,1],\qquad P(\tau)=\mathbb 1[E(\tau)\ge\delta],\ \delta=1 .$$

Labels (the proposal's words, and the words we now use when writing):

| proposal | definition | precise wording |
|---|---|---|
| faithful | $C=1,\ P=1$ | correct with full annotated coverage |
| lucky | $C=1,\ P=0$ | correct without annotated support (PathRouter: "shortcut") |
| wrong | $C=0$ | incorrect, split further into $P=1$ (evidence-present failure) and $P=0$ (joint failure) |

`eval/metrics.py::label_trajectory` computes exactly this (`label`, `recall_traj`, `em`).

### 1.2 Why correctness-only supervision is biased

Every retriever-training paper in our list (Agentic-R, Critic-Embed, LRAT v1) keeps a trajectory because the
*answer* was right and then treats the passages that trajectory retrieved as positives. Consider a shortcut
trajectory: the agent answered from memory and the three passages it read were about something else. Under
correctness-only filtering those three passages become positives for sub-query $q_t$; InfoNCE then rotates the
query vector *toward* passages that did not contain the evidence. PathRouter measures how common this is for a
7B Graph-R1 agent: 42 % (HotpotQA) and 47 % (MuSiQue) of correct-by-threshold trajectories have token overlap
with gold below 0.1 (their Figure 3, Base rows). If our frozen 3B agent shows a similar share (E1 measures it),
correctness-only data is almost half noise.

The hypothesis of RQ1 is therefore: **supervision quality matters more than quantity**; dropping the shortcut
trajectories (and, if negatives can be verified, using their passages as hard negatives) yields a retriever that
finds gold more often, at matched pair count.

### 1.3 The model that is trained

Only a rank-16 residual adapter on the *query* side of a frozen E5-base-v2 (`adapter/model.py`):

$$q'=\mathrm{normalise}\big(q+B\,A\,q\big),\quad A\in\mathbb R^{16\times768}\ (\text{random init}),\ B\in\mathbb R^{768\times16}\ (\text{zero init}),\ 24{,}576\ \text{params}.$$

Zero-init $B$ means the adapter is the identity at step 0 (ranking unchanged); random $A$ means gradients reach
both factors (both-zero would kill them). Passage vectors are never touched, so the index is encoded once.

### 1.4 The loss

For a training pair (sub-query $q_t$, positives $\mathcal P$, hard negatives $\mathcal N$), with in-batch
passages $\mathcal B$ as extra negatives and temperature $\tau=0.05$ (`adapter/train.py::train_adapter`):

$$\mathcal L=-\frac{1}{|\mathcal P|}\sum_{p\in\mathcal P}\log\frac{\exp(q'\cdot \hat v_p/\tau)}{\sum_{d\in\mathcal P\cup\mathcal N\cup\mathcal B}\exp(q'\cdot\hat v_d/\tau)} .$$

The design-review variant (deep dives §4.1) restricts the candidate set to the passages the agent was actually
shown, $C_t=D_t$, so that unseen passages receive no implicit zero label, and adds a per-trajectory weight
$w_\tau$ and a soft target $y_t(d)$ instead of a hard positive set. We will implement both and report the
simpler one first.

### 1.5 The experimental design: two factors, not one list

The proposal's C1–C4 mixes two choices. We separate them (this is the main change from the proposal):

| Factor | Levels |
|---|---|
| **Trajectory eligibility** | All ($C$ any) · Correct ($C=1$) · Evidence ($C=1,P=1$) |
| **Per-passage target** | Exposure (uniform over the gold passages the agent was shown; non-gold shown = negatives) · Attention (post-read $a_t(d)$, RQ3) |

Cells we run: All/exposure (= C1′), Correct/exposure (= C1), Evidence/exposure (= C2), Evidence/attention
(= C4 with filtering), optionally All/attention, and a **gold-positive headroom reference** (positives = every
gold passage of the question, whether or not retrieved). RQ1 is answered by three contrasts:

1. Correct/exposure vs Evidence/exposure: the effect of evidence filtering (the core of RQ1).
2. All/exposure vs Correct/exposure: what correctness filtering alone buys (replicates LRAT's "all trajectories help" finding or not).
3. Evidence/exposure vs the headroom reference: how far trajectory-derived supervision is from oracle supervision.

**C3 (lucky negatives) is deferred.** A passage from a shortcut trajectory is not automatically irrelevant to the
sub-query that retrieved it (it may be a valid bridge passage, or gold for a different hop). A negative needs a
local decision: same sub-query, not gold, not a near-duplicate of gold, and a sample audit. `labels.py` still
builds C3 (`lucky_neg_ids`) so the audit can be run; it is not in the main table until the audit passes.

**Size matching.** Each cell is subsampled to the size of the smallest cell with a fixed seed
(`labels.py::size_match`). We will extend matching to the hop-count and difficulty distribution of the
underlying questions, otherwise "filtering helps" could mean "filtering kept the easy questions".

**Evaluation metric for RQ1 (replay, no agent).** For every search turn of the logged *test* trajectories, re-embed
the sub-query with and without the adapter, retrieve top-3 from the frozen index, and report gold recall@3 per
turn and per trajectory (`train.py::eval_replay`), plus recall@3 for the raw test question
(`eval_questions`). Three seeds, paired bootstrap over questions. The two best cells then go live (E4) and are
scored on EM, F1, Rec., Uns.↓ and turns.

### 1.6 What would confirm or refute RQ1

- Confirmed: Evidence/exposure > Correct/exposure on replayed recall@3 with a bootstrap CI excluding 0 on both
  datasets, and the gain survives in live rollouts (higher Rec., lower Uns., EM not worse).
- Refuted: no difference at matched size, or Correct/exposure wins (possible if shortcut passages are still
  topically useful, which would itself be a finding worth reporting).
- Undetermined: if E1 finds fewer than 5 % shortcut trajectories there is too little noise to remove and the
  proposal's pivot rule applies.

---

## 2. Data

| | HotpotQA | MuSiQue |
|---|---|---|
| source | `hotpotqa/hotpot_qa`, distractor config | `dgslibisey/MuSiQue`, answerable subset |
| sampled | 1,500 train / 500 test (seed 0); 200 of the 1,500 become dev | same |
| candidate paragraphs per question | 10 (2 gold) | 20 (2–4 gold; mean 2.35 train, 2.67 test) |
| unique passages | 19,338 | 25,384 |
| union corpus (one index) | 44,666 | |

Built by `er build-data` (`data/build_corpus.py`); format in `docs/DATA.md`. Two properties matter for RQ1:

- **Gold passages are in the corpus by construction**, with ids `gold_ids` on every question, so $E(\tau)$ is an
  exact set computation, not a lexical proxy.
- **Every question's distractors are also in the corpus**, so a shortcut trajectory really does read plausible but
  wrong passages, which is the noise RQ1 is about.

Trajectories (the actual training data) are produced by rolling the frozen agent over the train split with the
frozen E5 retriever: 1,500 questions × ~2.3 searches ≈ 3,500 (sub-query, $D_t$) pairs per dataset before
filtering. Expected survivors at $\delta=1$: HotpotQA roughly 40–50 % of trajectories, MuSiQue 15–25 %
(pilot-dependent; E1 reports the exact mix).

---

## 3. Baselines for RQ1

Two kinds: *label* baselines (same adapter, different supervision) and *retriever* baselines (no training).

| Row | What it is | Why it is the right comparison |
|---|---|---|
| no adapter (identity) | frozen E5, sub-query only | the floor; every adapter is measured as a delta from it |
| All/exposure (C1′) | every trajectory, exposure targets | LRAT's claim that incorrect trajectories still carry signal |
| Correct/exposure (C1) | EM-filtered | what Agentic-R / Critic-Embed / LRAT-v1 style filtering amounts to on our data |
| Evidence/exposure (C2) | EM and full coverage | **our condition** |
| gold-positive reference | positives = all gold of the question | headroom: the best any trajectory-derived labels could reach |
| Agentic-R_e5 (released) | E5 fine-tuned on a 7B agent's utility labels | an externally trained retriever under our frozen 3B agent; also the RQ4 policy-shift reference |
| Critic-Embed (released) | stella-400M fine-tuned on critic-judged refinement trajectories | the "needs a 72B judge" alternative to free labels |
| BM25 | lexical | sanity floor for the live table |

Retrieval-only rows (raw question as query, `er retrieval-eval`) stay in every table as the agent-free sanity check:
E5 recall@3 0.782 (HotpotQA) / 0.349 (MuSiQue); BM25 0.615 / 0.351.

---

## 4. Code: what exists and what to change

### 4.1 Exists

| File | Role for RQ1 |
|---|---|
| `src/earned_retrieval/agent/searchr1.py` | rolls the frozen agent, logs per-turn `sub_query`, `retrieved_ids`, `answer`; `er rollout --split train` produces the training trajectories |
| `src/earned_retrieval/eval/metrics.py` | `label_trajectory`: EM, recall per turn/trajectory, faithful/lucky/wrong, unsupported; `summarize`, `paired_bootstrap` |
| `src/earned_retrieval/adapter/labels.py` | builds C1, C1′, C2, C3, C4 pairs (`build_condition`), size-matches (`size_match`), flags turns with no gold retrieved as `weak` |
| `src/earned_retrieval/adapter/model.py` | `ResidualAdapter` (rank 16, zero-init B) |
| `src/earned_retrieval/adapter/train.py` | cached query/passage embeddings, InfoNCE training, `eval_replay`, `eval_questions`, 3 seeds, metrics json |
| `src/earned_retrieval/retrieval/index.py` | exact dense search on the cached `e5.npy`; `exclude=` for the read-passage penalty |
| `scripts/experiments/e1_attention.sh`, `e2_adapter.sh`, `e4_live.sh` | runners |
| `er rollout --adapter <pt>` | plugs a trained adapter into live rollouts |

### 4.2 To change (ordered)

1. **Rename labels in outputs** to `correct_full_support` / `correct_no_support` / `incorrect` (keep the old keys
   as aliases so existing files load). `eval/metrics.py`.
2. **Dev split**: carve 200 questions out of each train split for early stopping and hyper-parameter choice
   (`data/build_corpus.py` writes `dev.jsonl`; `labels.py` and `train.py` take `--dev`).
3. **Factorial conditions**: add `--eligibility {all,correct,evidence}` and `--target {exposure,attention}` to
   `labels.py`, keep `C1/C1p/C2/C4` as aliases; add the `gold_reference` condition (positives = `gold_ids`).
4. **Exposure-only candidate set**: option `--candidates exposed` in `train.py` so the softmax runs over $D_t$
   only (plus the gold-positive variant); keep in-batch negatives as the default second variant.
5. **Trajectory weights** $w_\tau$ by PathRouter cell for attention targets (1 / $\omega$ / 0) in `labels.py`.
6. **Matched sampling** on hop count (MuSiQue `n_hops`, HotpotQA `type`/`level`) in `size_match`.
7. **C3 audit tool**: dump 100 (sub-query, lucky-negative passage) pairs to a CSV for manual labelling before C3
   is allowed into the table.
8. **Reporting**: `scripts/collect_results.py` gains a Table 1(b) layout with bootstrap CIs.

### 4.3 Commands, end to end

```bash
# 0. environment and data (once)
bash scripts/setup_env.sh && uv run er build-data && uv run er download-models && uv run er build-index --retriever e5

# 1. trajectories for training and test (frozen agent, frozen E5); GPU recommended, Mac works for pilots
LIMIT=100 bash scripts/experiments/e1_attention.sh      # train split rollouts + labels + attention (E1)
uv run er rollout --dataset hotpotqa --split test --retriever e5   # test trajectories for replay

# 2. label conditions and adapters (CPU, minutes)
uv run python -m earned_retrieval.adapter.labels --train results/baselines/hotpotqa_train_e5_subquery.jsonl --cond C1 C1p C2
uv run python -m earned_retrieval.adapter.train --cond C2 --train results/baselines/hotpotqa_train_e5_subquery.jsonl \
    --test results/baselines/hotpotqa_test_e5_subquery.jsonl --questions downloadable_files/data/hotpotqa/test.jsonl \
    --match-to C1 C1p C2 --seeds 0 1 2 --out-dir results/ours/adapters/hotpotqa
# repeat for C1, C1p (and C4 once E1's attention file exists); then musique

# 3. live rollouts for the best cell
uv run er rollout --dataset hotpotqa --split test --retriever e5 --adapter results/ours/adapters/hotpotqa/<best>.pt
uv run python scripts/collect_results.py
```

Outputs: `results/ours/labels/*.labels_stats.json` (how many pairs per cell survive), `results/ours/adapters/<dataset>/*.metrics.json`
(replay recall before/after, per seed), `results/baselines/*_adapter-*.metrics.json` (live), `results/summary.md`.

---

## 5. What we use from other papers (RQ1 only)

| Paper | What we take | Where in our code |
|---|---|---|
| Search-R1 [6] | the frozen agent checkpoint, prompt, protocol; EM normalisation | `agent/searchr1.py`, `eval/metrics.py` |
| Graph-R1 setting / EKA [12] | corpus = union of candidate paragraphs, gold native to corpus | `data/build_corpus.py` |
| PathRouter [11] | the $C\times P$ taxonomy; the shortcut-share statistic (as motivation, with its exact definition); the idea of trusting supervision selectively (as data weights, not RL) | `eval/metrics.py::label_trajectory`, `labels.py` weights (to add) |
| Agentic-R [7] | correctness-filtered utility supervision as the C1 baseline; released `Agentic-R_e5` as a trained-retriever row; `Q [SEP] q_t` input format | `retrieval/encoders.py` key `agentic-r` |
| Critic-Embed [1] | critic-filtered contrastive training as the "needs a judge" comparison; released checkpoint | key `critic-embed` |
| LRAT [14] | "all trajectories" baseline C1′; graded relevance weighting idea | `labels.py` C1p |
| ITER [2] | redundancy negatives (already-read passages) as a candidate negative type for the local-negative audit | `index.py exclude=`; audit tool (to add) |
| FiD-KD [5] / REPLUG [9] | the precedent that a frozen reader's signal can supervise a retriever (bridge to RQ3's attention targets) | `labels.py` C4 |
| E5 [Wang et al. 2022] | the frozen encoder, `query:`/`passage:` prefixes, mean pooling | `retrieval/encoders.py` |
| InfoNCE (contrastive learning, DPR-style) | the loss and in-batch negatives | `adapter/train.py` |

---

## 6. Risks and go/no-go

| Risk | Signal | Response |
|---|---|---|
| too few shortcut trajectories to matter | E1: lucky share < 5 % | RQ1 becomes a negative result; effort moves to RQ2 |
| too few Evidence trajectories on MuSiQue (coverage of 2–4 gold is hard) | survivors < 300 pairs | relax to $\delta$ = "at least one gold per hop" as a secondary condition; report both |
| adapter ceiling too low to show any difference | all cells within noise of identity | run full E5 fine-tuning for C1 vs C2 on GPU (tutorial Part IV, F1 ladder) |
| matched sampling changes question mix | hop/type histograms differ across cells | stratified `size_match` (change 6) |
| C3 negatives wrong | audit precision < 80 % | keep C3 out of the main table |

---

## 7. Deliverables for the report

Table 1(b) with rows identity, All/exposure, Correct/exposure, Evidence/exposure, gold reference (and
Evidence/attention from RQ3), columns replayed Rec@3 (turn, trajectory) on HotpotQA and MuSiQue with 95 % CIs,
plus live EM / Rec / Uns for the best cell against Agentic-R_e5 and Critic-Embed. One figure: distribution of
$E(\tau)$ among correct trajectories per dataset (the shortcut share), from E1.
