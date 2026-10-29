# Baselines, explained from zero

For someone who has not read the proposal or the papers. Every term is defined the first time it appears.
By the end you should know what a "baseline" is in this project, why we need one before anything else, and
exactly what runs on the computer to produce it.

---

## 1. The problem we are working on, in one story

Imagine a quiz question: *"Which university did the scientist who discovered X attend?"* Nobody can answer it
from one web page. You have to find out who discovered X, then find where that person studied. Two searches,
two facts, chained together. Questions like this are called **multi-hop questions** (each "hop" is one fact
you need).

A **search agent** is a computer program built around a language model (the same kind of model as ChatGPT,
but small, 3 billion parameters, running on our own machine) that answers such questions by searching
several times. It works in rounds:

1. It writes a line of *reasoning* ("I need to know who discovered X").
2. It writes a *search query* ("discoverer of X").
3. A separate program, the **retriever**, takes that query, looks through a big pile of text passages, and
   hands back the three it thinks match best.
4. The agent reads those three passages and goes back to step 1, or, if it thinks it knows enough, writes
   the *answer*.

Everything the agent does on one question, all the reasoning, queries, passages and the final answer, is
called a **trajectory**. You can think of it as the transcript of one attempt.

Our agent is called **Search-R1**. Somebody else trained it and published it; we download it and never
change it. That is what **frozen** means: its weights (the numbers inside the model) are never updated by us.

The thing we are studying is the **retriever**, the part in step 3. Today the retriever only sees the
query the agent just typed. Our project asks whether it could do better by also using things the agent
already produced: its earlier reasoning, which passages it already read, and signals inside the model about
which passages it actually used. Those ideas are called RQ1, RQ2 and RQ3 (RQ = research question). RQ1 is
about *how to train* a retriever from the agent's past attempts; RQ2 is about *what to feed* the retriever
without training it; RQ3 is about *where labels come from*. You do not need any of that to understand
baselines. You only need to know that every one of those ideas will be judged by one question: **is it better
than what we already have?** "What we already have" is the baseline.

---

## 2. What a baseline is

A **baseline** is the score of the plain, unmodified system, measured by us, on our data, under exactly the
conditions we will later use for our own ideas. It is the number our ideas have to beat.

Three things make a baseline worth anything:

- **Same conditions.** Same agent, same instructions to the agent, same number of passages returned (three),
  same maximum number of searches (four), same questions. If any of these changes, the comparison is meaningless.
- **Measured by us.** A number copied from a paper was produced on different data with a different setup. We
  cannot subtract it from ours.
- **With error bars.** 500 questions is not infinite. Two systems that score 0.61 and 0.62 may be identical.
  We compute a confidence interval so we know when a difference is real.

In this project the baselines are a table with a row for each retriever and a column for each measurement.
Our later ideas add rows to the same table.

---

## 3. The datasets

A **dataset** here is a list of questions, each with its correct answer and, importantly, with the passages
that contain the facts needed to answer it. We use two public ones.

**HotpotQA** (Yang et al., 2018). About 113,000 questions written by people who were shown two Wikipedia
paragraphs and asked to write a question that needs both. Each question comes with 10 paragraphs: the 2 that
contain the answer facts (called the **gold** or **supporting** paragraphs) and 8 distractors chosen to look
relevant but not be. Example: *"Were Scott Derrickson and Ed Wood of the same nationality?"* Gold: the Scott
Derrickson paragraph and the Ed Wood paragraph.

**MuSiQue** (Trivedi et al., 2022). About 25,000 harder questions built by chaining 2, 3 or 4 simpler
questions. Each comes with 20 paragraphs, of which 2 to 4 are gold. MuSiQue is deliberately designed so that
shortcuts do not work; it is much harder than HotpotQA.

From each we take **1,500 questions for training** (the agent runs on them so we can learn from its
attempts) and **500 for testing** (the agent runs on them so we can score it; nothing is ever learned from
these). Picked at random with a fixed seed so everyone gets the same questions.

**The corpus.** The pile of passages the retriever searches is called the corpus. We build it as the union of
every paragraph attached to every sampled question: 44,666 unique passages. This has two consequences you
should remember. First, the gold passages for every question are definitely in the pile, with known ids, so
we can check exactly whether the agent found them. Second, every question's distractors are in the pile too,
so the retriever is tested against passages designed to fool it. This construction copies a paper called
Graph-R1, so our numbers are comparable to a family of recent papers.

---


### A real HotpotQA example (test question `5a7d5c17…`)

> **Q:** Between Harvey Pekar and Denise Levertov who was born earlier?  **A:** Denise Levertov  (type: comparison, level: hard)

It ships with 10 paragraphs. The 2 gold ones:

| id | title | text (start) |
|---|---|---|
| `d26c108d645ceb06` | Denise Levertov | Priscilla Denise Levertov (24 October 1923 – 20 December 1997) was an American poet. |
| `3cac61a4c8659733` | Harvey Pekar | Harvey Lawrence Pekar (October 8, 1939 – July 12, 2010) was an American underground comic book writer … |

and 8 distractors, for example *Gerry Shamray*, *American Splendor (film)*, *Modern Tales*, *Greg Budgett*: all
about Pekar's world, none containing a birth date. A retriever that matches "Harvey Pekar" by keyword alone
will happily return *American Splendor (film)*, which is why the distractors matter.

### A real MuSiQue example (test question `3hop1__53690_161697_85460`)

> **Q:** What is the average salary of a working citizen of the same nationality as the author of The Feminine Mystique?  **A:** $59,039  (3 hops)

20 paragraphs, 3 gold, one per hop: *The Feminine Mystique* (names the author, Betty Friedan) → *Betty Friedan*
(she is American) → *Household income in the United States* (the median figure). The 17 distractors include
*Cacharel*, *Nightcrawler (comics)*, *Melville J. Herskovits*. Notice that the question never says "Betty
Friedan" or "United States": the agent has to discover both, which is what makes MuSiQue hard and why E5
finds a gold passage in its top 3 for only 35 % of raw MuSiQue questions.

### What one corpus line looks like

```json
{"id": "d26c108d645ceb06", "contents": "\"Denise Levertov\"\nPriscilla Denise Levertov (24 October 1923 – 20 December 1997) was an American poet.", "title": "Denise Levertov", "text": "Priscilla Denise Levertov (24 October 1923 – …"}
```

The id is a hash of title and text, so the same paragraph attached to two different questions appears once.

---

## 4. The retrievers we compare (the rows of the table)

A retriever scores every passage in the corpus against the query and returns the top three. We use four,
none of which we train.

**BM25.** The classic keyword method from the 1990s, still used inside search engines. It counts how many
query words appear in each passage, gives rare words more weight, and discounts very long passages. It cannot
understand synonyms ("physician" will not match "doctor"). It is the floor: anything that cannot beat BM25 is
not interesting.

**E5-base-v2.** A neural retriever. A small transformer model (110 million parameters) turns the query into a
list of 768 numbers (a **vector**, or **embedding**) and has done the same for every passage in advance. The
score of a passage is how similar its vector is to the query's vector (the **cosine similarity**, which is
just the angle between the two). It understands meaning, not just words. E5 is also the retriever Search-R1
was trained with, so it is the agent's "home" retriever and the most important baseline row.

**Agentic-R_e5.** E5 after someone else fine-tuned it specifically for search agents (paper: Agentic-R, 2026).
They ran a 7-billion-parameter agent, kept the passages that led to correct answers, and trained E5 to
prefer those. It represents "a retriever trained for agents the way everyone does it today". It expects the
query in a particular format (original question, a separator, then the sub-query), which our code handles.

**Critic-Embed.** A different base model (stella, 400 million parameters) fine-tuned by a UMass group
(paper: Critic-R, 2026) using a large 72-billion-parameter "critic" model that judged whether each retrieved
passage was helpful. It represents "a retriever trained with an expensive judge". If our free signals get close
to it, that is a result.

Both Agentic-R_e5 and Critic-Embed are **downloaded checkpoints**: files containing the trained weights,
published on Hugging Face (a website that hosts models). We never retrain them; we just run them.

---

## 5. What is measured (the columns of the table)

For every question the agent produces an answer and a trajectory. From those we compute:

- **EM (exact match).** 1 if the agent's answer, after lower-casing and removing punctuation and articles,
  equals the correct answer; else 0. Averaged over 500 questions, so 0.35 means 35 % of questions answered
  exactly right.
- **F1.** Partial credit for answers that overlap the correct one in words ("New York" vs "New York City").
- **Gold recall (Rec.).** Of the gold passages for this question, what fraction did the agent see at some point
  in its trajectory? If the gold passages are A and B and the agent's three searches surfaced A but never B,
  recall is 0.5. This is the measurement our project is really about, because it says whether the retriever
  found the evidence.
- **Unsupported rate (Uns.).** How often the answer was exactly right *and* the agent never saw a single gold
  passage. That is a correct answer the agent must have known from memory, not from search. We want this low.
- **Searches per question.** How many times the agent called the retriever before answering.
- **Has-answer rate.** How often the agent produced any answer at all before running out of turns.


### A real trajectory, and the numbers it produces

The frozen agent with E5 on the Pekar/Levertov question above (from `results/baselines/hotpotqa_test_e5_subquery_smoke.jsonl`):

```
<think> To answer this question, I need to determine the birth years of both Harvey Pekar and
Denise Levertov. … </think>
<search>Harvey Pekar birth year</search>
<information>Doc 1(Title: "Harvey Pekar") Harvey Lawrence Pekar (October 8, 1939 – …)      <- GOLD
             Doc 2(Title: "American Splendor (film)") …                                   <- distractor
             Doc 3(Title: "American Splendor") … </information>
<think> Now that I have Harvey Pekar's birth year, I can search for Denise Levertov's birth year. </think>
<search>Denise Levertov birth year</search>
<information>Doc 1(Title: "Denise Levertov") Priscilla Denise Levertov (24 October 1923 – …)   <- GOLD
             Doc 2(Title: "Denise Cronenberg") …   Doc 3(Title: "Denise (TV program)") … </information>
<think> With both birth years determined, I can now compare them … </think>
<answer>Denise Levertov</answer>
```

Reading the numbers off this transcript:

| measurement | value | why |
|---|---|---|
| EM | 1 | "Denise Levertov" matches the gold answer exactly |
| F1 | 1.0 | all words match |
| gold recall, turn 1 | 0.5 | of the 2 gold passages, turn 1 surfaced one (Pekar) |
| gold recall, turn 2 | 0.5 | the other one (Levertov) |
| gold recall, trajectory | 1.0 | over the whole run both gold passages were seen |
| unsupported | 0 | correct *and* evidence was seen |
| label | correct with full coverage ("faithful") | EM = 1 and recall = 1 |
| searches | 3 | the agent searched once more after answering (see caveat below) |

The second smoke question, *"Are Centaurium and Dacrydium both genuses of plant species?"*, gives the opposite
pattern: the agent saw both gold passages (recall 1.0) but answered "No" when the gold answer is "yes", so EM =
0, label = incorrect (an *evidence-present reasoning failure*: the retriever did its job, the agent did not).
A third pattern, correct answer with recall 0, is the "lucky" case RQ1 is about; the pilot will tell us how
often it happens.

**A caveat seen in the transcript.** The released agent sometimes keeps generating after `<answer>…</answer>`
(it searched a third time above). Search-R1's own code ends only when the model emits its end-of-text token;
we take the last `<answer>` as the answer, which is the upstream convention, and we now also stop generation at
`</answer>` so the extra search is not counted.

Two other tables use simpler measurements:

- **Retrieval-only recall@k.** No agent at all. Feed the original question straight to the retriever and
  check whether the gold passages are in its top 1, 3, 5 or 10. This takes seconds and is a sanity check
  that the retriever and corpus are set up correctly.
- **Trajectory label mix.** Each trajectory on the training questions is sorted into three bins: answer
  right and all gold passages seen; answer right but gold not seen (the "lucky" or "shortcut" case); answer
  wrong. The share of the middle bin is the first real finding of the project and decides whether RQ1 is
  worth pursuing.

---

## 6. What actually has to run, step by step

Each step is a command in the repository. Times are for an Apple-silicon laptop; a GPU is 20 to 50 times faster.

**Step 0. Setup (done).** Install the environment, download the agent (6 GB) and the three neural retrievers,
build the 44,666-passage corpus, and build the BM25 and E5 indexes (an **index** is the precomputed table of
passage vectors so that searching is instant).

```bash
bash scripts/setup_env.sh
uv run er build-data
uv run er download-models
uv run er build-index --retriever bm25
uv run er build-index --retriever e5
```

**Step 1. Retrieval-only rows (BM25 and E5 done; two remaining, about an hour).** Encode the corpus with the
two remaining retrievers, then score the raw questions.

```bash
uv run er build-index --retriever agentic-r
uv run er build-index --retriever critic-embed
for r in bm25 e5 agentic-r critic-embed; do for d in hotpotqa musique; do uv run er retrieval-eval --retriever $r --dataset $d; done; done
```

What we have so far: E5 finds a gold passage in its top 3 for 78 % of HotpotQA questions but only 35 % of
MuSiQue questions; BM25 61 % and 35 %. MuSiQue is hard even before the agent is involved.

**Step 2. Agent pilot (about 15 hours on the laptop, 1 hour on a GPU).** Run the agent on the first 100 test
questions of each dataset with each of the four retrievers: 800 trajectories. This tells us how long one
question takes, how often the agent fails to answer, and a first estimate of every column. It runs in the
background and resumes where it left off if stopped.

```bash
LIMIT=100 HF_HUB_OFFLINE=1 bash scripts/run_baselines.sh
```

**Step 3. Agent full run (GPU).** The same command with `LIMIT=0`: all 500 test questions. The script skips
the 100 already done. This produces the real baseline table.

**Step 4. Training trajectories (GPU).** Run the agent with E5 on the 1,500 training questions of each dataset
(3,000 trajectories). These are the raw material for our own ideas, and their label mix (how many were
"lucky") is itself a baseline result.

```bash
bash scripts/experiments/e1_attention.sh
```

**Step 5. Collect.** One script gathers every measurement into one table with confidence intervals.

```bash
uv run python scripts/collect_results.py      # writes results/summary.md
```

---

## 7. How to know the baseline is right

Before trusting any number:

1. Pick five trajectories, open the file, and compute EM and gold recall by hand. They must match the script.
2. Check that every row used the same 500 question ids.
3. Check that running E5 through our "adapter" code with the adapter switched off reproduces the E5 row
   exactly (so later differences come from the adapter, not from a bug in the path).
4. Look at the has-answer rate. If the agent fails to answer 30 % of the time, that is a property of the agent
   and must be the same across rows.

---

## 8. Why we cannot skip this

Our ideas will produce numbers like "gold recall 0.81". That number means nothing alone. It means something
next to "E5, same questions, same agent: 0.78 ± 0.02". The baseline table is the ruler; everything after it
is a measurement with that ruler. It is also the part of Milestone 1 the course explicitly asks for.

---


---

## 9. After the baselines: what comes next, and what to read

Once the table in Section 6 exists, the project runs in this order (details and commands in
`docs/EXPERIMENT_PLAN.md`; the reasoning in the tutorial, Parts II and V):

1. **E1, the go/no-go (one week).** Take the 3,000 training trajectories, sort them into correct-with-coverage /
   correct-without / incorrect, and run one extra forward pass per trajectory to read the agent's attention.
   Two numbers decide everything: the share of correct-without-coverage ("lucky") trajectories, and whether the
   agent's attention over the three passages predicts which one was gold (an AUC). If lucky < 5 % there is no
   RQ1; if AUC ≈ 0.5 there is no RQ3. Read next: `docs/RQ1.md` Sections 1–2, and tutorial Part I §4.2 (why
   attention is a signal) and §7 (AUC).
2. **E3, retriever input without training (RQ2).** Replay the logged test trajectories with different inputs to
   the same frozen E5: sub-query only; plus the original question; plus the reasoning; plus previous sub-queries;
   plus attention-selected history; with a penalty on already-read passages; an oracle. No agent runs; just
   retrieval metrics. Read next: tutorial Part V §19 and the ADKE section of `research/notes/paper_deep_dives.md`.
3. **E2, the adapter under different labels (RQ1, RQ3).** Train the 25K-parameter adapter on cached vectors
   under each label condition, three seeds, size-matched; compare replayed gold recall. Read next:
   `docs/RQ1.md` Sections 3–4 and tutorial Part I §5.3–5.4.
4. **E4, live rollouts.** The two or three best settings from E2/E3 are run live with the agent on the 500 test
   questions and placed in the baseline table. This is where "better retrieval" has to become "better answers".
5. **RQ4 pilot.** The best adapter, trained on this agent, is run under a sibling Search-R1 checkpoint (same
   family, different training run) to see whether it transfers.

**Reading order after this document.** (1) `docs/START_HERE.md` Days 1–2 for the maths and the papers;
(2) the tutorial PDF, Part I then Part V; (3) `docs/RQ1.md`; (4) `research/notes/paper_deep_dives.md` for the
three papers that shaped the method; (5) `docs/EXPERIMENT_PLAN.md` for the scripts. The papers themselves are in
`research/papers/litreture survey/`; read Search-R1 and AgentIR first, then Agentic-R and Critic-R.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| agent | the language-model program that reasons, searches and answers |
| frozen | weights never updated by us |
| retriever | the component that returns the top passages for a query |
| corpus | the pile of passages the retriever searches (44,666 here) |
| index | precomputed data (BM25 statistics or passage vectors) that makes searching fast |
| embedding / vector | a list of numbers representing a text's meaning |
| cosine similarity | the angle-based similarity between two vectors |
| gold / supporting passage | a passage the dataset marks as containing a fact needed for the answer |
| trajectory | the full transcript of the agent's attempt on one question |
| rollout | running the agent to produce trajectories |
| EM, F1 | answer-correctness scores |
| gold recall | fraction of gold passages the agent saw |
| unsupported | correct answer with no gold passage seen |
| checkpoint | a file of trained model weights, downloaded from Hugging Face |
| baseline | the unmodified system's scores, measured by us, under our conditions |
| bootstrap confidence interval | error bar computed by re-sampling the questions |
| RQ1 / RQ2 / RQ3 | the project's three ideas: how to train the retriever, what to feed it, where labels come from |
