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

## 9. Glossary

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
