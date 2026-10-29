# Running the agent faster on a Mac, and what can be reused from the authors' code

Measured 28 Oct 2026 on this laptop (Apple Silicon, 16 GB, macOS 27), GPU otherwise idle, agent =
`PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3` in bfloat16, greedy decoding, Search-R1 prompt
(about 160 tokens), 96 new tokens forced. Scripts: the session scratchpad `mlx/bench.sh` (copied below as
`scripts/bench_engines.sh` once finalised).

## 1. Measured generation speed

| Engine | batch | wall for 96 tokens/seq | tokens/s total | tokens/s per sequence | memory |
|---|---|---|---|---|---|
| Transformers on MPS (our loop today) | 1 | 10.4 s | 9.2 | 9.2 | 6.2 GB |
| Transformers on MPS | 2 | 26.4 s | 7.3 | 3.6 | 6.2 GB |
| Transformers on MPS | 4 | 32.8 s | 11.7 | 2.9 | 6.2 GB |
| Transformers on MPS | 8 | 54.5 s | 14.1 | 1.8 | 6.2 GB |
| MLX, bf16, same weights | 1 | 4.0 s | 24.3 | 24.3 | 6.3 GB |
| MLX | 2 | 9.3 s | 20.7 | 10.3 | 6.4 GB |
| MLX | 4 | 10.4 s | 36.8 | 9.2 | 6.5 GB |
| MLX | 8 | 12.0 s | 63.8 | 8.0 | 6.7 GB |
| vllm-metal 0.32.0 (vLLM server on MLX), bf16 | 1 request | 4.8 s | 20.1 | 20.1 | n/a |
| vllm-metal | 2 concurrent | 10.4 s | 18.4 | 9.2 | |
| vllm-metal | 4 concurrent | 11.0 s | 34.8 | 8.7 | |
| vllm-metal | 8 concurrent | 11.2 s | 68.8 | 8.6 | |

Prefill on a 2,008-token prompt (what the agent's later turns look like, with three passages per turn in context),
32 new tokens: Transformers/MPS 16.8 s, MLX 4.5 s, vllm-metal 5.4 s (server round-trip included).

What this says:

- **Batching inside Transformers on MPS is useless.** Eight sequences at once give 1.5× the total throughput of one,
  and each sequence gets 5× slower. The MPS attention and padding paths do not scale; this is not worth changing.
- **MLX is 2.6× faster single-stream and 4.5× faster than Transformers at batch 8** (7× over our current
  single-stream loop), and its prefill is 3.7× faster, which matters more as the context grows turn by turn.
- **vllm-metal is MLX underneath and lands within 10 % of it** (slightly slower single-stream, slightly faster at 8 concurrent). Its value is not raw speed but the OpenAI-compatible server with continuous batching: requests of different lengths and different turn counts are scheduled together without us writing the batching logic, and the upstream LRAT/ITER/Critic-R clients can talk to it unchanged. It took 50 s to start on the bf16 conversion with no special flags.
- A full agent question (2–3 searches, about 300 generated tokens plus 3 prefills of growing length) is about
  60 s with the current loop; with MLX batch 8 it should be roughly 8–10 s per question amortised, so the
  100-question pilot for one retriever drops from about 1.7 h to about 15 min, and the 500-question run from
  about 8 h to about 1.3 h per retriever and dataset.

## 2. Does MLX change the methodology?

Weights: identical (converted from the same safetensors without quantization; 5.8 GB bf16). Decoding: greedy in
both. Numerics: **not bit-identical**. On the three test prompts the two engines agreed on the first 10–20
tokens and then diverged:

| prompt | Transformers/MPS | MLX | vllm-metal |
|---|---|---|---|
| Pekar / Levertov, reasoning | "…Since I don't have this information directly, I will need to search…" | "…I'll first search for their birth years to compare them." | "…First, I will search for their birth years to compare them accurately." |
| Pekar / Levertov, first query | Harvey Pekar birth year | Harvey Pekar birth year | Harvey Pekar birth year |
| Centaurium / Dacrydium, first query | Are Centaurium and Dacrydium genera of plant species | Are Centaurium and Dacrydium genera of plant species? | Are Centaurium and Dacrydium **both genuses** of plant species |
| X-Large / Bathing Ape, reasoning | identical across all three for 60+ tokens | | |

Three engines, three slightly different texts. The first search query is usually identical but not always (the
Centaurium query differs in wording under vllm-metal, which will change which passages come back). So the
trajectories are equivalent in substance but not the same token sequence, and retrieval can diverge from the
first turn. This
is normal: bf16 matrix products accumulate in a different order in MLX and in PyTorch-MPS, and greedy decoding
amplifies any tie. The same divergence exists between PyTorch on MPS and PyTorch on CUDA, so "the same engine as
the paper" was never available to us anyway.

Rule we adopt: **one engine for all rows of a table.** Rows produced by different engines are not compared to
each other. The baseline table (Table 1a) and every live rollout in the report are produced with one engine; MLX
on the Mac for development and pilots, and whichever engine is used on the GPU box for the full runs, stated in
the report. Replay experiments (E2, E3) do not generate text, so they are engine-independent.

### 2.1 Does vllm-metal honour the loop's protocol? (verified)

The timing runs above deliberately sent no stop strings, so their printed continuations contain invented
`<information>` text. A separate check (`scripts/bench/stoptest_vllm_metal.sh`) sent five real Search-R1 prompts
with the loop's stop strings (`</search>`, `</answer>`) at temperature 0. For all five: the server's prompt token
count equalled the Transformers tokenizer's count (159/161/163/158/170), `finish_reason` was `stop`, the text ended
exactly at `</search>`, and no `<information>` tag appeared. So tokenization is identical and stop strings work;
the server can stand in for `model.generate` in the loop.

**Run-to-run nondeterminism under continuous batching.** Two clients ran this check against the same server at the
same time (temperature 0). Three of five outputs were identical; on the other two the reasoning wording and even
the first search query differed ("genera of plant species" vs "both genuses of plant species?"). When requests share
a decode step, bf16 reductions run in a different order, and greedy decoding turns a last-bit difference into a
different token. vLLM makes no batch-invariance promise. Consequence: "one engine per table" is necessary but not
sufficient; reported rows also need a fixed batching configuration (for example `--max-num-seqs 1` for the final
500-question runs, or the in-process MLX path with a fixed batch), and we report run-to-run variation on a small
sample alongside the three seeds and bootstrap intervals already planned. For pilots and the 3,000 training
rollouts the variation is harmless.

## 2.2 Whole trajectories: 12 questions through all three engines (29 Oct)

Same 12 HotpotQA test questions, full loop (reasoning → search → read → … → answer), real E5 retriever, greedy,
`</search>`/`</answer>` stops, at most 4 searches. vllm-metal served one sequence at a time; MLX in-process
single-stream. Scripts: `scripts/bench/engine_compare.py`, `engine_compare_mlx.py`, `compare_all.sh`;
trajectories in `results/bench/traj_{hf,mlx,vllm}.jsonl`.

| engine | mean s / trajectory | median | 12 questions | mean searches | EM | gold recall | answered |
|---|---|---|---|---|---|---|---|
| Transformers on MPS | 46.3 | 39.5 | 9.3 min | 2.00 | 0.67 | 0.92 | 12/12 |
| MLX | 14.4 | 13.2 | 2.9 min | 2.00 | 0.67 | 0.88 | 12/12 |
| vllm-metal (1 seq) | 15.4 | 13.9 | 3.1 min | 1.92 | 0.58 | 0.92 | 12/12 |

Per trajectory the laptop speed-up is **3.2×** (46 s → 14 s), less than the 7× token-throughput number because a
trajectory is dominated by prefill of a growing context and by the retriever, and because these runs were
single-stream; batched MLX / concurrent vllm-metal would bring it to the 8–10 s estimate.

**Agreement with Transformers, by context length.** Divergence grows with the prompt:

| compared with Transformers | first query (≈160-token prompt) | second query (450–840-token prompt) | same number of searches | same final answer | same EM |
|---|---|---|---|---|---|
| MLX | 5/12 | 4/7 | 7/12 | 10/12 | 12/12 |
| vllm-metal | 7/12 | 4/9 | 9/12 | 9/12 | 11/12 |

So greedy decoding in bf16 is engine-sensitive from the very first token (only about half of first queries match
word for word), and the longer the context the more often the paths differ. Yet the *outcome* is stable: EM
identical on 12/12 (MLX) and 11/12 (vllm-metal), gold recall within 0.04. The one EM difference (question
`5a84bc5b`, vizier of Ebla) is a genuinely ambiguous passage where vllm-metal's second query asked for "the
successor of Ibbi-Sipish" and the agent answered the king's name instead of the vizier's; all three engines had
the same gold recall of 1.0 on it. Nothing in the data suggests one engine is "more correct": Transformers and MLX
tie at 8/12, vllm-metal 7/12, on a 12-question sample where one question flips the score by 0.08.

**Why an engine can look "right" when another is "wrong".** Three mechanisms, all visible in these 12:
(1) a different wording of the sub-query retrieves a different passage set (`5a89da93`: MLX's single query found
one of two gold passages, the others found both); (2) a different stopping point (`5ab2da99`: MLX answered after
one search, the others after two, same answer); (3) a reasoning path that ends on a different entity in an
ambiguous context (`5a84bc5b`). None is a bug; all are the bf16 rounding-order effect compounded over turns. The
consequence for the project is the one already stated: pick one engine and one batching setting per table, and
never read a 1-question difference as a method effect.

## 3. The options, ranked

| Option | Speed-up over today | Changes the method? | Status |
|---|---|---|---|
| **MLX (mlx-lm) with batched generation** | ~7× | No (same weights, greedy); numerics differ as above | tested; recommended for pilots and training-trajectory rollouts |
| **vllm-metal** (vLLM scheduler + OpenAI server on MLX) | ~7× (same as MLX) plus continuous batching and an OpenAI server | No | tested; recommended as the *server* for upstream clients and for mixed-length batches |
| Transformers on MPS, batched | 1.5× | No | tested; not worth it |
| llama.cpp / Ollama, f16 GGUF | similar to MLX | No if f16; yes if quantized | not tested; MLX covers the need |
| 4-bit quantized models | fastest | **Yes** (different weights) | debugging only, never for reported rows |
| vLLM proper (CUDA) | 10–30× | No | GPU box only; `uv sync --extra cuda` |

## 4. What the authors' own code can and cannot do on a Mac

| Code | Runs on Mac? | What has to change | Method preserved? |
|---|---|---|---|
| Search-R1 `infer.py` | yes | device selection (2 lines); it already uses Transformers | yes; our `agent/searchr1.py` is this file ported, plus the `</search>` stop fix |
| Search-R1 training (veRL + vLLM) | no | — | n/a; we never train the agent |
| Critic-R `sr1_inference.py` (Critic-Embed driver) | yes | device selection; point `RETRIEVAL_ENDPOINT` at `er serve --retriever critic-embed` | yes |
| Critic-R retrieval server (`retrieval_server__stella400M.py`) | replace | needs faiss-gpu; our server reproduces its encoding recipe | yes (same prefix, pooling, projection) |
| Critic-R-Zero (`critic-r-zero.py`) | no | imports vLLM; needs a 72B critic | GPU box, Phase 2 |
| Agentic-R (FlashRAG `search-r1` pipeline) | partly | set generator `framework: hf`; replace faiss-gpu index with our server | yes, but one question at a time; easier to use our loop with the released `Agentic-R_e5` |
| LRAT / ITER / BrowseComp-Plus agents | client only | their agents are 20–30B models served over an OpenAI API; `mlx_lm.server` or vllm-metal speak that API, but the models do not fit in 16 GB | Phase 2 |
| Graph-R1 / EKA / PathRouter | no | veRL + vLLM training stacks | we reproduce their inference setting, not their training |

## 5. The engine layer (implemented 29 Oct)

The loop in `agent/searchr1.py` no longer calls Transformers directly: it asks a `Generator` (`agent/engines.py`)
for `generate(prompt) -> (new_text, hit_eos)`. Prompt construction (chat template), stop strings, the
`<information>` template, retrieval and answer extraction are the same code for every engine, so an engine can only
change *which tokens come out*, never the protocol. Three engines:

| `--engine` | what runs | concurrency | install | when |
|---|---|---|---|---|
| `transformers` (default) | HF `generate()` in-process on CUDA / MPS / CPU | 1 | base | reference; CUDA boxes without vLLM |
| `openai` | any OpenAI-compatible `/v1/completions` server: **vllm-metal** on a Mac, vLLM on CUDA | `--workers N` (server batches) | `brew install vllm-project/tap/vllm-metal` | **all Mac pilots and finals**, chunks |
| `mlx` | mlx-lm in-process on Apple Silicon | 1 | `uv sync --extra mac` | quick local checks when no server is up |

```bash
bash scripts/convert_agent_mlx.sh                      # once: models/searchr1-3b-it-bf16-mlx (bf16, no quantization)
bash scripts/serve_agent_vllm_metal.sh                 # terminal 1: vllm-metal, --max-num-seqs 8, port 8011
ENGINE=openai WORKERS=8 bash scripts/run_chunk.sh hotpotqa-test-c2of4-5a94c7      # terminal 2: your chunk, all retrievers
uv run er rollout --chunk <chunk> --retriever e5 --engine mlx                      # or in-process MLX
```

How the `openai` engine keeps the protocol: it posts the already-templated prompt string to `/v1/completions`
(not chat completions, so no second template), sends the loop's stop strings with `include_stop_str_in_output`,
and treats `finish_reason == "stop"` as end-of-turn only when the text does not end with a stop string. Tokenization
was verified identical to Transformers (§2.1). Every record stores `engine`, `engine_model` / `engine_url`,
`workers`, `machine`, `device`, `commit`.

Rules (docs/IDEAS.md): one engine and one `--workers` / `--max-num-seqs` setting per results table; the server
needs the GPU alone (stop encoders first); no quantized model anywhere. `--max-model-len` must exceed the loop's
worst case (prompt after four searches + 512 new tokens ≈ 4,700 on MuSiQue): the server runs at 8192; at 4096 a long
trajectory gets HTTP 400, which the engine now records as a `max_tokens` stop and reports, instead of crashing.

### 5.1 Agreement check, 20 HotpotQA test questions, E5, greedy (29 Oct)

| run | n | EM | Rec. | s/q | answer = ref | first query = ref | all queries = ref | same #turns |
|---|---|---|---|---|---|---|---|---|
| transformers (reference) | 20 | 0.750 | 0.925 | 42.3 | — | — | — | — |
| mlx | 20 | 0.750 | 0.925 | 13.9 | 0.80 | 0.45 | 0.20 | 0.50 |
| openai (vllm-metal, 1 worker) | 20 | 0.650 | 0.925 | 15.2 | 0.80 | 0.60 | 0.30 | 0.75 |
| openai x8 (vllm-metal, 8 workers) | 20 | 0.800 | 0.925 | 39.1 | 0.75 | 0.70 | 0.35 | 0.75 |

Wall-clock for the 20 questions: Transformers 14.1 min, MLX 4.6 min, vllm-metal 1 worker 5.1 min, **vllm-metal 8
workers 1.9 min (5.8 s per question, ~620 trajectories per hour)**. The `s/q` column is the per-record time; with 8
workers it includes queueing inside the server, so wall-clock ÷ N is the number to use.

Reading: gold recall is identical on every engine; the retriever sees the same sub-queries often enough that the
evidence outcome does not move. EM differs by one to three questions in 20 because greedy decoding amplifies
last-bit bf16 differences into different reasoning paths (first sub-query identical in 45–70 % of questions,
whole path identical in 20–35 %). This is the same size as the run-to-run variation we measured under concurrency,
so it is not an engine defect; it is why one table must come from one engine with one worker setting, and why
Table 4 reports a repeat-run delta. Both scripts: `scripts/bench/engine_agreement.sh` / `engine_agreement.py`.

## 6. Upstream clients

vllm-metal's server also serves the upstream drivers unchanged (Critic-R's `sr1_inference.py`, FlashRAG's
`search-r1` pipeline with an OpenAI generator, LRAT/ITER-style agents when the model fits): point them at
`http://localhost:8011/v1` with model name `searchr1`, and at `er serve` for retrieval.
