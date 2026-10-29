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

## 5. What we will do

1. Add an MLX backend to `agent/searchr1.py` behind a flag (`--engine mlx`), batched across questions, same
   prompt, same stop strings, same answer extraction; Transformers stays the default and the CUDA path.
2. Re-check parity on 20 questions (first-search agreement rate), record it in the report's reproducibility note.
3. Run the 100-question pilots and the 3,000 training-trajectory rollouts with MLX on the Mac.
4. vllm-metal matches MLX in speed; use its server (`vllm serve <mlx-dir> --port 8011`) for the upstream clients
   (Critic-R driver, FlashRAG, LRAT/ITER-style agents) instead of patching their generators, and as an
   alternative engine for our loop (`--engine openai --server-url http://localhost:8011/v1`).
