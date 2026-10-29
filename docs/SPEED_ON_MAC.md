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

Prefill on a 2,008-token prompt (what the agent's later turns look like, with three passages per turn in context),
32 new tokens: Transformers/MPS 16.8 s, MLX 4.5 s.

What this says:

- **Batching inside Transformers on MPS is useless.** Eight sequences at once give 1.5× the total throughput of one,
  and each sequence gets 5× slower. The MPS attention and padding paths do not scale; this is not worth changing.
- **MLX is 2.6× faster single-stream and 4.5× faster than Transformers at batch 8** (7× over our current
  single-stream loop), and its prefill is 3.7× faster, which matters more as the context grows turn by turn.
- A full agent question (2–3 searches, about 300 generated tokens plus 3 prefills of growing length) is about
  60 s with the current loop; with MLX batch 8 it should be roughly 8–10 s per question amortised, so the
  100-question pilot for one retriever drops from about 1.7 h to about 15 min, and the 500-question run from
  about 8 h to about 1.3 h per retriever and dataset.

## 2. Does MLX change the methodology?

Weights: identical (converted from the same safetensors without quantization; 5.8 GB bf16). Decoding: greedy in
both. Numerics: **not bit-identical**. On the three test prompts the two engines agreed on the first 10–20
tokens and then diverged:

| prompt | Transformers/MPS continues… | MLX continues… |
|---|---|---|
| Pekar / Levertov | "…Since I don't have this information directly, I will need to search for their birth years." | "…I'll first search for their birth years to compare them." |
| Centaurium / Dacrydium | "…I'll need to investigate each one separately…" | "…I will first look up information about Centaurium and then about Dacrydium…" |

Both then issue the same first search query ("Harvey Pekar birth year"; "Are Centaurium and Dacrydium genera of
plant species"), so the trajectories are equivalent in substance, but they are not the same token sequence. This
is normal: bf16 matrix products accumulate in a different order in MLX and in PyTorch-MPS, and greedy decoding
amplifies any tie. The same divergence exists between PyTorch on MPS and PyTorch on CUDA, so "the same engine as
the paper" was never available to us anyway.

Rule we adopt: **one engine for all rows of a table.** Rows produced by different engines are not compared to
each other. The baseline table (Table 1a) and every live rollout in the report are produced with one engine; MLX
on the Mac for development and pilots, and whichever engine is used on the GPU box for the full runs, stated in
the report. Replay experiments (E2, E3) do not generate text, so they are engine-independent.

## 3. The options, ranked

| Option | Speed-up over today | Changes the method? | Status |
|---|---|---|---|
| **MLX (mlx-lm) with batched generation** | ~7× | No (same weights, greedy); numerics differ as above | tested; recommended for pilots and training-trajectory rollouts |
| **vllm-metal** (vLLM scheduler + OpenAI server on MLX) | expected ≥ MLX plus continuous batching and prefix caching across turns | No | brew install in progress; benchmark queued |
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
4. If vllm-metal's benchmark beats MLX by a useful margin, use its server for the upstream clients (Critic-R
   driver, FlashRAG) instead of patching their generators.
