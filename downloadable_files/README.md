# downloadable_files — build once, share, download

Everything in this folder is either **built by one person and shared through Google Drive**, or small enough to be
committed. Nobody should have to rebuild the corpus or re-encode 44,666 passages on their own laptop.

```
downloadable_files/
  README.md              this file                                   (git)
  MANIFEST.json          sha256 + size of every shareable file        (git)  ← how a download is checked
  chunks/                question-id chunks for splitting runs        (git)
  data/                  built datasets + corpus                      (Drive, ~100 MB)
    hotpotqa/  musique/  {train,test}.jsonl, corpus.jsonl, stats.json, *.parquet
    union/corpus.jsonl   the one shared corpus (44,666 passages) that every index is built over
  indexes/union/         one entry per retriever                      (Drive, ~130–270 MB each)
    union-n44666-aa714a82__e5-base-v2__v1.npy / .faiss
    union-n44666-aa714a82__agentic-r-e5__v1.npy / .faiss
    union-n44666-aa714a82__critic-embed-stella400m__v1.npy / .faiss
    union-n44666-aa714a82__bm25s-k0.9-b0.4__v1/
```

Zips waiting to be uploaded are staged in **`to_export/`** at the repo root (git-ignored): `to_export/downloadable_files/`
for data and index zips, `to_export/results/` for finished chunk results, and `to_export/UPLOAD.md` listing what goes
where. Upload, then delete the folder.

## Why the index names look like that

`<corpus>-n<passages>-<fingerprint>__<retriever>__<version>`. The fingerprint is a hash of the ordered passage ids
of the corpus the index was built over. The code computes the expected name from *your* corpus file and only loads an
index whose name matches, so an embedding matrix can never be silently paired with a different corpus (another seed,
another sample size). If your corpus differs from the uploader's, the loader prints which builds it found and
rebuilds; the fix is to download the uploader's `data/` as well, not to rebuild.

`v1` is the build recipe version (see `INDEX_VERSION` in `src/earned_retrieval/retrieval/index.py`); bump it if the
encoding recipe changes (pooling, prefix, max length, projection), so old and new files cannot be confused.

## Does a file built on a Mac work on Windows or Linux?

Yes, byte for byte:

| file | format | portable? |
|---|---|---|
| `*.npy` | NumPy float32, little-endian, row *i* = passage *i* | yes (NumPy stores byte order in the header) |
| `*.faiss` | faiss-cpu `IndexFlatIP` of the same matrix (only for upstream code) | yes (little-endian, all current CPUs) |
| `bm25s` directory | JSON + NumPy arrays | yes |
| `*.jsonl`, `*.json` | UTF-8 text | yes (every open in our code is explicit `encoding="utf-8"`; Windows would otherwise read cp1252) |
| `*.parquet` | Arrow | yes |

What is **not** portable is the *recipe that produced* the dense matrices: an encoder run in fp16 on MPS versus bf16
on CUDA gives vectors that differ in the last bits, so two people must not each build "the same" index. One person
builds, everyone downloads: that is the point of this folder, and the sha256 manifest proves everyone has the same bytes.

## How-to: uploader (built something new)

```bash
uv run er build-data                                   # only if the corpus itself is new
uv run er build-index --retriever critic-embed        # writes the uniquely named files above
uv run python scripts/downloadables.py manifest       # records sha256 + size into MANIFEST.json
uv run python scripts/downloadables.py pack           # zips into to_export/downloadable_files/, one zip per item
git add downloadable_files/MANIFEST.json && git commit -m "manifest: critic-embed index" && git push
```

Upload the zips in `to_export/downloadable_files/` to the team Drive folder
(`IR_Project / downloadable_files`, same names). Zips are plain ZIP, so they also open in Windows Explorer; the
matrices are stored uncompressed inside (float32 does not compress), so pack and unpack take seconds.

## How-to: downloader (wants to run without building)

```bash
git pull                                              # gets the MANIFEST.json the uploader committed
# download the zips you need from Drive into one folder, e.g. ~/Downloads/ir_files/
uv run python scripts/downloadables.py unpack ~/Downloads/ir_files      # extracts into downloadable_files/ and verifies
uv run python scripts/downloadables.py verify                           # any time: ok / MISSING / MISMATCH per file
```

A `MISMATCH` means a corrupted or stale download: delete and re-download that item. `MISSING` just lists what you have
not downloaded; you only need `data__*` plus the index items for the retrievers you will run.

Minimum for the four Table 1a retrievers on a laptop: `data__hotpotqa`, `data__musique`, `data__union`, and the four
`indexes__union__*` zips (about 1.1 GB in total).

## Chunks: splitting the runs across people

`chunks/` holds a seeded random split of each dataset's test and train questions into **four disjoint chunks** plus a
50-question **overlap** slice per test split (`scripts/make_chunks.py`, seed 0). Names are unique and self-describing,
e.g. `hotpotqa-test-c2of4-5a94c7` (the suffix is a hash of its question ids). `chunks/CHUNKS.md` is the claim sheet:
write your name in the owner column and commit before you start, so nothing runs twice.

Run your chunks (dataset and split come from the chunk; every retriever on the same chunk, as decided in
`docs/IDEAS.md`). The queue runner moves to the next chunk by itself, stages each finished chunk in `to_export/`, and
can be re-run after an interruption (finished questions are skipped):

```bash
OWNER=srishti bash scripts/run_chunk.sh                       # every chunk with your name in chunks/CHUNKS.md
bash scripts/run_chunk.sh hotpotqa-test-c2of4-5a94c7 musique-test-c2of4-b7733f   # or an explicit queue
ENGINE=transformers bash scripts/run_chunk.sh <chunk>         # CUDA box without vLLM (default: ENGINE=openai WORKERS=8,
                                                              # which starts the vllm-metal server itself on a Mac)
uv run python scripts/chunk_status.py                         # done / total, EM, recall, engine, machine per chunk
```

Progress is one line per finished question (running EM / recall / ETA) in the terminal and in `logs/chunk_<chunk>.log`.
**Plug the Mac in and keep the lid open** (or an external display attached): the runner uses `caffeinate` against idle
sleep, but a closed lid on battery still sleeps, and a sleeping Mac turns 6 s per question into 20 minutes.
Results land in `results/chunks/<chunk>/<retriever>_subquery.jsonl`. Every record carries `machine`, `platform`,
`device`, `engine`, `workers`, `commit` and `chunk`. The `.jsonl` files are git-ignored (they are large); when a
chunk's runs are complete the runner calls `scripts/downloadables.py export-results`, which zips the folder into
`to_export/results/<chunk>.zip`; upload that to Drive under `results/chunks/`. Everyone also runs the overlap slice
once, with at least `e5`. Downloaders unzip chunk results into the repo root (the zip already contains the
`results/chunks/<chunk>/` path) before aggregating.

Merge everything that has been collected into `results/chunks/`:

```bash
uv run python scripts/aggregate_chunks.py
```

This writes `results/aggregated/<dataset>_<split>_<run>.jsonl.gz` (one merged trajectory file per run, committed),
`.metrics.json`, and `results/aggregated/TABLE1a.md`: one row per run with EM / F1 / recall / unsupported / turns, the
coverage (`n / expected`, with missing questions listed per chunk), which machines contributed, and the cross-machine
EM / recall agreement on the overlap slices (the Table 4 line). Fill `docs/TABLES.md` from that file.

Rule from `docs/IDEAS.md` (29 Oct): same engine, same batching setting, same code commit for all chunks of one
table. The aggregator shows the machine/commit mix per run so a mixed table is visible, not silent.

## Windows / Linux with an NVIDIA GPU

Use **WSL2 (Ubuntu) with the NVIDIA driver** on Windows; vLLM has no native Windows build and the shell scripts are bash.
Inside WSL: clone with `--recurse-submodules`, `bash scripts/setup_env.sh --cuda` (or `uv sync --extra dev --extra cuda`),
`uv run er download-models`, download + `unpack` the zips as above. Then `bash scripts/run_chunk.sh <chunk> …` works
unchanged: it detects `nvidia-smi` and starts `scripts/serve_agent_vllm_cuda.sh` (vLLM, bf16, the same fixed
`--max-num-seqs 8` / `--max-model-len 8192`; no MLX conversion needed). Native Windows without WSL can still run
`uv run er rollout --chunk <chunk> --retriever e5 --engine transformers` (single stream, slower).
VRAM: 3B bf16 weights ≈ 6 GB plus KV cache; 12 GB or more is comfortable at 8 sequences × 8192 tokens. On an 8 GB card
under WSL2, CUDA sees only ≈6.95 of 8 GiB (the GPU paravirtualisation reserve), so `GPU_MEM=0.86` is the ceiling and the
prefill chunk must be small for any KV cache to be left: `GPU_MEM=0.86 EXTRA_ARGS="--max-num-batched-tokens 2048"`
gives 0.8 GiB of KV cache (23k tokens) on an RTX 3070 Laptop; `scripts/run_queue_laptop.sh` sets exactly that. A driver-only
box has no `nvcc`, so the serve script uses vLLM's native sampler (irrelevant under greedy decoding). The rollout client keeps
its dense query encoders on CPU there (`ER_DEVICE=cpu`); records then show device=cpu, engine=openai, like device=mps on a Mac. Disable sleep in Windows power settings for the
duration. The engine is recorded per record (`engine=openai`, `engine_url`), and vLLM-CUDA differs from vllm-metal
only in kernel numerics (same class of greedy divergence as between two Macs); run the overlap slice on the new machine
too so the cross-machine agreement line in Table 4 covers it.
