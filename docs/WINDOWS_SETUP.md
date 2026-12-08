# Setting up a Windows computer, from clone to every experiment

Written 8 Dec 2026. This takes a Windows 10 / 11 computer with an NVIDIA GPU from nothing to a machine that can run
every experiment of the project, including the extended-research queue. All numbers and timings come from the one
laptop the project used (RTX 3070 Laptop, 8 GB, WSL2 Ubuntu 24.04).

**Shared Drive folders** (section 5 uses them):

- data and indexes (`downloadable_files`): https://drive.google.com/drive/folders/18m-TeCJAT445xbDQ3N2RBz_CXXb8rij4
- results (`results / chunks`): https://drive.google.com/drive/folders/1DucMLC-cN7s3-sCpnZcjebYtYU2J9typ

Contents: 1. What you need · 2. Windows side · 3. Linux side and the clone · 4. Models · 5. Downloading the shared
files from Drive · 6. Check the setup · 7. The submitted experiments · 8. The extended-research jobs · 9. After a
run: tables and uploads · 10. Problems seen on the laptop · 11. Extended research on an RTX 5070 laptop ·
12. Each research question and table in detail

---

## 1. What you need

| item | requirement | why |
|---|---|---|
| GPU | NVIDIA, 8 GB or more | The agent (Search-R1, Qwen2.5-3B) takes about 6 GB in bf16. 12 GB or more is comfortable. |
| Windows | 10 (21H2 or later) or 11, with WSL2 | The agent server (vLLM) has no native Windows build, and every script is bash. |
| Disk | about 40 GB free on the drive that holds WSL (an estimate) | Python environment with vLLM, the agent (6.2 GB), retrievers, 2.4 GB of indexes, results. When drive C: filled up on the laptop, WSL crashed. |
| Internet | for setup, and for the jobs marked "internet" in section 8 | Model and dataset downloads. |

Everything below runs **inside WSL** unless a step says PowerShell.

## 2. Windows side (PowerShell, once)

1. **Install the current NVIDIA driver in Windows** (the normal Game Ready or Studio driver). Do not install a
   driver or CUDA inside Linux: WSL uses the Windows driver.
2. **Install WSL2 with Ubuntu 24.04.** In PowerShell opened as administrator:

```powershell
wsl --install -d Ubuntu-24.04
```

   Restart when asked, then open "Ubuntu 24.04" from the Start menu and choose a Linux user name and password.

3. **Stop Windows from sleeping while jobs run** (plugged in):

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```

4. **Keep one Ubuntu window open while a job runs.** WSL shuts Linux down a few seconds after its last terminal or
   connection closes, and that kills every job in it, tmux included.

## 3. Linux side and the clone (inside Ubuntu)

Check that Linux sees the GPU. This must print the card and its memory:

```bash
nvidia-smi
```

Install the tools the scripts use:

```bash
sudo apt update && sudo apt install -y git curl tmux zip unzip build-essential
```

Clone into the Linux home folder, not under `/mnt/c` (the Windows drive is many times slower from Linux). The
extended-research work is on the branch `extended-research`; the submitted state is `main`.

```bash
cd ~ && git clone --recurse-submodules https://github.com/srishti-singh-codes/IR_Project.git
```

```bash
cd ~/IR_Project && git checkout extended-research
```

`--recurse-submodules` also fetches the 13 upstream repositories in `third_party/`. They are reference copies; our own
code in `src/` does not import them, so a clone without them still runs everything in this file.

Create the environment. This installs `uv` if it is missing, then Python 3.11/3.12, PyTorch with CUDA, and vLLM
(pinned to 0.22.1 in `uv.lock`; do not upgrade it, every results table was produced with this version):

```bash
bash scripts/setup_env.sh --cuda
```

If the shell then says `uv: command not found`, add it to the path and repeat:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

Give this machine its own name. It is written into every trajectory record (provenance), and the job scripts
otherwise label everything with the old laptop's name:

```bash
echo 'export ER_MACHINE=<yourname>-<gpu>-wsl2' >> ~/.bashrc && source ~/.bashrc
```

## 4. Models

The four checkpoints every experiment needs (the frozen agent, E5-base-v2, Agentic-R, Critic-Embed), about 8 GB
into the Hugging Face cache:

```bash
uv run er download-models
```

The extended-research jobs set `HF_HUB_OFFLINE=1`, so a model that is not in the cache makes the job fail instead
of downloading. Fetch the extra models once, only for the jobs you plan to run:

| model | used by jobs |
|---|---|
| `Qwen/Qwen3-Embedding-0.6B` | 30d, 38 |
| `Yuqi-Zhou/LRAT-Qwen3-Embedding-0.6B`, `ielabgroup/ITER-Qwen3-Embedding-0.6B` | 30e |
| `BAAI/bge-reranker-base` | 31 |
| `intfloat/e5-large-v2` | 11, 11b, 37 |

```bash
uv run huggingface-cli download Qwen/Qwen3-Embedding-0.6B
```

The other way is to let one job go online: put `HF_HUB_OFFLINE=0` in front of the command that starts it.

The 7B agent (30.5 GB) is not worth downloading: jobs 32b and 36 could not run it on an 8 GB card.

## 5. Downloading the shared files from Drive

The Drive folder holds what one person built so that nobody rebuilds it. Its layout, as listed in
`to_export/UPLOAD.md` on the uploader's machine:

| Drive folder | what | size | where it goes in the clone |
|---|---|---|---|
| `IR_Project / downloadable_files /` | `data__hotpotqa.zip`, `data__musique.zip`, `data__twowiki.zip`, `data__union.zip`; one `indexes__...zip` per retriever (E5, Agentic-R, Critic-Embed, BM25 on the union corpus; E5 on 2Wiki) | 9 zips, 2.4 GB | `downloadable_files/data/`, `downloadable_files/indexes/` |
| `IR_Project / results / chunks /` | one zip per finished question chunk (raw trajectories of every retriever) | 62 zips, about 150 MB | `results/chunks/<chunk>/` |
| same folder | `e2_adapters__<machine>.zip`, `e3_history__<machine>.zip` | 18 MB | `results/ours/e2/`, `results/ours/e3/` |
| same folder | `xr_extended_metrics__<machine>.zip` (metric files of every extended-research job) | 25 MB | `results/ours/xr/`, `results/aggregated/`, `extended_research/results/` |

**What you need.** To run experiments: all of `downloadable_files`. The merged trajectories
(`results/aggregated/*.jsonl.gz`) and the attention files the adapter needs are already in git, so the chunk zips
are only needed to rebuild the aggregated tables or to add new chunks. The `xr_extended_metrics` zip is needed to
rebuild `extended_research/results/SUMMARY.md` without rerunning the jobs.

### 5a. Get the files onto the computer

From the command line, one command per folder (both are shared as "anyone with the link"). The rest of this
section assumes these two target folders:

```bash
uvx gdown --folder "https://drive.google.com/drive/folders/18m-TeCJAT445xbDQ3N2RBz_CXXb8rij4" -O ~/ir_drive/downloadable_files
```

```bash
uvx gdown --folder "https://drive.google.com/drive/folders/1DucMLC-cN7s3-sCpnZcjebYtYU2J9typ" -O ~/ir_drive/chunks
```

`gdown` has stopped at 50 files per folder in the versions we know, and the results folder holds 67 when complete.
If it stops short, or Google answers "too many users have viewed or downloaded this file", use the browser: open
each link in Windows, choose Download all (Drive zips the folder), extract in Windows `Downloads`, and copy from
Linux, where that folder is `/mnt/c/Users/<WindowsUser>/Downloads/`:

```bash
mkdir -p ~/ir_drive && cp -r /mnt/c/Users/<WindowsUser>/Downloads/<extracted folder> ~/ir_drive/chunks
```

Check that everything arrived: 9 zips in the first folder, 67 in the second.

```bash
ls ~/ir_drive/downloadable_files/*.zip | wc -l; ls ~/ir_drive/chunks/*.zip | wc -l
```

### 5b. Data and indexes

`unpack` extracts every zip of a folder into `downloadable_files/` and checks each file against the sha256 in
`downloadable_files/MANIFEST.json` (committed, so run `git pull` first):

```bash
uv run python scripts/downloadables.py unpack ~/ir_drive/downloadable_files
```

Every line must be `ok`. `MISMATCH` is a broken download: fetch that zip again. `MISSING` only lists what you did
not download. Check again at any time:

```bash
uv run python scripts/downloadables.py verify
```

Index file names contain a fingerprint of the corpus they were built over (`union-n122003-724357a3__e5-base-v2__v1`).
The code only loads an index whose name matches your corpus file, so never rename them and never rebuild "the same"
index yourself: vectors encoded on another GPU differ in the last bits.

### 5c. Results

Chunk zips already contain the path `results/chunks/<chunk>/`, and the metrics zip contains paths from the
repository root, so both are extracted in the repository folder. `-n` never overwrites a file you already have:

```bash
cd ~/IR_Project && for z in ~/ir_drive/chunks/*-c*of*.zip ~/ir_drive/chunks/*-overlap50-*.zip; do unzip -n -q "$z"; done
```

```bash
cd ~/IR_Project && unzip -n -q ~/ir_drive/chunks/xr_extended_metrics__*.zip
```

`unzip` warns about two folders stored with `../` in their names and strips the dots; that is harmless. The two
older zips start at `e2/` and `e3/` and go one level down:

```bash
mkdir -p results/ours && unzip -n -q ~/ir_drive/chunks/e2_adapters__*.zip -d results/ours && unzip -n -q ~/ir_drive/chunks/e3_history__*.zip -d results/ours
```

## 6. Check the setup

Device, data folder and indexes the code will use:

```bash
uv run er info
```

Twenty questions end to end without the server (slow, single stream; it only has to finish and print EM and recall):

```bash
uv run er rollout --dataset hotpotqa --retriever e5 --limit 20 --engine transformers
```

The agent server, with the settings of every live run on an 8 GB card. Under WSL2 CUDA sees about 6.95 of 8 GiB,
so 0.86 is the ceiling, and the small prefill chunk leaves room for the KV cache. On 12 GB or more, drop both
variables. It is up when `curl localhost:8011/v1/models` answers (2 to 5 minutes); log `logs/vllm_cuda_server.log`.

```bash
GPU_MEM=0.86 EXTRA_ARGS="--max-num-batched-tokens 2048" bash scripts/serve_agent_vllm_cuda.sh
```

Stop it with Ctrl-C, or from another terminal:

```bash
pkill -f "vllm serve"
```

**Rule for every table:** one engine, one batching setting, one code commit. The fixed setting is vLLM in bf16,
`--max-num-seqs 8`, `--max-model-len 8192`, 8 workers, greedy decoding. The same agent on two machines disagrees
on about one question in six, so do not mix your runs with another machine's inside one comparison.

## 7. The submitted experiments (branch `main` or `extended-research`)

Start long runs inside tmux so that closing the terminal tab does not kill them: `tmux new -s work`, run the
command, detach with Ctrl-b then d, come back with `tmux attach -t work`.

| experiment | command | what it does | needs | time on the RTX 3070 |
|---|---|---|---|---|
| Table 1a, baselines | `bash scripts/run_chunk.sh <chunk> [<chunk> ...]` | Live rollouts of the frozen agent on one question chunk with BM25, E5, Agentic-R, Critic-Embed. Starts and stops the server itself, resumes per question. Chunk names: `downloadable_files/chunks/CHUNKS.md`. | data, 4 indexes, agent | about 6 s per question |
| Progress | `uv run python scripts/chunk_status.py` | Done / total, EM, recall, engine and machine per chunk. | | seconds |
| Merge | `uv run python scripts/aggregate_chunks.py` | Merges `results/chunks/` into `results/aggregated/` (one trajectory file and one metrics file per run, `TABLE1a.md`). | chunk results | 1 to 2 min |
| E1 (RQ1, RQ3) | `bash scripts/experiments/e1_attention.sh` | Teacher-forced attention pass over the train trajectories; lucky share and attention AUCs. `LIMIT=50` for a trial. | aggregated train trajectories, GPU free | about 1 h per dataset |
| E2, Table 1b | `bash scripts/experiments/e2_adapter.sh` | Rank-16 query adapter under every label condition (C1, size-matched C1, C2, G1, RQ3 weights), three seeds. `SMOKE=1` for a one-minute trial. | E1 attention file, E5 index | about 2 s per condition |
| E3, Table 1c (RQ2) | `bash scripts/experiments/e3_history.sh` | Query attention, then the input conditions B0 to B6 replayed on the logged search states. No agent. | aggregated test trajectories | 15 to 20 min per dataset |
| E4, live | `bash scripts/experiments/e4_live.sh` | 2,000 test questions per dataset under five retriever settings (question + sub-query, plus reasoning, C2 / G1 / C1 adapters). Resumable. | E2 adapters, agent | 5 to 8 h |
| RQ4, Table 3 | `bash scripts/experiments/rq4_policy_shift.sh` | Two other released agents on 500 questions per dataset with four retriever settings. `AGENTS=B1 DATASETS=hotpotqa` for a 40-minute trial. | internet once (two 6 GB agents) | 3 to 4 h |

On an 8 GB card put the two server variables in front of every live command, for example:

```bash
GPU_MEM=0.86 EXTRA_ARGS="--max-num-batched-tokens 2048" ER_DEVICE=cpu bash scripts/run_chunk.sh hotpotqa-test-c1of4-ac2940
```

`ER_DEVICE=cpu` keeps the query encoder off the GPU while the server holds it. Each script has a comment block at
its top saying what it needs and writes; logs are in `logs/`.

## 8. The extended-research jobs (branch `extended-research`)

One script per experiment in `extended_research/jobs/`. `extended_research/README.md` has the same list with the
history of what went wrong; `extended_research/FINDINGS.md` has what each job showed.

### Running one job by hand

Jobs read their settings from `_env.sh`, which needs `REPO`:

```bash
cd ~/IR_Project && mkdir -p logs/xr && REPO=$PWD bash extended_research/jobs/38_prev_queries.sh > logs/xr/38_prev_queries.log 2>&1
```

Follow it from a second terminal:

```bash
tail -f ~/IR_Project/logs/xr/38_prev_queries.log
```

### Running the whole queue

The runner executes the jobs in name order, each once, and continues after a failed job. **Before every job it
resets the checkout to `origin/extended-research` and discards uncommitted changes to tracked files.** Commit and
push what you want to keep, or switch the sync off with `XR_NO_SYNC=1` as below.

Skip the three jobs that cannot run on an 8 GB card by marking them done first:

```bash
mkdir -p logs/xr && printf '%s\n' 32b_bigger_agent 34_bigger_encoder_both 36_bigger_agent_retry >> logs/xr/done.txt
```

Start it:

```bash
tmux new -d -s xr "XR_NO_SYNC=1 bash extended_research/queue_runner.sh"
```

- Overview: `cat logs/xr/queue.log`. Per job: `logs/xr/<job>.log`. Finished: `logs/xr/done.txt`; failed: `logs/xr/failed.txt`.
- Run a job again: delete its line from `done.txt` or `failed.txt`.
- Stop after the current job: `touch logs/xr/STOP`. Stop now: `tmux kill-session -t xr; pkill -f "vllm serve"`.

### The jobs

"GPU" jobs train or replay and need the card free. "Agent" jobs start the agent server themselves. Times are
measured on the RTX 3070. Outputs go to `results/ours/xr/` unless stated.

**RQ1: does evidence filtering (C2) beat answer filtering (C1)?**

| job | what it tests | needs | time |
|---|---|---|---|
| `02_adapter_ablations` | Is the small adapter the ceiling, and do the fixed choices matter? Adapter rank 4 to 768; 4 or 64 negatives; negatives from the top 20, top 1,000 or random; 10 / 25 / 50 % of the training data; faithful threshold 50 %. | GPU | 30 min |
| `32_adapter_depth20` | Repairs one cell of job 02 (negatives from the top 20 need 8, not 16). | GPU | 5 min |
| `03_finetune` | Full fine-tuning of E5 with the Agentic-R recipe instead of an adapter, passage index frozen, with all and with part of the data. | GPU | 15 min |
| `04b_smalldata_subsets` | The small-data cells of jobs 02 and 03 again on other random subsets, to see whether a difference there was one lucky draw. | GPU | under 1 h |
| `11_bigger_encoder`, `11b_bigger_encoder_musique` | The same fine-tuning with e5-large-v2. 11b reruns the MuSiQue half, which hit the memory cap in 11. | internet once, GPU | 40 + 20 min |
| `33_finetune_both`, `35_finetune_both_seed1`, `40_finetune_both_seeds` | Fine-tuning as in the cited paper: the passage side learns too and the corpus is re-encoded after every run. Seeds 0, 1, and 2 to 4. Batch of 8 queries (16 do not fit 8 GB). | GPU | 5.8 + 4.9 + 3.7 h |
| `34_bigger_encoder_both`, `37_bigger_encoder_both_b2` | The same with e5-large-v2. Batch 4 does not fit 8 GB (job 34 fails); job 37 uses batch 2, one seed. | GPU | 2.8 h (37) |
| `30b_label_ablations` | Which labels carry the training signal: label noise at 10 to 100 %, wrong-answer against correct trajectories, the four answer × evidence cells, answer-bearing passages as positives. Ten seeds, three datasets. | GPU, job 10 | 18 min |
| `30_live_seeds` | Adapter seeds 1 and 2 live on MuSiQue for C1 and C2: does a live difference survive reseeding? | agent | 5.0 h |

**RQ2: does history in the retriever's input help?**

| job | what it tests | needs | time |
|---|---|---|---|
| `04_replay_ablations` | Read-passage demotion in replay; history budget 32 / 128 / 256 tokens instead of 64. | GPU | 30 min |
| `05_demotion_live` | Read-passage demotion live, both inputs, both datasets. | agent | 3.7 h |
| `30d_modern_embedder` | The RQ2 replay with an instruction-following embedder (Qwen3-Embedding-0.6B, untuned), also in AgentIR's reasoning format, at 64 and 256 history tokens. Builds its two indexes first. | GPU, Qwen3 model, job 10 | 2.0 h |
| `30e_trajectory_embedders` | The same with the two released embedders trained on agent trajectories (LRAT, ITER), ITER's input parts switched on one at a time. Builds four indexes first. | GPU, LRAT and ITER models, job 10 | 2.6 h |
| `31_retrievers_rerank` | The same search states with BM25, Agentic-R and Critic-Embed; a cross-encoder reranking the top 20 after history is added. | GPU, reranker model | 6.2 h |
| `38_prev_queries` | The history ITER recommends: the earlier sub-queries of the trajectory (inputs B7, B7q), with E5 and Qwen3. | GPU, jobs 10 and 30d | 0.7 h |

**RQ3: do attention weights help?**

| job | what it tests | needs | time |
|---|---|---|---|
| `20_heads` | Attention from heads selected with the QRHead / CoRe scores instead of layer averages, for the adapter weights and for history selection. | GPU | 3 h |
| `10b_twowiki_attention_variant` | The RQ3 conditions on 2Wiki with the attention variant its own development questions chose. | GPU, job 10 | 5 min |
| `10c_attention_variant_seeds` | Replication of 10b: ten seeds, both variants, three datasets. | GPU, job 10 | 25 min |
| `32c_twowiki_attention_live`, `39_twowiki_attention_live_seeds` | The same finding live on 2,000 2Wiki questions: uniform-weight against attention-weight adapter, seed 0, then seeds 1 and 2. | agent, job 10 | 1.8 + 3.5 h |

**Where lucky answers come from, and the baseline**

| job | what it tests | needs | time |
|---|---|---|---|
| `01_baseline_laptop` | Reruns on this machine the baseline chunks that another machine ran, so the live baseline comes from one machine. On a new computer this means all of them. | agent, chunk results of section 5c | 30 min on the laptop, about 3.5 h from nothing |
| `10_twowiki` | Third dataset, 2WikiMultiHopQA: data, index, 7,000 rollouts, E1, E2, E3, fine-tuning. Jobs 10b, 10c, 30b to 30e, 32c, 32d, 38 and 39 use its outputs. | internet, agent and GPU | 5 h |
| `21_blockgold`, `32d_twowiki_blockgold` | Evidence-blocked rollouts: the gold passages can never be retrieved. How much exact match survives? | agent (32d: job 10) | 1.8 + 1.1 h |
| `30c_empty_search` | Closed-book rollouts: every search returns nothing. How much does the agent answer from its own weights? | agent, job 10 | 2.4 h |
| `32b_bigger_agent`, `36_bigger_agent_retry` | Search-R1 7B as the agent in 4-bit. Both failed: the quantisation plugin does not work with vLLM 0.22.1. Needs a GPU with 16 GB or more and a different setup. | | not runnable on 8 GB |

The 2Wiki data and its E5 index are on Drive (`data__twowiki.zip`, `indexes__twowiki__...zip`) and the 2Wiki
trajectories are in git, so the jobs marked "job 10" run after section 5 without rerunning job 10 itself, except
30d, 30e and 38, which also need the Qwen3-family indexes: those were never uploaded and are built by 30d and 30e.

## 9. After a run: tables and uploads

Merge chunk results, then build the extended-research summary (`collect.py` takes more than ten minutes: it
bootstraps every comparison) and the per-hop breakdown:

```bash
uv run python scripts/aggregate_chunks.py > /dev/null
```

```bash
uv run python extended_research/scripts/collect.py && uv run python extended_research/scripts/breakdown.py
```

Outputs: `results/aggregated/TABLE1a.md`, `extended_research/results/SUMMARY.md`, `extended_research/results/breakdown.md`.

Stage what a teammate would otherwise have to recompute, after every finished run:

```bash
uv run python scripts/downloadables.py manifest && uv run python scripts/downloadables.py pack
```

```bash
uv run python scripts/downloadables.py export-results
```

`pack` zips new data and indexes into `to_export/downloadable_files/`; `export-results` zips finished chunks into
`to_export/results/`. `to_export/UPLOAD.md` then lists every file and its Drive folder. Upload them, commit
`downloadable_files/MANIFEST.json` if it changed, and delete `to_export/`. Raw trajectories (`results/chunks/`,
`*.jsonl`) are deliberately not in git.

## 10. Problems seen on the laptop

| what you see | cause and fix |
|---|---|
| `nvidia-smi` not found, or no GPU, inside Ubuntu | Windows NVIDIA driver missing or old, or the distro is WSL1. In PowerShell: `wsl -l -v` must show version 2; `wsl --update`. |
| "server did not come up" in a log | A dead server still holds the GPU: `pkill -f "vllm serve"; nvidia-smi`, then start again. Or the two 8 GB variables of section 6 are missing. |
| A training job crawls at many seconds per update | The batch does not fit; on Windows the driver spills into system memory instead of failing. Lower the batch. `finetune.py` prints seconds per update and `--abort-slower-than` ends a crawling run. |
| A job fails at once with a "not found in cache" or offline error | The model is not downloaded and the job runs offline: section 4. |
| The loader says it found other index builds and starts rebuilding | Your corpus file differs from the uploader's. Download the `data__*` zips too; do not rebuild. |
| Every job died when the terminal was closed | WSL shut down with its last window: section 2, step 4. Rollouts resume per question when started again. |
| Linux commands give I/O errors | WSL crashed (drive C: full). Free space, then `wsl --shutdown` in PowerShell and open Ubuntu again. |
| A job's edits to tracked files vanished | The queue runner reset the checkout: section 8, "Running the whole queue". |
| `vllm serve` fails to start after installing a package | A vLLM plugin that does not match 0.22.1 breaks the server (this happened with `vllm-bnb-plugin` 0.0.3). Remove it: `uv pip uninstall <package>`. |

Native Windows without WSL can run the single-stream path only (`uv sync --extra dev`, then
`uv run er rollout ... --engine transformers`); it is far slower and no table of the project used it.

---

## 11. Extended research on an RTX 5070 laptop

Sections 2 to 6 apply unchanged. This section says what is different on a newer card and in which order to run the
extended-research jobs on a second machine. Nothing here has been run on a 5070: the project only ever had the
RTX 3070. Treat the first hour as a trial.

### 11a. Find out which 5070 it is

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv
```

| what it prints | what it means for the jobs |
|---|---|
| about 8 GB (the RTX 5070 Laptop GPU) | Faster than the 3070, same memory. Every memory limit of the old laptop still applies: the two server variables, batch 8 for both-tower fine-tuning, batch 2 for e5-large, no 7B agent. |
| about 12 GB (RTX 5070 Ti Laptop GPU, or a desktop 5070) | The server runs without the two variables. Larger training batches fit, but see 11d before using them. |

### 11b. Software

- **Driver.** 50-series cards need a current Windows NVIDIA driver; update it before anything else (section 2).
- **PyTorch.** No change. `uv.lock` pins torch 2.11.0 with the CUDA 13 runtime on Linux, which supports the
  50 series. `bash scripts/setup_env.sh --cuda` installs exactly that.
- **vLLM.** Stay on the pinned 0.22.1. Check that it starts on this card before queueing anything (section 6):
  if `curl localhost:8011/v1/models` answers, the engine is the same as in every earlier table.
- **Memory setting on 8 GB.** Start with the laptop's values (`GPU_MEM=0.86`, `--max-num-batched-tokens 2048`).
  The job scripts set these by default whenever `nvidia-smi` exists. If the server fails with an out-of-memory
  message in `logs/vllm_cuda_server.log`, lower `GPU_MEM` in steps of 0.02.
- **On 12 GB.** Override the defaults for the whole session, so the jobs do not apply the 8 GB limits (the single
  space is deliberate: an empty value would be replaced by the default):

```bash
export GPU_MEM=0.90 EXTRA_ARGS=" "
```

### 11c. Name the machine and keep its results apart

```bash
echo 'export ER_MACHINE=<yourname>-rtx5070-wsl2' >> ~/.bashrc && source ~/.bashrc
```

This matters more than it looks. The same frozen agent on two machines disagrees on about one question in six
(different GPU kernels change a few tokens under greedy decoding, and trajectories then diverge). So:

- **Live jobs** (marked "agent" in section 8) are only comparable with a baseline from the same machine. Do not
  pair a 5070 run with the 3070 baseline that is in git.
- **Replay and training jobs** (marked "GPU") read the logged trajectories from git, so they answer the same
  question on any machine. Their numbers will still differ from the 3070's in the last digit.
- Every table states its machine. Never put runs from both laptops into one comparison.

### 11d. Do not change batch sizes inside a comparison

A larger card tempts you to raise the batch. Both-tower fine-tuning used a batch of 8 queries in jobs 33, 35 and
40 because 16 did not fit 8 GB; a 5070 run at 16 is a different recipe (more in-batch negatives) and cannot be
added to those five seeds. Either keep the job scripts as they are, or rerun **all** conditions and seeds of that
comparison at the new batch and report it as its own table.

### 11e. Order of work

**Step 1: replay and training jobs (no agent; about 2.5 hours on the 3070).** These need only section 5 and give
a quick check that the new machine reproduces the old conclusions:

```bash
cd ~/IR_Project && mkdir -p logs/xr && for j in 02_adapter_ablations 32_adapter_depth20 03_finetune 04_replay_ablations 04b_smalldata_subsets 10b_twowiki_attention_variant 10c_attention_variant_seeds 30b_label_ablations; do REPO=$PWD bash extended_research/jobs/$j.sh > logs/xr/$j.log 2>&1; echo "$j exit $?"; done
```

Then compare with the laptop's numbers. `collect.py` rebuilds the summary from whatever is in `results/ours/xr/`;
copy the committed summary first so that you can diff the two:

```bash
cp extended_research/results/SUMMARY.md /tmp/SUMMARY_3070.md && uv run python extended_research/scripts/collect.py && diff /tmp/SUMMARY_3070.md extended_research/results/SUMMARY.md | head -80
```

Expect the same signs and overlapping intervals, not identical digits. If you extracted
`xr_extended_metrics__*.zip` (section 5c), move `results/ours/xr/` aside first, otherwise the summary mixes the two
machines' files. Sections whose jobs you have not run will be missing or empty; that is expected.

**Step 2: this machine's own live baseline (about 3.5 hours at the 3070's speed).** Everything live is paired
against it.

```bash
REPO=$PWD bash extended_research/jobs/01_baseline_laptop.sh > logs/xr/01_baseline_laptop.log 2>&1
```

It writes `results/chunks/<chunk>/e5_subquery_laptop.jsonl` for the 2,000 test questions of HotpotQA and MuSiQue.
For 2Wiki the baseline comes from job 10 (5 hours on the 3070, needs internet); run it only if you want the 2Wiki
live jobs (32c, 32d, 39).

**Step 3: the live jobs you care about**, each against the step 2 baseline: `21_blockgold`, `30c_empty_search`,
`30_live_seeds`, `05_demotion_live`. Then merge and summarise as in section 9.

**Step 4: the long fine-tuning jobs** (33, 35, 40, then 37), if there is time: 5.8 + 4.9 + 3.7 + 2.8 hours on the
3070.

To run everything unattended instead, use the queue (section 8, "Running the whole queue"); it runs the jobs in
name order, which is close to the order above.

### 11f. What a 5070 can add that the 3070 could not

| open item | on 8 GB | on 12 GB |
|---|---|---|
| More seeds for e5-large with both towers (job 37 has one seed, so its +0.8 is not interpretable) | Possible at batch 2: copy job 37 and change `--seeds 0`. About 2.8 h per seed on the 3070. | Same, and batch 4 may fit (job 34's setting). All seeds must then be rerun at batch 4. |
| More live seeds for the RQ3 comparison on 2Wiki (three seeds resolve about two points of exact match) | Possible: copy job 39 and change the seeds. About 53 minutes per live run on the 3070. Needs job 10 on this machine first. | Same. |
| The 7B agent | No. The 4-bit route failed with vLLM 0.22.1 (jobs 32b, 36). | No. The 7B weights alone are about 15 GB in bf16; this needs a 16 GB card or more, or a vLLM upgrade, which changes the engine for every table. |
| A Wikipedia-scale corpus | No: about a million extra passages to encode, and every live run repeated on it. | Never started; days of work even where it fits. |

A new job is a new file in `extended_research/jobs/` whose name starts with a number. Copy the closest existing
job, keep the first `source ... _env.sh` line, and write its outputs to a new folder under `results/ours/xr/` so
that nothing existing is overwritten.

---

## 12. Each research question and table in detail

Section 7 lists the commands; this section says, for every table, what question it answers, the exact commands in
order, where the output lands and how to read it. Run everything from `~/IR_Project`. Filled tables with captions
are in `docs/TABLES.md`; the extended results are in `extended_research/results/SUMMARY.md` (section numbers below
refer to that file).

**The setting in one paragraph.** A frozen agent (Search-R1, Qwen2.5-3B) answers multi-hop questions by writing
sub-queries; a retriever returns three passages per sub-query. We never train the agent, only the retriever, on
the agent's own logged trajectories. A trajectory is *faithful* when the answer is correct and every annotated
gold passage was shown, and *lucky* when the answer is correct without that. The project asks whether the
difference matters for training the retriever.

**The metrics.**

| metric | meaning |
|---|---|
| EM, F1 | Exact match and token F1 of the agent's final answer. Live runs only. |
| Rec. (gold recall) | Share of a question's gold passages shown at any turn. "Full" = all of them. |
| Recall@3 (replay) | Share of gold passages in the top 3 at a logged search state, averaged within a question, then over questions. |
| NewGoldRecall@3 | The same, counting only gold passages not shown at earlier turns. Primary metric of RQ2. |
| Δ with [a, b] | Paired difference over the same questions with a 95 % bootstrap interval. An interval that contains 0 is "no measurable difference". |

**Live against replay.** A *live* run lets the agent answer again with a changed retriever (hours, needs the agent
server). A *replay* re-retrieves at the search states of trajectories that are already logged (minutes, GPU only,
no agent). Replay is cheap and exactly paired, but it cannot show what the agent would have done next.

### 12a. Table 0: retrieval without the agent

**Question.** How good is each retriever when the raw question is the query? A sanity row before any agent runs.

```bash
for d in hotpotqa musique; do for r in bm25 e5 agentic-r critic-embed; do uv run er retrieval-eval --dataset $d --retriever $r --topk 10; done; done
```

**Output.** `results/baselines/retrieval_<dataset>_test_<retriever>.metrics.json`. About a minute per cell.

**Reading it.** Recall@1 / 3 / 5 / 10 and the share of questions with all gold passages in the top 3. The two
retrievers trained on agent trajectories (Agentic-R, Critic-Embed) roughly tie E5 here, because a raw question is
not the input they were trained for. Their real comparison is Table 1a.

### 12b. Table 1a: released retrievers under the frozen agent (live)

**Question.** With the agent writing the sub-queries, how do BM25, E5, Agentic-R and Critic-Embed compare?

The 2,000 test questions per dataset are split into 16 chunks (`downloadable_files/chunks/CHUNKS.md`). One command
per set of chunks; it starts the server, runs all four retrievers and resumes after an interruption:

```bash
GPU_MEM=0.86 EXTRA_ARGS="--max-num-batched-tokens 2048" ER_DEVICE=cpu bash scripts/run_chunk.sh hotpotqa-test-c1of4-ac2940 musique-test-c1of4-d9724c
```

One retriever only (this is what the extended jobs do):

```bash
RETRIEVERS=e5 GPU_MEM=0.86 EXTRA_ARGS="--max-num-batched-tokens 2048" ER_DEVICE=cpu bash scripts/run_chunk.sh hotpotqa-test-c1of4-ac2940
```

Progress, then the table:

```bash
uv run python scripts/chunk_status.py
```

```bash
uv run python scripts/aggregate_chunks.py
```

**Output.** `results/chunks/<chunk>/<retriever>_subquery.jsonl` per chunk; after merging,
`results/aggregated/<dataset>_test_<retriever>_subquery.{jsonl.gz,metrics.json}` and `results/aggregated/TABLE1a.md`.
About 6 s per question with 8 in flight.

**Reading it.** One row per retriever: EM, F1, gold recall, full coverage, the lucky share of correct answers,
turns. The `n / expected` column must read 2,000; fewer means a chunk is unfinished. The table also prints which
machines contributed and how well they agree on the 50-question overlap slices.

The same procedure gives the **train** trajectories that every later experiment learns from (chunks named
`<dataset>-train-...`, E5 only, 5,000 questions per dataset). They are in git already as
`results/aggregated/<dataset>_train_e5_subquery.jsonl.gz`.

### 12c. Table 2 (E1): how many answers are lucky, and does attention see the difference?

**Question (go / no-go for RQ1 and RQ3).** What share of correct trajectories is lucky? Does the agent's attention
on a passage after reading it separate gold from non-gold passages?

```bash
bash scripts/experiments/e1_attention.sh
```

A 50-trajectory trial first: `LIMIT=50 bash scripts/experiments/e1_attention.sh`. Then the check whether
attention adds anything to the retriever's own rank:

```bash
for d in hotpotqa musique; do uv run python -m earned_retrieval.attention.rank_combo --dataset $d; done
```

**Output.** `results/ours/attention/<dataset>_train_e5.attn.jsonl` (per-passage attention, large, resumable),
`e1_<dataset>_e5.json` (label mix and AUCs), `rank_combo_<dataset>_e5.json`. About an hour per dataset; the agent
is loaded in-process, so no server may be running (`pkill -f "vllm serve"`).

**Reading it.** The label mix: 9.7 % of HotpotQA and 7.9 % of MuSiQue train trajectories are lucky, which is
16.5 % and 27.1 % of the correct ones. Then the AUC of attention for gold against non-gold passages, and what it
adds on top of the retriever's rank (about nothing on HotpotQA, about half a point on MuSiQue).

### 12d. RQ1 and Table 1b (E2): does filtering by evidence beat filtering by answer?

**Question.** Train the retriever only on trajectories that were correct *and* fully supported (C2) instead of
all correct ones (C1): is the retriever better?

**Conditions.**

| name | training trajectories and labels |
|---|---|
| C1 | every correct trajectory; positives = the passages shown at each step |
| C1 size-matched | C1 cut down to the size of C2, so that a difference is not just less data |
| C2 | correct and full gold coverage (faithful) only |
| C3 | all correct ones, lucky ones weighted down (weight α chosen on development questions) |
| C4 | C2, with some negatives taken from passages of lucky trajectories |
| G1 | the gold passages themselves as positives: the ceiling |

**Commands.** The adapter is a rank-16 residual on the query embedding; the passage index stays frozen.

```bash
SMOKE=1 bash scripts/experiments/e2_adapter.sh
```

```bash
bash scripts/experiments/e2_adapter.sh
```

One dataset, chosen conditions and seeds, without saving the adapters:

```bash
uv run python -m earned_retrieval.adapter.train --dataset musique --inputs q --conds C1 C1-size-matched C2 G1 --seeds 0 1 2 --no-save --out-root results/ours/xr/my_e2
```

**Output.** `results/ours/e2/e2_<dataset>.json`, `results/ours/e2/TABLE1b_<dataset>.md`, adapters at
`results/ours/e2/<dataset>/<input>/<condition>_seed<k>.pt`. About 2 s per condition after a few minutes of setup.

**Reading it.** Each row is Recall@3 on the held-out test states and its difference to the frozen retriever. The
row that answers RQ1 is the contrast `C2 − C1` (and `C2 − C1-size-matched`) at the bottom. In our runs it is
within about half a point of zero on both datasets, while G1 shows that better labels could help.

**Extended checks of the same question** (summary sections 2, 3, 3b, 11, 15): jobs 02, 32, 03, 04b, 11, 11b, 33,
35, 40, 37, 30b. Single-condition examples:

```bash
uv run python -m earned_retrieval.adapter.train --dataset musique --inputs q --conds C1 C2 --rank 256 --no-save --out-root results/ours/xr/e2/rank256
```

```bash
uv run python -m earned_retrieval.adapter.finetune --dataset musique --tower query --seeds 0 1
```

```bash
uv run python -m earned_retrieval.adapter.finetune --dataset musique --tower both --batch 8 --abort-slower-than 4 --seeds 0
```

The first changes the adapter rank, the second fine-tunes all encoder weights with the index frozen (15 minutes
for both datasets), the third also trains the passage side and re-encodes the corpus (hours per seed). Fine-tuning
output: `results/ours/xr/ft/<tag>/ft_<dataset>.json`.

**RQ1 live (E4, Table 1a-E4).** Does a replay difference reach the answers?

```bash
bash scripts/experiments/e4_live.sh
```

```bash
uv run python scripts/aggregate_chunks.py > /dev/null && uv run python scripts/compare_live.py
```

```bash
uv run python scripts/compare_live.py --baseline e5_subquery_adapter-C1_seed0 --runs e5_subquery_adapter-C2_seed0 e5_subquery_adapter-G1_seed0 --out results/aggregated/TABLE_E4_vsC1.md
```

`CONFIGS`, `DATASETS` and `CHUNK_FILTER` in front of `e4_live.sh` narrow the run. The second command writes
`results/aggregated/TABLE_E4.md` (every run against the E5 baseline); the third compares C2 and G1 with C1
directly. 5 to 8 hours. More live seeds: job 30.

### 12e. RQ2 and Table 1c (E3): does history in the retriever's input help?

**Question.** The retriever normally sees only the sub-query. Does adding the question, the agent's reasoning or
attention-selected sentences from earlier turns retrieve more of the gold passages still missing?

**Inputs.**

| name | retriever input |
|---|---|
| B0 | sub-query only (how the trajectories were collected) |
| B1 | question + sub-query |
| B2 | B1 + the agent's current reasoning |
| B3 | B1 + the most recent history sentences |
| B4 | B1 + random history sentences (control) |
| B5 | B1 + attention-selected keywords |
| B6 | B1 + attention-selected sentences (the proposed input) |
| B2q to B6q | the same history added to the sub-query without the question |
| B7, B7q | extended: the earlier sub-queries of the trajectory (`--prev-queries`) |

History is limited to 64 tokens; only whole units are added.

**Commands.** Step 1 computes which history words the agent attended to when it wrote each sub-query; step 2
replays. The script does both:

```bash
bash scripts/experiments/e3_history.sh
```

Replay alone, once the attention files exist (they are in git for HotpotQA and MuSiQue):

```bash
uv run python -m earned_retrieval.history.replay --dataset hotpotqa
```

```bash
uv run python -m earned_retrieval.history.replay --dataset hotpotqa --limit 50
```

**Output.** `results/ours/e3/e3_<dataset>.json`, `results/ours/e3/TABLE1c_<dataset>.md`. 15 to 20 minutes per
dataset with the attention step, about a minute for the replay alone.

**Reading it.** The primary column is NewGoldRecall@3 and the primary contrast is `B6 − B2`. In our runs B6 ties
B2; the choice between B0 and B1 moves the numbers far more, and in opposite directions on the two datasets.

**Extended checks** (summary sections 4, 14, 16): jobs 04, 05, 31, 30d, 30e, 38. Single examples; each writes to
`results/ours/xr/e3_<tag>/`:

```bash
uv run python -m earned_retrieval.history.replay --dataset musique --budget 256 --tag budget256
```

```bash
uv run python -m earned_retrieval.history.replay --dataset musique --retriever bm25 --demote --tag retr_bm25
```

```bash
uv run python -m earned_retrieval.history.replay --dataset musique --prev-queries --tag prevq
```

```bash
uv run er build-index --retriever qwen3-0.6b --corpus union && uv run python -m earned_retrieval.history.replay --dataset musique --retriever qwen3-0.6b --instructed --budget 64 --tag qwen3_b64
```

In order: a larger history budget; another retriever on the same states with read-passage demotion; earlier
sub-queries as history; a modern instruction-following embedder (its index is built first, about 15 minutes for
both corpora). RQ2 live is the `Qq` and `Qq_reasoning` configurations of `e4_live.sh`.

### 12f. RQ3 (rows of Table 1b): do attention weights on the positives help?

**Question.** Inside the C2 trajectories, weight each shown passage by how much the agent attended to it after
reading, instead of weighting all shown passages equally. Is the retriever better?

**Conditions** (all on the same trajectories as C2-matched):

| name | weight of each shown passage |
|---|---|
| C2-matched | uniform: the baseline of this question |
| R3-A-mixed | half uniform, half attention |
| R3-A-full | attention only |
| R3-B | reciprocal rank of the retriever (is attention better than rank?) |
| R3-C | attention weights shuffled (control) |

**Commands.** They are part of `e2_adapter.sh`. Alone:

```bash
uv run python -m earned_retrieval.adapter.train --dataset musique --inputs q --conds C2-matched R3-A-mixed R3-A-full R3-B R3-C --no-save --out-root results/ours/xr/my_rq3
```

With the attention variant that 2Wiki's own development questions chose (all layers, no length normalisation),
ten seeds:

```bash
uv run python -m earned_retrieval.adapter.train --dataset twowiki --inputs q --layer all --eta 0 --conds C2-matched R3-A-mixed R3-A-full R3-B R3-C --seeds 0 1 2 3 4 5 6 7 8 9 --no-save --out-root results/ours/xr/my_rq3_all0
```

**Reading it.** The contrasts are `R3-A-mixed − C2-matched` and `R3-A-full − C2-matched`; `R3-B` and `R3-C` tell
you whether a gain is specific to attention. In our runs nothing separates on HotpotQA and MuSiQue; on 2Wiki the
attention weights gain about 0.4 points in replay over ten seeds, and live over three seeds the gain cannot be
told apart from zero.

**Extended checks** (summary sections 8, 9, 10): jobs 20, 10b, 10c, 32c, 39.

### 12g. RQ4 and Table 3: do the retrievers transfer to another agent?

**Question.** A retriever (or our adapter) fitted to agent A's sub-queries: does it still help under a different
released agent? B1 is the 3B instruct model trained with GRPO, B2 the 3B base model trained with PPO.

```bash
AGENTS=B1 DATASETS=hotpotqa bash scripts/experiments/rq4_policy_shift.sh
```

```bash
bash scripts/experiments/rq4_policy_shift.sh
```

```bash
uv run python scripts/aggregate_chunks.py > /dev/null && for b in B1 B2; do uv run python scripts/compare_live.py --baseline e5_subquery_agent$b --out results/aggregated/TABLE_RQ4_$b.md --runs agentic-r_subquery_agent$b critic-embed_subquery_agent$b e5_subquery_agent${b}_adapter-C2_seed0; done
```

The first is a 40-minute trial, the second the whole pilot (3 to 4 hours; finished parts are skipped; needs
internet once for two 6 GB agents), the third builds the tables.

**Output.** `results/chunks/<chunk>/<retriever>_subquery_agentB<k>[...].jsonl`, `results/aggregated/TABLE_RQ4_B1.md`
and `TABLE_RQ4_B2.md`.

**Reading it.** 500 questions per dataset, so intervals are wide. Compare retrievers under the same agent only,
never with the 2,000-question rows of agent A.

### 12h. Table 4: cost

No script builds it. The inputs: seconds per trajectory are in every `results/aggregated/*.metrics.json`; the
machine, engine, device, workers and commit are in every trajectory record; the attention pass took 0.4 to 0.75 s
per trajectory, the adapter about 2 s per condition, the replay 4 to 5 minutes per dataset on the RTX 3070.

### 12i. Where lucky answers come from (extended only)

**Question.** A lucky answer is correct without the annotated evidence. Does it come from the agent's memory,
from other passages, or from guessing between two options?

| run | what changes | command |
|---|---|---|
| evidence-blocked | the gold passages can never be retrieved | `REPO=$PWD bash extended_research/jobs/21_blockgold.sh` |
| closed-book | every search returns nothing | `REPO=$PWD bash extended_research/jobs/30c_empty_search.sh` |
| 2Wiki, evidence-blocked | the same on 2Wiki | `REPO=$PWD bash extended_research/jobs/32d_twowiki_blockgold.sh` |

**Output.** `results/chunks/<chunk>/e5_subquery_blockgold.jsonl` and `..._emptysearch.jsonl`, merged into
`results/aggregated/<dataset>_test_e5_subquery_{blockgold,emptysearch}.jsonl.gz`. Summary sections 5, 12 and 13.

**Reading it.** Compare EM with the baseline on the same questions: what survives blocking cannot come from the
annotated evidence, and what survives without any search comes from the agent's own weights. On 2Wiki most
surviving answers are of two-option kinds (yes / no, which of two), where a guess is right half the time.

### 12j. From results to the summary and the figures

```bash
uv run python scripts/aggregate_chunks.py > /dev/null
```

```bash
uv run python extended_research/scripts/collect.py
```

```bash
uv run python extended_research/scripts/breakdown.py
```

```bash
uv run python extended_research/scripts/make_figs.py
```

In order: merge chunk results; rebuild `extended_research/results/SUMMARY.md` from every finished job (more than
ten minutes); the per-hop and per-turn breakdown (`extended_research/results/breakdown.md`); the charts in
`extended_research/figs/`. Which summary section belongs to which jobs:

| summary section | jobs |
|---|---|
| 1, 1b live rollouts and live adapter seeds | 01, 05, 30 |
| 2, 3, 3b adapter and fine-tuning ablations | 02, 32, 03, 04b, 11, 11b, 33, 35, 37, 40 |
| 4 retrieval-input ablations | 04, 31 |
| 5, 12 evidence-blocked and closed-book rollouts | 21, 32d, 30c |
| 13 lucky answers read by two model judges | no job: `extended_research/scripts/lucky_sheet.py` builds the sheet; no person checked the labels |
| 6 third dataset | 10 |
| 8, 9, 10 attention heads, attention variants, 2Wiki live | 20, 10b, 10c, 32c, 39 |
| 11 which labels carry the signal | 30b |
| 14, 16 modern embedders, earlier sub-queries | 30d, 30e, 38 |
| 15 equivalence tests for RQ1 | no job of its own: computed in `collect.py` from the adapter seeds, the live seeds and the both-tower seeds |
