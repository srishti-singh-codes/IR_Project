# Leftover to-dos and how to run them without help

Written 5 Dec 2026. Everything here is run from the Mac, from the repository folder
(`/Users/srishtisingh/Github/IR_Project`). The heavy work happens on the Windows laptop (RTX 3070); the Mac only
starts jobs, copies results back and builds tables.

## The two scripts every to-do uses

| script | what it does |
|---|---|
| `bash todo/laptop.sh connect` | Opens the connection to the laptop once and keeps it open. Calling it again does nothing if it is already open. Every to-do script calls it for you. |
| `bash todo/pull_results.sh` | Copies everything the laptop has produced back to this Mac and refreshes `to_export/`. Safe to run at any time and as often as you like. |

Other `laptop.sh` commands: `status` (what is running, GPU, last log lines), `sync` (laptop code := `origin/main`),
`log <job>`, `wait <job>`, `stop <job>`, `disconnect`.

**Three rules.**
1. **Push before you sync.** The laptop takes its code from GitHub. If you changed code on the Mac:
   `git add -A src scripts todo docs && git commit -m "..." && git push origin main`. `sync` refuses otherwise.
2. **One GPU job at a time.** `bash todo/laptop.sh status` shows whether something is running.
3. **Keep the Mac awake, plugged in and online while a job runs.** The laptop's Linux side shuts down when the Mac's
   connection drops, and the job dies with it. Nothing is lost: run the same to-do script again and it continues where
   it stopped.

## Where things stand

| experiment | state | where |
|---|---|---|
| Tables 0, 1a (released retrievers), 2 (E1) | done | `docs/TABLES.md` |
| E2, Table 1b (adapter conditions, RQ1 + RQ3) | done | `results/ours/e2/`, `docs/TABLES.md` |
| E3, Table 1c (history conditions, RQ2) | done | `results/ours/e3/`, `docs/TABLES.md` |
| Rank + attention test (to-do 3) | run once on 5 Dec, results on the laptop, not yet in the docs | see to-do 3 |
| E4 live rollouts | **running** since 5 Dec 00:45 | to-do 1 |
| RQ4 policy shift, Table 3 | not started, script never run | to-do 4 |
| Table 4 (cost), final report | not started | to-do 5 |

The short story so far, for the report: lucky answers exist (E1), attention does separate gold from non-gold (E1), but
in replay neither evidence filtering (C2 vs C1), nor attention weighting (RQ3), nor attention-selected history (B6 vs
B2) beats its matched baseline; the retriever's input format (question + sub-query or sub-query alone) moves the
numbers far more. `docs/IDEAS.md` (3 Dec and 5 Dec entries) has the details and the problems found in the team drafts.

---

## To-do 1. Finish the E4 live rollouts (5–8 hours of laptop time)

What: the frozen agent answers the 2,000 test questions per dataset again under five retriever settings: question +
sub-query (`Qq`), that plus the current reasoning (`Qq_reasoning`), and the C2, G1 and C1 adapters.

```bash
bash todo/01_finish_e4_live.sh
```

- It says "already running" (and shows progress), starts it, or resumes it. It is finished when the log shows
  `E4 queue done`.
- Check progress any time: `bash todo/laptop.sh status`.
- Then get the results and build the table:

```bash
bash todo/pull_results.sh
bash todo/02_e4_tables.sh
```

## To-do 2. Put the E4 numbers into the tables (10 minutes, on the Mac)

`02_e4_tables.sh` writes `results/aggregated/TABLE_E4.md`: one row per run with EM, F1, Rec., Full and the paired
difference to the E5 baseline with a 95 % interval.

- Copy the rows into `docs/TABLES.md`, Table 1a ("Ours" rows). Run names: `e5_Qq`, `e5_Qq_reasoning`,
  `e5_subquery_adapter-C2_seed0`, `..._adapter-G1_seed0`, `..._adapter-C1_seed0`.
- A run must show 2,000 questions. Fewer means the queue was interrupted: run to-do 1 again.
- How to read it: an interval that includes 0 is "no measurable change". The baseline rows were produced partly on the
  Mac and partly on the laptop; the same agent on two machines disagrees on about one question in six, so small
  differences (under about 2 EM points) are not evidence.

## To-do 3. Rank + attention test (done once; rerun takes a minute)

Question: does post-read attention add anything to the retriever's own rank for telling gold from non-gold passages?

```bash
bash todo/03_rank_plus_attention.sh
```

Result of the 5 Dec run (within-step AUC, held-out train questions): HotpotQA rank 0.874, rank + attention 0.876,
difference +0.002 [−0.004, +0.007]; MuSiQue rank 0.835, rank + attention 0.840, difference +0.006 [+0.003, +0.008].
So attention adds nothing measurable on HotpotQA and about half a point on MuSiQue. Still to do: add these two lines to
Table 2 in `docs/TABLES.md` (the files are `results/ours/attention/rank_combo_<dataset>_e5.json` after a pull).

## To-do 4. RQ4 policy-shift pilot (3–4 hours of laptop time; never run before)

What: two other released agents (B1 = GRPO-trained, B2 = base-model PPO) answer 500 test questions per dataset with
E5, Agentic-R, Critic-Embed and E5 + our C2 adapter.

```bash
AGENTS=B1 DATASETS=hotpotqa bash todo/04_rq4_policy_shift.sh     # first: a 40-minute trial
bash todo/04_rq4_policy_shift.sh                                 # then everything (finished parts are skipped)
bash todo/pull_results.sh && bash todo/02_e4_tables.sh
```

- Only after to-do 1 has finished. The laptop needs internet: it downloads two 6 GB models the first time.
- This script has only been syntax-checked. If the trial fails, read `bash todo/laptop.sh log rq4 60`. The most likely
  causes: the model download (no internet on the laptop), or the base-model agent B2 behaving differently from the
  instruct agents; in that case run `AGENTS=B1` only and say so in the report.
- The runs appear in `TABLE_E4.md` with `agentB1` / `agentB2` in their names and 500 questions each. Compare them with
  each other (E5 vs the others under the same agent), not with the 2,000-question rows. They go into Table 3.

## To-do 5. Things no script does

- **Upload.** After every pull, upload what `to_export/UPLOAD.md` lists to Drive and empty `to_export/`.
- **Commit results.** `git add -A results/aggregated results/ours docs todo && git commit -m "E4 results" && git push origin main`
  (`results/chunks/` and `results/machines/` are deliberately not in git).
- **Table 4 (cost).** Seconds per trajectory are in each `results/aggregated/*.metrics.json`; E2 took about 2 s per
  condition, the attention passes 0.4–0.75 s per trajectory, E3's replay 4–5 minutes per dataset.
- **`docs/RQ1.md`** still describes the design from before 3 Dec; Table 1b's caption in `docs/TABLES.md` is the
  current description.
- **Final report.** The requirements PDF is not in the repository.
- Optional rows that were planned and never run: a plain stella-400M row (Critic-Embed's base), the reranker row.

---

## Troubleshooting

| what you see | what to do |
|---|---|
| `CANNOT CONNECT` | The laptop must be on, awake and online. Away from the home wifi, Tailscale must say Connected on both machines. Test: `ssh -i ~/.ssh/fta_winlaptop -o IdentitiesOnly=yes srishti@10.0.0.253 "wsl -l -v"` should list `Ubuntu-24.04`. |
| It worked last week and now times out away from home | `~/.ssh/config` has a Tailscale rule for `10.0.0.253` with a note to remove it after 15 Dec. Keep that block if you still work away from home. |
| A job stopped half way | The Mac slept or lost the network. Run the same to-do script again; it resumes. |
| `sync` says the Mac has code that is not on origin/main | Commit and push (rule 1), then run the script again. |
| `sync` says a job is running | Wait for it, or `bash todo/laptop.sh stop <job>` if you really want to stop it. |
| "server did not come up" in a log | The agent server did not start within 15 minutes. Usually GPU memory is still held by a dead server: `bash todo/laptop.sh exec "pkill -f 'vllm serve'; nvidia-smi"`, then start the to-do again. |
| Linux commands on the laptop give I/O errors | WSL crashed (this happened once when drive C: filled up). On the laptop, in a Windows prompt: `wsl --shutdown`, then connect again. |
| The laptop's `wsl -l -v` does not list `Ubuntu-24.04` | You are logged in as the wrong Windows user. The project lives in the `srishti` account's Linux install, at `/root/IR_Project`. |

## Facts worth knowing

- Laptop login: Windows user `srishti` at `10.0.0.253`, key `~/.ssh/fta_winlaptop` (no password). Linux distro
  `Ubuntu-24.04`, project at `/root/IR_Project`. The other Windows user (`asus`) holds a different course's project.
- To look around by hand: `ssh -i ~/.ssh/fta_winlaptop -o IdentitiesOnly=yes -t srishti@10.0.0.253 "wsl -d Ubuntu-24.04 -u root"`,
  then `cd /root/IR_Project`. Type `exit` to leave.
- Logs on the laptop: `logs/job_<name>.log` (jobs started by these scripts), `logs/e4_live.log`, `logs/rq4.log`,
  `logs/chunk_<chunk>.log`, `logs/vllm_cuda_server.log`. `pull_results.sh` copies them to `logs/` on the Mac.
- One experiment = one script in `scripts/experiments/`: `e2_adapter.sh`, `e3_history.sh`, `e4_live.sh`,
  `rq4_policy_shift.sh`. Each has a comment block at the top saying what it needs and writes. To rerun one on the
  laptop: `bash todo/laptop.sh run <name> "bash scripts/experiments/<script>.sh"`, then `bash todo/laptop.sh wait <name>`.
- Nothing in `todo/` runs experiments on the Mac; the Mac only aggregates and builds tables.
