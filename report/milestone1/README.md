# Milestone 1 report: what is here and how to work on it

## The files

- `main.tex` is the report. Edit this file to change the words.
- `main.pdf` is the finished report. Open this to read it.
- `refs.bib` is the reference list.
- `table1a.tex`, `numbers.tex`, `agreement.tex` are **generated**. Do not edit them. They hold the baseline
  table and the numbers the text quotes, copied automatically from the results.

## To change the words

1. Edit `main.tex`.
2. Run `tectonic main.tex` in this folder.
3. Open `main.pdf`.

## To refresh the numbers after new results

Run these from the repo root:

```bash
uv run python scripts/aggregate_chunks.py      # merges results/chunks into results/aggregated
uv run python scripts/table1a_tex.py           # rewrites table1a.tex, numbers.tex, agreement.tex
cd report/milestone1 && tectonic main.tex      # rebuilds main.pdf
```

The text uses macros like `\ERemhpe` so the numbers can never disagree with the results.
Name pattern: `ER` + what + dataset + retriever.

| part | values |
|---|---|
| what | `em`, `f` (F1), `rec`, `full`, `uns`, `lucky`, `turns`, `n`, `emci` / `recci` (half-widths) |
| dataset | `hp` = HotpotQA, `mq` = MuSiQue |
| retriever | `bm` = BM25, `e` = E5, `ar` = Agentic-R, `ce` = Critic-Embed |

So `\ERrecmqbm` is BM25's gold recall on MuSiQue and `\ERluckyhpe` is E5's lucky share on HotpotQA.

## Where the same numbers live outside the report

- `docs/TABLES.md`: Table 1a filled, in markdown, with a short reading and the two-machine agreement table.
- `results/aggregated/TABLE1a.md` and `*.metrics.json`: the raw aggregate output (one JSON per cell).
- `results/bench/audit_v2_all.txt`: the audit (look for the `SUMMARY` line).
- `docs/IDEAS.md`, 30 Oct entry: the story of the run and the decisions.
