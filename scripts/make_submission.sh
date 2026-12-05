#!/usr/bin/env bash
# Assemble submission/: the final report, posters, presentation, a snapshot of the code at the current commit, the result
# tables behind every number, and a README.  Re-run after any change; the folder is rebuilt from scratch.
#   bash scripts/make_submission.sh
# submission/code is a copy of the committed code (git archive HEAD), so commit first.  submission/code and
# submission.zip are not tracked by git (they duplicate the repository).
set -euo pipefail
cd "$(dirname "$0")/.."
S=submission
rm -rf "$S"; mkdir -p "$S"/{report,poster,presentation/slides,code,results,guide}
# ---- report and posters (PDF + the sources that rebuild them)
cp report/final/main.pdf "$S/report/Earned_Not_Lucky_final_report.pdf"
cp report/final/{main.tex,generated.tex,refs.bib,fig_contrasts.pdf,make_tables.py} "$S/report/"
cp report/final/poster.pdf "$S/poster/poster_1page.pdf"
cp report/final/poster_v2.pdf "$S/poster/poster_2pages.pdf"
cp report/final/{poster.tex,poster_v2.tex,make_poster_figs.py} "$S/poster/"; cp -R report/final/poster_figs "$S/poster/"
# ---- presentation: slide sources, speaker notes with the 5-minute timing, and where to export PPTX / PDF
cp -R report/final/deck/. "$S/presentation/slides/"
python3 - "$S" <<'PY'
import json, re, sys, html
from pathlib import Path
S = Path(sys.argv[1]); deck = S / "presentation/slides/project"
idx = json.loads((deck / "deck.json").read_text(encoding="utf-8"))
L = [f"# {idx['title']}: speaker notes", "", "One block per slide, in order. The bracketed times add up to 5:00 for the video.", ""]
for n, sid in enumerate(idx["order"], 1):
    t = (deck / "slides" / f"{sid}.html").read_text(encoding="utf-8")
    title = re.search(r"<h[12][^>]*>(.*?)</h[12]>", t, re.S)
    note = re.search(r"<aside>(.*?)</aside>", t, re.S)
    L += [f"## {n}. {html.unescape(re.sub('<[^>]+>', '', title.group(1))) if title else sid}", "", html.unescape(note.group(1).strip()) if note else "(no notes)", ""]
(S / "presentation/speaker_notes.md").write_text("\n".join(L), encoding="utf-8")
PY
cat > "$S/presentation/README.md" <<'MD'
# Presentation

The deck lives at https://claude.ai/artifact/VpP7xSrR7Vp33a9qC36rSZ (private until its owner shares it from the Share menu).

- **To get a PowerPoint or PDF file:** open the link, then Share › Export. Put the exported file in this folder.
- `speaker_notes.md`: the narration for each slide with a time budget; the times add up to 5:00 for the video.
- `slides/`: the slide sources (one HTML file per slide, `deck.css`, `deck.json`), kept so the deck can be rebuilt.
- Slides whose eyebrow says EMPTY SLIDE / TO ADD are placeholders with instructions; fill or delete them before recording.
MD
# ---- code at the current commit, and the result tables
git archive --format=tar HEAD src scripts configs pyproject.toml uv.lock README.md CLAUDE.md todo docs/TABLES.md docs/EXPERIMENT_PLAN.md docs/IDEAS.md docs/DATA.md docs/GUIDE.md | tar -x -C "$S/code"
git rev-parse HEAD > "$S/code/COMMIT.txt"
cp docs/TABLES.md "$S/results/ALL_TABLES.md"
cp results/aggregated/*.md results/aggregated/TABLE_*.json "$S/results/" 2>/dev/null || true
mkdir -p "$S/results/metrics" && cp results/aggregated/*.metrics.json "$S/results/metrics/"
mkdir -p "$S/results/e1_e2_e3" && cp results/ours/attention/e1_*_e5.json results/ours/attention/rank_combo_*_e5.json results/ours/e2/e2_*.json results/ours/e2/TABLE1b_*.md results/ours/e3/e3_*.json results/ours/e3/TABLE1c_*.md "$S/results/e1_e2_e3/"
cp report/final/REPORT_GUIDE.md "$S/guide/"
commit=$(git rev-parse --short HEAD)
cat > "$S/README.md" <<MD
# Earned, Not Lucky: final submission (CS 646, Fall 2026)

Srishti Singh, Srijan Kumar Dubey, Tanush Mohindra, Vaibhav Kumar, Yuan-Jhe Yin. Built from commit \`$commit\` on $(date +%Y-%m-%d).
Repository: https://github.com/srishti-singh-codes/IR_Project

| folder | contents |
|---|---|
| \`report/\` | \`Earned_Not_Lucky_final_report.pdf\` (ACM sigconf) and the sources that rebuild it; every number comes from \`generated.tex\`, written by \`make_tables.py\` from the result files |
| \`poster/\` | \`poster_2pages.pdf\` (with charts) and \`poster_1page.pdf\`, with sources and the generated charts |
| \`presentation/\` | link to the deck, speaker notes timed for the 5-minute video, slide sources |
| \`code/\` | the code at commit \`$commit\`: package \`src/earned_retrieval\`, experiment scripts \`scripts/experiments/\`, \`README.md\` (how to install and run) |
| \`results/\` | every table (\`ALL_TABLES.md\`), per-run metrics, and the result files of E1-E4 and the policy-shift pilot |
| \`guide/\` | \`REPORT_GUIDE.md\`: each report section explained, where code and results live, how to read the result files |

## How to run the experiments

See \`code/README.md\` for installation. One script per experiment, each resumable:

\`\`\`bash
bash scripts/experiments/e1_attention.sh      # premises: lucky share, attention AUC
bash scripts/experiments/e2_adapter.sh        # RQ1 and RQ3: adapter conditions (Table 2)
bash scripts/experiments/e3_history.sh        # RQ2: retriever-input conditions (Table 3)
bash scripts/experiments/e4_live.sh           # live rollouts (Table 4)
bash scripts/experiments/rq4_policy_shift.sh  # other agents (Table 5)
\`\`\`

Data and indexes are not in this folder (2.4 GB); \`code/README.md\` says how to build or download them.

## Before submitting, check

- The member-contributions paragraph of the report still holds the planned roles from Milestone 1 (marked in red).
- The repository must be public.
- The deck has placeholder slides (see \`presentation/README.md\`).

Work done after this submission (ablations, a third dataset, larger models) is on the \`extended-research\` branch, folder \`extended_research/\`.
MD
(cd "$S/.." && rm -f submission.zip && zip -qr submission.zip "$S" -x "*.DS_Store")
du -sh "$S" submission.zip | sed 's/^/[submission] /'; find "$S" -maxdepth 2 | sort | head -40
