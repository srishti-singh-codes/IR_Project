"""Emit the Milestone-1 LaTeX rows of Table 1a from results/aggregated/*.metrics.json (never typed by hand).

    uv run python scripts/table1a_tex.py            # writes report/milestone1/table1a.tex and prints it

Reads the per-cell metrics written by scripts/aggregate_chunks.py (n, EM, F1, Rec, Full, Uns, turns, lucky share,
95 % half-widths, s/q per machine) and the agreement block of results/aggregated/TABLE1a.md, and writes two LaTeX
fragments: the Table 1a body (\\input in main.tex) and a macro file with the numbers the prose quotes
(\\ERem{hotpotqa}{e5} etc.), so the text and the table can never disagree with the JSON.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "results" / "aggregated"
OUT = ROOT / "report" / "milestone1"

RETRIEVERS = [("bm25", "BM25"), ("e5", "E5-base-v2"), ("agentic-r", "Agentic-R\\_e5 (released)"),
              ("critic-embed", "Critic-Embed (released)")]
DATASETS = [("hotpotqa", "HotpotQA"), ("musique", "MuSiQue")]
MAC, LAPTOP = "Srishtis-MacBook-Pro.local", "tanush-laptop-rtx3070-wsl2"
SHORT = {"hotpotqa": "hp", "musique": "mq", "bm25": "bm", "e5": "e", "agentic-r": "ar", "critic-embed": "ce"}


def load(ds, ret):
    p = AGG / f"{ds}_test_{ret}_subquery.metrics.json"
    if not p.exists():
        sys.exit(f"missing {p}; run scripts/aggregate_chunks.py first")
    return json.loads(p.read_text(encoding="utf-8"))


def pct(x):
    return f"{100 * x:.1f}"


def main():
    cells = {(ds, ret): load(ds, ret) for ds, _ in DATASETS for ret, _ in RETRIEVERS}
    rows, macros = [], []
    for ds, ds_label in DATASETS:
        if rows:
            rows.append("\\addlinespace")
        rows.append(f"\\textit{{{ds_label}}} \\\\")  # a one-cell row: \\multicolumn is not allowed after \\input
        # best value per column within the dataset block (higher is better except Uns and Lucky), set in bold
        hi = {k: max(cells[(ds, r)][k] for r, _ in RETRIEVERS) for k in ("EM", "F1", "Rec", "Full")}
        lo = {k: min(cells[(ds, r)][k] for r, _ in RETRIEVERS) for k in ("Uns", "lucky_share_of_correct")}
        bold = lambda txt, on: f"\\textbf{{{txt}}}" if on else txt  # noqa: E731
        for ret, label in RETRIEVERS:
            m = cells[(ds, ret)]
            parts = [label, f"{m['n']:,}",
                     bold(f"{pct(m['EM'])}\\,$\\pm$\\,{pct(m['EM_ci95'])}", m["EM"] == hi["EM"]),
                     bold(pct(m["F1"]), m["F1"] == hi["F1"]),
                     bold(f"{pct(m['Rec'])}\\,$\\pm$\\,{pct(m['Rec_ci95'])}", m["Rec"] == hi["Rec"]),
                     bold(pct(m["Full"]), m["Full"] == hi["Full"]),
                     bold(pct(m["Uns"]), m["Uns"] == lo["Uns"]),
                     bold(pct(m["lucky_share_of_correct"]), m["lucky_share_of_correct"] == lo["lucky_share_of_correct"]),
                     f"{m['turns']:.2f}"]
            rows.append(" & ".join(parts) + " \\\\")
            key = SHORT[ds] + SHORT[ret]  # TeX macro names cannot contain digits
            for name, val in [("n", f"{m['n']:,}"), ("em", pct(m["EM"])), ("emci", pct(m["EM_ci95"])),
                              ("f", pct(m["F1"])), ("rec", pct(m["Rec"])), ("recci", pct(m["Rec_ci95"])),
                              ("full", pct(m["Full"])), ("uns", pct(m["Uns"])),
                              ("lucky", pct(m["lucky_share_of_correct"])), ("turns", f"{m['turns']:.2f}"),
                              ("missing", str(m["missing"]))]:
                macros.append(f"\\expandafter\\newcommand\\csname ER{name}{key}\\endcsname{{{val}}}")
            for mach, short in [(MAC, "mac"), (LAPTOP, "laptop")]:
                spq = m["secs_per_trajectory"].get(mach)
                macros.append(f"\\expandafter\\newcommand\\csname ERspq{short}{key}\\endcsname{{{spq if spq is not None else '--'}}}")
    # the whole tabular is generated: \\input inside an alignment breaks \\multicolumn / \\bottomrule scanning
    body = ("\\begin{tabular}{lrrrrrrrr}\n\\toprule\n"
            "Retriever & $n$ & EM & F1 & Rec. & Full & Uns.$\\downarrow$ & Lucky$\\downarrow$ & Turns \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    (OUT / "table1a.tex").write_text(body, encoding="utf-8")

    # totals and agreement block (from TABLE1a.md, written by aggregate_chunks.py)
    total_n = sum(m["n"] for m in cells.values())
    expected = sum(m["expected"] for m in cells.values())
    macros.append(f"\\newcommand{{\\ERtotaltraj}}{{{total_n:,}}}")
    macros.append(f"\\newcommand{{\\ERexpectedtraj}}{{{expected:,}}}")
    nmin = min(m["n"] for m in cells.values())
    nmax = max(m["n"] for m in cells.values())
    macros.append(f"\\newcommand{{\\ERnmin}}{{{nmin:,}}}")
    macros.append(f"\\newcommand{{\\ERnmax}}{{{nmax:,}}}")
    md = (AGG / "TABLE1a.md").read_text(encoding="utf-8")
    agree = re.findall(r"^\| (hotpotqa|musique) \| (\S+?)_subquery \| [^|]+ \| (\d+) \| ([^|]+) \| ([^|]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$",
                       md, flags=re.M)
    ems = [float(a[5]) for a in agree]
    recs = [float(a[6]) for a in agree]
    if agree:
        macros.append(f"\\newcommand{{\\ERagreecells}}{{{len(agree)}}}")
        macros.append(f"\\newcommand{{\\ERagreeemlo}}{{{pct(min(ems)).rstrip('0').rstrip('.')}}}")
        macros.append(f"\\newcommand{{\\ERagreeemhi}}{{{pct(max(ems)).rstrip('0').rstrip('.')}}}")
        macros.append(f"\\newcommand{{\\ERagreereclo}}{{{pct(min(recs)).rstrip('0').rstrip('.')}}}")
        macros.append(f"\\newcommand{{\\ERagreerechi}}{{{pct(max(recs)).rstrip('0').rstrip('.')}}}")
        # largest per-machine mean difference in EM and recall points over the overlap cells
        dem = max(abs(float(x) - float(y)) for a in agree for x, y in [a[3].split(" / ")[:2]])
        drec = max(abs(float(x) - float(y)) for a in agree for x, y in [a[4].split(" / ")[:2]])
        macros.append(f"\\newcommand{{\\ERagreemaxdem}}{{{100 * dem:.0f}}}")
        macros.append(f"\\newcommand{{\\ERagreemaxdrec}}{{{100 * drec:.1f}}}")
    audit = ROOT / "results" / "bench" / "audit_v2_all.txt"
    if audit.exists():
        s = re.search(r"SUMMARY: (\d+) pass, (\d+) warn, (\d+) fail over (\d+) file", audit.read_text(encoding="utf-8"))
        if s:
            for name, val in zip(["pass", "warn", "fail", "files"], s.groups()):
                macros.append(f"\\newcommand{{\\ERaudit{name}}}{{{val}}}")
    agree_rows = []
    for ds, ret, n, em_pm, rec_pm, ema, reca, _ in agree:
        agree_rows.append(f"{dict(DATASETS)[ds]} & {dict(RETRIEVERS)[ret]} & {em_pm.strip()} & {rec_pm.strip()} & "
                          f"{pct(float(ema)).rstrip('0').rstrip('.')} & {pct(float(reca)).rstrip('0').rstrip('.')} \\\\")
    (OUT / "agreement.tex").write_text("\n".join(agree_rows) + "\n", encoding="utf-8")
    (OUT / "numbers.tex").write_text("% generated by scripts/table1a_tex.py from results/aggregated/*.metrics.json\n"
                                     + "\n".join(macros) + "\n", encoding="utf-8")
    # Overleaf-ready Sections 4–5: the template with every \\ER macro replaced by its value and the tabular inlined
    tpl = OUT / "overleaf_sections_4_5.tex.in"
    if tpl.exists():
        values = {}
        for mline in macros:
            mm = re.match(r"\\(?:expandafter\\newcommand\\csname (\w+)\\endcsname|newcommand\{\\(\w+)\})\{(.*)\}$", mline)
            if mm:
                values[mm.group(1) or mm.group(2)] = mm.group(3)
        text = tpl.read_text(encoding="utf-8").replace("%%TABLE1A%%", body.rstrip("\n"))
        for name in sorted(values, key=len, reverse=True):  # longest first so \ERemci is not eaten by \ERem
            text = re.sub(r"\\" + name + r"\{\}|\\" + name + r"(?![A-Za-z])", values[name].replace("\\", "\\\\"), text)
        text = "%% GENERATED by scripts/table1a_tex.py from overleaf_sections_4_5.tex.in; paste into the Overleaf main.tex.\n" + text
        (OUT / "overleaf_sections_4_5.tex").write_text(text, encoding="utf-8")
        left = sorted(set(re.findall(r"\\ER[a-z]+", text)))
        print(f"overleaf_sections_4_5.tex written; unexpanded macros: {left or 'none'}")
    print(body)
    print("\n".join(agree_rows))
    # docs/TABLES.md rows (Table 1a template columns), pasted into the dated block there
    print("\n--- docs/TABLES.md rows ---")
    for ret, label in RETRIEVERS:
        cells_md = [f"{label.replace(chr(92), '')}", {"bm25": "qₜ", "e5": "qₜ", "agentic-r": "Q [SEP] qₜ", "critic-embed": "instruct + qₜ"}[ret]]
        for ds, _ in DATASETS:
            m = cells[(ds, ret)]
            cells_md += [f"{m['n']:,}", f"{m['EM']:.3f} ± {m['EM_ci95']:.3f}", f"{m['F1']:.3f}",
                         f"{m['Rec']:.3f} ± {m['Rec_ci95']:.3f}", f"{m['Full']:.3f}", f"{m['Uns']:.3f}",
                         f"{m['lucky_share_of_correct']:.3f}", f"{m['turns']:.2f}"]
        spq = " / ".join(f"{m['secs_per_trajectory'].get(mach, float('nan')):.0f}" for mach in (MAC, LAPTOP)
                         for m in [cells[("hotpotqa", ret)]])
        cells_md.append(spq)
        print("| " + " | ".join(cells_md) + " |")
    print(f"\n{len(macros)} macros → {OUT / 'numbers.tex'};  n per cell {nmin}–{nmax} of 2,000;  total {total_n}/{expected}")


if __name__ == "__main__":
    main()
