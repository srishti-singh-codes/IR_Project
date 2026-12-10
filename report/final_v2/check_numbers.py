"""Compare every table row of report_base.tex and report_extended.tex with the generated result files.

    uv run python report/final_v2/check_numbers.py

Sources: report/final/generated.tex, results/aggregated/TABLE_E4.json, report/final_v2/live_single_machine.json.
"""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; S = Path(__file__).resolve().parent
num = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")
def norm(t):
    t = t.replace("$-$", "-").replace("\\,", "").replace("$\\beta{=}0.5$", "").replace("$\\beta{=}1$", "")
    return t
def nums(row):
    row = norm(row)
    cells = row.split("&")[1:]                      # drop the label
    return [x for c in cells for x in num.findall(c)]
def rows_between(text, start, end="\\bottomrule"):
    i = text.index(start); j = text.index(end, i)
    return [l for l in text[i:j].split("\n") if "&" in l and "\\\\" in l and "multicolumn" not in l]
gen = (ROOT / "report/final/generated.tex").read_text(encoding="utf-8")
def macro_rows(name):
    i = gen.index("\\newcommand{\\" + name + "}{%"); j = gen.index("\\\\}", i)
    return [l for l in gen[i:j + 2].split("\n")[1:] if "&" in l]
bad = 0
def cmp(tag, mine, ref):
    global bad
    if len(mine) != len(ref):
        print(f"!! {tag}: {len(mine)} rows vs {len(ref)} in source"); bad += 1
    for a, b in zip(mine, ref):
        if nums(a) != nums(b):
            print(f"!! {tag}\n   mine: {nums(a)}\n   src : {nums(b)}"); bad += 1
    print(f"ok {tag}: {min(len(mine), len(ref))} rows compared")

base = (ROOT / "report/final_v2/report_base.tex").read_text(encoding="utf-8")
ext = (ROOT / "report/final_v2/report_extended.tex").read_text(encoding="utf-8")
ad = [r for r in rows_between(base, "Frozen E5, no adapter")]
cmp("base adapter table", ad, macro_rows("tabAdapterRows"))
# the extended report shows the main-setting adapter results as Recall@3 only (lower right panel of its wide table)
r3 = lambda rows: ["x & " + " & ".join((n[0], n[len(n) // 2])) + " \\\\" for n in map(nums, rows)]
cmp("ext  adapter panel (Recall@3)", rows_between(ext, "Frozen E5, no adapter"), r3(macro_rows("tabAdapterRows")))
cmp("base history table", rows_between(base, "B0: sub-query $q_t$ & 69.7"), macro_rows("tabHistoryRows"))
# base live rows: E5 block from generated.tex (it has no Lucky column), frozen retrievers from TABLE_E4.json
live = rows_between(base, "BM25 & 43.6")
strip_lucky = lambda r: "&".join(r.split("&")[:5] + r.split("&")[6:10])
cmp("base live table (E5 block)", [strip_lucky(r) for r in live[4:]], macro_rows("tabLiveRows")[1:])
e4 = json.loads((ROOT / "results/aggregated/TABLE_E4.json").read_text(encoding="utf-8"))
p = lambda x: f"{100 * x:.1f}"
d = lambda v: [f"{100 * v['value']:+.1f}", f"{100 * v['ci95'][0]:+.1f}", f"{100 * v['ci95'][1]:+.1f}"]
def live_ref(j, run, ref=False):
    out = []
    for x in ("hotpotqa", "musique"):
        r = j[f"{x}/{run}"]; m = r["mean"]; dv = r["diff_vs_baseline"]
        out += [p(m["em"])] + ([] if ref else d(dv["em"])) + [p(m["rec"])] + ([] if ref else d(dv["rec"])) + [p(r["lucky_over_correct"])]
    return out
def cmp_live(tag, rows, j, runs, refrun):
    global bad
    for r, run in zip(rows, runs):
        a = [x if x[0] in "+-" else x for x in nums(r)]
        b = live_ref(j, run, run == refrun)
        a2 = [x.lstrip("+") for x in a]; b2 = [x.lstrip("+") for x in b]
        if a2 != b2:
            print(f"!! {tag} {run}\n   mine: {a}\n   src : {b}"); bad += 1
    print(f"ok {tag}: {len(runs)} rows compared")
runs = ["bm25_subquery", "e5_subquery", "agentic-r_subquery", "critic-embed_subquery", "e5_Qq", "e5_Qq_reasoning",
        "e5_subquery_adapter-C1_seed0", "e5_subquery_adapter-C2_seed0", "e5_subquery_adapter-G1_seed0"]
cmp_live("base live table vs TABLE_E4.json", live, e4, runs, "e5_subquery")
lj = json.loads((S / "live_single_machine.json").read_text(encoding="utf-8"))
xl = rows_between(ext, "BM25 & 43.6")
cmp_live("ext  live table, upper block vs TABLE_E4.json", xl[:4], e4, runs[:4], "e5_subquery")
cmp_live("ext  live table, lower block vs single-machine JSON", xl[4:], lj, ["e5_subquery_laptop"] + runs[4:8], "e5_subquery_laptop")   # the G1 row is in the base report only
print("mismatches:", bad)
