"""Charts, the real example trajectory and the real history-selection example for poster_v2.tex.

    uv run --with matplotlib python report/final/make_poster_figs.py     # writes report/final/poster_figs/*
    (cd report/final && tectonic poster_v2.tex)

Everything is read from the result files (same sources as make_tables.py); re-run after new results are pulled.
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "poster_figs"
OUT.mkdir(exist_ok=True)
DS = ("hotpotqa", "musique")
NAME = {"hotpotqa": "HotpotQA", "musique": "MuSiQue"}
NAVY, TEAL, RUST, SAND, GREY, LIGHT = "#14213D", "#1F6F8B", "#C8553D", "#F0B67F", "#8A93A3", "#D9DDE5"
J = lambda p: json.loads((ROOT / p).read_text(encoding="utf-8"))  # noqa: E731
e1 = {d: J(f"results/ours/attention/e1_{d}_e5.json") for d in DS}
rc = {d: J(f"results/ours/attention/rank_combo_{d}_e5.json") for d in DS}
e2 = {d: J(f"results/ours/e2/e2_{d}.json") for d in DS}
e3 = {d: J(f"results/ours/e3/e3_{d}.json") for d in DS}
live_p = ROOT / "results/aggregated/compare_live.json"
live = json.loads(live_p.read_text(encoding="utf-8")) if live_p.exists() else {}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "xtick.color": NAVY, "ytick.color": NAVY, "text.color": NAVY, "axes.labelcolor": NAVY})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def cond(m, name):
    return next(v for k, v in m["conditions"].items() if k.split("(")[0] == name)


# ---- 1. what happens to 5,000 training questions
fig, ax = plt.subplots(figsize=(9, 2.9))
parts = [("EM=1&Rec=1", "correct, full evidence (faithful)", TEAL), ("EM=1&Rec<1", "correct, evidence missing (lucky)", RUST),
         ("EM=0&Rec=1", "wrong, evidence was there", SAND), ("EM=0&Rec<1", "wrong, evidence missing", LIGHT)]
for i, d in enumerate(DS):
    left = 0
    for key, lab, col in parts:
        v = 100 * e1[d]["label_mix"][key]
        ax.barh(1 - i, v, left=left, color=col, edgecolor="white", height=0.62, label=lab if i == 0 else None)
        if v > 6:
            ax.text(left + v / 2, 1 - i, f"{v:.0f}%", ha="center", va="center", fontsize=15, color="white" if col in (TEAL, RUST) else NAVY, weight="bold")
        left += v
ax.set_yticks([1, 0]); ax.set_yticklabels([NAME[d] for d in DS], fontsize=16)
ax.set_xlim(0, 100); ax.set_xlabel("% of 5,000 training trajectories")
ax.legend(ncol=2, frameon=False, fontsize=12.5, loc="upper center", bbox_to_anchor=(0.5, 1.42))
save(fig, "outcomes")

# ---- 2. who can tell gold from non-gold inside one search step
fig, ax = plt.subplots(figsize=(9, 3.6))
series = [("coin flip / shuffled", lambda d: 0.5, LIGHT), ("agent's post-read attention", lambda d: e1[d]["eval"]["chosen"]["within_step_auc"], TEAL),
          ("retriever's own rank", lambda d: rc[d]["within_step_auc"]["rank"]["value"], NAVY),
          ("rank + attention", lambda d: rc[d]["within_step_auc"]["rank+attention"]["value"], RUST)]
w = 0.19
for j, (lab, fn, col) in enumerate(series):
    xs = [i + (j - 1.5) * w for i in range(2)]
    vals = [fn(d) for d in DS]
    ax.bar(xs, vals, width=w * 0.94, color=col, label=lab)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.008, f"{v:.2f}", ha="center", fontsize=13)
ax.set_xticks(range(2)); ax.set_xticklabels([NAME[d] for d in DS], fontsize=16)
ax.set_ylim(0.4, 0.95); ax.set_ylabel("AUC (gold vs non-gold)")
ax.legend(frameon=False, fontsize=12.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.3))
save(fig, "auc")


# ---- 3 / 4. adapter conditions: change against the frozen retriever
def forest(rows, name, highlight):
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.62 * len(rows) + 1.5), sharey=True)
    for ax, d in zip(axes, DS):
        m = e2[d]["modes"]["q"]
        for i, (lab, key) in enumerate(rows):
            x = cond(m, key)["vs_identity"]["r3"]
            col = RUST if key in highlight else TEAL
            y = len(rows) - 1 - i
            ax.errorbar(100 * x["value"], y, xerr=[[100 * (x["value"] - x["ci95"][0])], [100 * (x["ci95"][1] - x["value"])]], fmt="o", ms=9,
                        color=col, capsize=4, lw=2.2)
        ax.axvline(0, color=NAVY, lw=1.2)
        ax.set_title(NAME[d], fontsize=17, weight="bold")
        ax.set_xlabel("change in Recall@3 (points)")
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for l, _ in reversed(rows)], fontsize=14)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.grid(axis="x", color=LIGHT, lw=0.8)
    fig.tight_layout()
    save(fig, name)

forest([("C1  all correct runs", "C1"), ("C1  cut to C2's size", "C1-size-matched"), ("C2  faithful runs only", "C2"),
        ("C3  lucky down-weighted", "C3"), ("C4  lucky-pool negatives", "C4"), ("G1  gold positives (reference)", "G1")], "rq1", {"C2"})
forest([("uniform weights (baseline)", "C2-matched"), ("attention weights, mixed", "R3-A-mixed"), ("attention weights, full", "R3-A-full"),
        ("control: retriever rank", "R3-B"), ("control: shuffled attention", "R3-C")], "rq3", {"R3-A-mixed", "R3-A-full"})

# ---- 5. RQ2: what the retriever is given
rows = [("B0  sub-query", "B0"), ("B1  question + sub-query", "B1"), ("B2  + current reasoning", "B2"), ("B3  + recent sentences", "B3"),
        ("B4  + random sentences", "B4"), ("B5  + attention keywords", "B5"), ("B6  + attention sentences", "B6")]
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
for ax, d in zip(axes, DS):
    for i, (lab, key) in enumerate(rows):
        c = e3[d]["conditions"][key]["ngr3"]
        y = len(rows) - 1 - i
        col = RUST if key == "B6" else (NAVY if key == "B2" else (LIGHT if key == "B4" else TEAL))
        ax.barh(y, 100 * c["value"], color=col, height=0.66,
                xerr=[[100 * (c["value"] - c["ci95"][0])], [100 * (c["ci95"][1] - c["value"])]], error_kw={"ecolor": NAVY, "capsize": 3, "lw": 1.4})
        ax.text(100 * c["ci95"][1] + 0.6, y, f"{100 * c['value']:.1f}", va="center", fontsize=13.5)
    lo = min(e3[d]["conditions"][k]["ngr3"]["value"] for _, k in rows) * 100
    hi = max(e3[d]["conditions"][k]["ngr3"]["ci95"][1] for _, k in rows) * 100
    ax.set_xlim(max(0, lo - 12), hi + 5)
    ax.set_title(NAME[d], fontsize=17, weight="bold"); ax.set_xlabel("NewGoldRecall@3 (%)")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([l for l, _ in reversed(rows)], fontsize=14)
fig.tight_layout()
save(fig, "rq2")

# ---- 6. history helps deeper in the ranking
fig, ax = plt.subplots(figsize=(5.6, 3.5))
keys, labs, cols = ["B1", "B2", "B6"], ["B1", "B2 (+ reasoning)", "B6 (+ attention)"], [LIGHT, NAVY, RUST]
for j, (k, lab, col) in enumerate(zip(keys, labs, cols)):
    xs = [i + (j - 1) * 0.26 for i in range(2)]
    vals = [100 * e3[d]["conditions"][k]["r20"]["value"] for d in DS]
    ax.bar(xs, vals, width=0.24, color=col, label=lab)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.6, f"{v:.0f}", ha="center", fontsize=13)
ax.set_xticks(range(2)); ax.set_xticklabels([NAME[d] for d in DS], fontsize=16)
ax.set_ylim(40, 100); ax.set_ylabel("Recall@20 (%)")
ax.legend(frameon=False, fontsize=11.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2), columnspacing=0.8, handlelength=1.2)
save(fig, "r20")

# ---- 7. the input format: adding the question
fig, ax = plt.subplots(figsize=(5.6, 3.5))
for j, (k, lab, col) in enumerate((("B0", "sub-query alone", TEAL), ("B1", "question + sub-query", SAND))):
    xs = [i + (j - 0.5) * 0.36 for i in range(2)]
    vals = [100 * e3[d]["conditions"][k]["ngr3"]["value"] for d in DS]
    ax.bar(xs, vals, width=0.34, color=col, label=lab)
    for x, v in zip(xs, vals):
        ax.text(x, v + 1, f"{v:.1f}", ha="center", fontsize=14)
ax.set_xticks(range(2)); ax.set_xticklabels([NAME[d] for d in DS], fontsize=16)
ax.set_ylabel("NewGoldRecall@3 (%)"); ax.set_ylim(0, 88)
ax.legend(frameon=False, fontsize=12, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2), columnspacing=0.8, handlelength=1.2)
save(fig, "input")

# ---- 8. the size trap (question + sub-query input, HotpotQA)
fig, ax = plt.subplots(figsize=(5.6, 3.5))
m = e2["hotpotqa"]["modes"]["Qq"]
items = [("C1\nall correct", "C1", TEAL), ("C2\nfaithful", "C2", RUST), ("C1 at\nC2's size", "C1-size-matched", NAVY)]
for i, (lab, k, col) in enumerate(items):
    v = 100 * cond(m, k)["mean"]["r3"]
    ax.bar(i, v, color=col, width=0.6)
    ax.text(i, v + 0.15, f"{v:.1f}", ha="center", fontsize=15, weight="bold")
ax.axhline(100 * m["identity"]["r3"]["value"], color=GREY, ls="--", lw=1.5)
ax.text(2.42, 100 * m["identity"]["r3"]["value"] + 0.12, "frozen E5", ha="right", fontsize=12.5, color=GREY)
ax.set_xticks(range(3)); ax.set_xticklabels([l for l, _, _ in items], fontsize=14)
ax.set_ylim(70, 79.5); ax.set_ylabel("Recall@3 (%), HotpotQA")
save(fig, "sizetrap")

# ---- 9. live rollouts so far
runs = [("e5_subquery", "base"), ("e5_Qq", "Q+q"), ("e5_Qq_reasoning", "Q+q+r"),
        ("e5_subquery_adapter-C1_seed0", "C1"), ("e5_subquery_adapter-C2_seed0", "C2"), ("e5_subquery_adapter-G1_seed0", "G1")]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
for ax, d in zip(axes, DS):
    base = live.get(f"{d}/e5_subquery")
    for i, (run, lab) in enumerate(runs):
        r = live.get(f"{d}/{run}")
        if r is None:
            ax.bar(i, (100 * base["mean"]["em"]) if base else 20, color="white", edgecolor=GREY, hatch="//", width=0.66, lw=1)
            ax.text(i, 3, "pending", rotation=90, ha="center", va="bottom", fontsize=12, color=GREY)
        else:
            v = 100 * r["mean"]["em"]
            ax.bar(i, v, color=NAVY if run == "e5_subquery" else TEAL, width=0.66)
            ax.text(i, v + 0.6, f"{v:.1f}" + ("" if r["n"] >= 2000 else f"\nn={r['n']:,}"), ha="center", fontsize=12.5)
    ax.set_xticks(range(len(runs))); ax.set_xticklabels([l for _, l in runs], fontsize=14)
    ax.set_title(NAME[d], fontsize=17, weight="bold"); ax.set_ylabel("answer exact match (%)")
    ax.set_ylim(0, (100 * base["mean"]["em"] if base else 40) * 1.3)
fig.tight_layout()
save(fig, "live")


# ---- real examples as LaTeX
def tex(s: str) -> str:
    s = s.replace("\\", " ")
    for a, b in (("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}"), ("~", " "), ("^", " ")):
        s = s.replace(a, b)
    return s.encode("ascii", "ignore").decode()


titles = {}
want = set()
recs = []
with gzip.open(ROOT / "results/aggregated/musique_test_e5_subquery.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        turns = [t for t in r["turns"] if t.get("sub_query")]
        shown = {i for t in turns for i in t["retrieved_ids"]}
        ok = r.get("answer") and any(r["answer"].strip().lower() == a.strip().lower() for a in r["answers"])
        if ok and len(turns) == 2 and len(r["gold_ids"]) == 2 and len(shown & set(r["gold_ids"])) == 1 and len(r["question"]) < 85 \
                and all(len(t["sub_query"]) < 70 for t in turns):
            recs.append(r)
recs.sort(key=lambda r: r["qid"])
ex = recs[0] if recs else None
if ex:
    want = {i for t in ex["turns"] for i in t.get("retrieved_ids", [])} | set(ex["gold_ids"])
    with open(ROOT / "downloadable_files/data/union/corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["id"] in want:
                titles[c["id"]] = c["contents"].split("\n")[0].strip('"')
    L = ["% generated by make_poster_figs.py: a real lucky trajectory (MuSiQue test, qid " + tex(ex["qid"]) + ")",
         "\\begin{tabular}{@{}>{\\bfseries\\color{teal}}p{0.17\\linewidth} p{0.79\\linewidth}@{}}", f"Question & {tex(ex['question'])} \\\\[6pt]"]
    for n, t in enumerate([t for t in ex["turns"] if t.get("sub_query")], 1):
        L.append(f"Search {n} & \\textit{{{tex(t['sub_query'])}}} \\\\")
        ps = "; ".join(("\\textcolor{teal}{\\textbf{[gold] " + tex(titles.get(i, i)) + "}}") if i in ex["gold_ids"] else tex(titles.get(i, i)) for i in t["retrieved_ids"])
        L.append(f"Reads & {ps} \\\\[6pt]")
    missing = [titles.get(g, g) for g in ex["gold_ids"] if g not in {i for t in ex["turns"] for i in t.get("retrieved_ids", [])}]
    L += [f"Answer & \\textbf{{{tex(ex['answer'])}}} \\ \\textcolor{{teal}}{{(correct)}} \\\\[6pt]",
          f"\\color{{rust}}Never seen & \\textcolor{{rust}}{{\\textbf{{[gold] {tex('; '.join(missing))}}}}}: a \\textbf{{lucky}} answer \\\\", "\\end{tabular}"]
    (OUT / "example_trajectory.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

# a real state where the attention selection differs from the plain reasoning
best = None
for e in e3["musique"]["examples"] + e3["hotpotqa"]["examples"]:
    parts2, parts6 = e["B2"].split(" [SEP] "), e["B6"].split(" [SEP] ")
    if len(parts2) == 3 and len(parts6) == 3 and parts2[2] != parts6[2] and e["t"] >= 1:
        score = len(parts6[2]) + len(parts2[2])
        if best is None or score < best[0]:
            best = (score, parts2, parts6)
if best:
    _, p2, p6 = best
    clip = lambda s: tex(s if len(s) < 330 else s[:327].rsplit(" ", 1)[0] + " ...")  # noqa: E731
    (OUT / "example_history.tex").write_text(
        "% generated by make_poster_figs.py: one real search state from the E3 replay\n"
        "\\begin{tabular}{@{}>{\\bfseries\\color{teal}}p{0.2\\linewidth} p{0.76\\linewidth}@{}}\n"
        f"Question & {clip(p2[0])} \\\\[4pt]\nSub-query & \\textit{{{clip(p2[1])}}} \\\\[4pt]\n"
        f"B2 adds & {clip(p2[2])} \\\\[4pt]\n\\color{{rust}}B6 adds & {clip(p6[2])} \\\\\n\\end{{tabular}}\n", encoding="utf-8")
print("wrote", sorted(p.name for p in OUT.iterdir()))
