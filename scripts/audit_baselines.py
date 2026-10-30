"""Audit baseline trajectory files for data leakage and protocol compliance (Search-R1 frozen-agent setting).

    uv run python scripts/audit_baselines.py                       # every file under results/chunks and results/baselines
    uv run python scripts/audit_baselines.py results/chunks/*/e5_subquery.jsonl
    uv run python scripts/audit_baselines.py --strict              # exit 1 on any FAIL

Data checks (once):   D1 train/test disjoint (ids and normalised question text) per dataset
                      D2 every gold / candidate id exists in the union corpus; gold per question >= 1
                      D3 index files on disk match this corpus (fingerprint in the file name)
                      D4 chunks: disjoint, cover the split exactly; overlap slice inside the split
                      D5 our prompt == Search-R1/infer.py prompt; <information> template identical
Per file:             F1 qids unique, all in the stated dataset/split (and chunk)
                      F2 one engine / workers / commit / agent per file; greedy, k=3, <=4 turns, subquery mode, no adapter
                      F3 raw prompt starts with the chat-templated Search-R1 prompt holding only the question
                      F4 every <information> block == exactly the corpus text of the logged retrieved ids (nothing else
                         was shown to the agent); count of blocks == n_search; each block follows a </search>
                      F5 retrieved ids in corpus, <= k per turn, and NOT confined to the question's own candidate
                         paragraphs (retrieval runs over the whole union corpus)
                      F6 the answer is the last <answer>…</answer> of the raw text; stopped flag consistent
                      F7 every well-formed </search> is followed by the inserted <information> block (engine honoured the
                        stop strings); F7c / F7d classify the agent's own malformed or self-written tags (model behaviour)
                      F8 recomputed EM / recall match the .metrics.json next to the file
Everything prints as PASS / WARN / FAIL with counts; WARN = informational (e.g. answer string present in question).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from earned_retrieval.agent.searchr1 import INFO_TEMPLATE, passages_to_string  # noqa: E402
from earned_retrieval.data.build_corpus import SEARCH_R1_PROMPT  # noqa: E402
from earned_retrieval.eval.metrics import label_trajectory, normalize_answer  # noqa: E402
from earned_retrieval.paths import CHUNKS, DATA, INDEX, RESULTS, ROOT, read_json, read_jsonl  # noqa: E402
from earned_retrieval.retrieval.index import FILE_TAGS, corpus_tag, load_corpus  # noqa: E402

REPORT = []


def say(level, code, msg):
    REPORT.append((level, code, msg))
    print(f"{level:4s} {code:4s} {msg}", flush=True)


def norm_q(q):
    return " ".join(q.lower().split())


def data_checks(datasets):
    corpus = load_corpus(DATA / "union" / "corpus.jsonl")
    cid = {d["id"]: d for d in corpus}
    tag = corpus_tag("union", corpus)
    say("INFO", "D0", f"union corpus: {len(corpus)} passages, tag {tag}")
    splits = {}
    for ds in datasets:
        tr, te = read_jsonl(DATA / ds / "train.jsonl"), read_jsonl(DATA / ds / "test.jsonl")
        splits[(ds, "train")], splits[(ds, "test")] = tr, te
        id_ov = {e["id"] for e in tr} & {e["id"] for e in te}
        q_ov = {norm_q(e["question"]) for e in tr} & {norm_q(e["question"]) for e in te}
        say("PASS" if not id_ov and not q_ov else "FAIL", "D1",
            f"{ds}: train {len(tr)} / test {len(te)}; id overlap {len(id_ov)}, question-text overlap {len(q_ov)}")
        missing_gold = sum(1 for e in tr + te for g in e["gold_ids"] if g not in cid)
        missing_cand = sum(1 for e in tr + te for g in e.get("candidate_ids", []) if g not in cid)
        no_gold = sum(1 for e in tr + te if not e["gold_ids"])
        say("PASS" if not (missing_gold or missing_cand or no_gold) else "FAIL", "D2",
            f"{ds}: gold ids missing from corpus {missing_gold}, candidate ids missing {missing_cand}, questions without gold {no_gold}")
    present = {r: INDEX / "union" / (f"{tag}__{t}__v1" + ("" if r == "bm25" else ".npy")) for r, t in FILE_TAGS.items()
               if r in ("bm25", "e5", "agentic-r", "critic-embed")}
    ok = {r: p.exists() for r, p in present.items()}
    others = [p.name for p in (INDEX / "union").glob("*") if not p.name.startswith(tag)]
    say("PASS" if all(ok.values()) and not others else ("WARN" if all(ok.values()) else "FAIL"), "D3",
        f"indexes for this corpus: {ok}; files for other corpora: {others or 'none'}")
    chunks = {p.stem: read_json(p) for p in CHUNKS.glob("*.json")}
    for (ds, sp), exs in splits.items():
        ids = {e["id"] for e in exs}
        parts = [c for c in chunks.values() if c["dataset"] == ds and c["split"] == sp and c["kind"] == "chunk"]
        ovs = [c for c in chunks.values() if c["dataset"] == ds and c["split"] == sp and c["kind"] == "overlap"]
        union = Counter(q for c in parts for q in c["qids"])
        dup = sum(1 for v in union.values() if v > 1)
        cover = set(union) == ids
        ov_ok = all(set(c["qids"]) <= ids for c in ovs)
        say("PASS" if parts and not dup and cover and ov_ok else "FAIL", "D4",
            f"{ds}/{sp}: {len(parts)} chunks sizes {[c['n'] for c in parts]}, duplicates {dup}, cover split exactly {cover}, "
            f"overlap slices {[c['n'] for c in ovs]} inside split {ov_ok}")
    up = (ROOT / "third_party/Search-R1/infer.py").read_text(encoding="utf-8")
    m = re.search(r'prompt = f"""(.*?)"""', up, re.DOTALL)
    up_prompt = m.group(1).replace("\\\n", "").replace("\\n", "\n") if m else ""
    same = " ".join(up_prompt.split()) == " ".join(SEARCH_R1_PROMPT.split())
    tmpl = "curr_search_template = '\\n\\n{output_text}<information>{search_results}</information>\\n\\n'" in up
    say("PASS" if same and tmpl and INFO_TEMPLATE == "\n\n{output_text}<information>{search_results}</information>\n\n" else "FAIL",
        "D5", f"prompt identical to Search-R1/infer.py: {same}; <information> template identical: {tmpl}")
    say("INFO", "D5", "decoding: ours greedy (proposal §5; Search-R1 validation is greedy); infer.py demo samples at T=0.7")
    return corpus, cid, splits, chunks


def file_checks(path: Path, cid, splits, chunks, tok_cache):
    recs = read_jsonl(path)
    path = path.resolve()
    name = path.relative_to(RESULTS.resolve()).as_posix() if RESULTS.resolve() in path.parents else path.name
    if not recs:
        say("WARN", "F0", f"{name}: empty"); return
    r0 = recs[0]
    ds, sp = r0.get("dataset"), r0.get("split")
    if ds is None:  # older files: infer from the stem
        ds, sp = path.stem.split("_")[0], path.stem.split("_")[1]
    say("INFO", "F0", f"{name}: {len(recs)} records, {ds}/{sp}, retriever {r0.get('retriever', path.stem.split('_')[0])}, "
                      f"engine {r0.get('engine', '?')} x{r0.get('workers', 1)}, commit {r0.get('commit', '?')}")
    exs = {e["id"]: e for e in splits.get((ds, sp), [])}
    qids = [r["qid"] for r in recs]
    dup = len(qids) - len(set(qids))
    outside = [q for q in qids if q not in exs]
    chunk_ok = True
    if r0.get("chunk"):
        c = chunks.get(r0["chunk"])
        chunk_ok = c is not None and set(qids) <= set(c["qids"])
    say("PASS" if not dup and not outside and chunk_ok else "FAIL", "F1",
        f"duplicate qids {dup}; qids outside {ds}/{sp}: {len(outside)}; inside chunk {chunk_ok}")
    # F2 protocol / consistency
    keys = ["engine", "workers", "commit", "agent", "retriever", "topk", "max_turns", "temperature", "history_mode", "exclude_read", "machine"]
    mix = {k: Counter(str(r.get(k)) for r in recs) for k in keys}
    problems = []
    if len(mix["engine"]) > 1 or len(mix["workers"]) > 1: problems.append(f"mixed engine/workers {dict(mix['engine'])} {dict(mix['workers'])}")
    if len(mix["commit"]) > 1: problems.append(f"mixed commits {dict(mix['commit'])}")
    if len(mix["machine"]) > 1: problems.append(f"mixed machines {dict(mix['machine'])}")
    if "agent" in r0 and set(mix["agent"]) != {"PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3"}: problems.append(f"agent {dict(mix['agent'])}")
    if "temperature" in r0 and set(mix["temperature"]) != {"0.0"}: problems.append(f"temperature {dict(mix['temperature'])}")
    if "topk" in r0 and set(mix["topk"]) != {"3"}: problems.append(f"topk {dict(mix['topk'])}")
    if "max_turns" in r0 and set(mix["max_turns"]) != {"4"}: problems.append(f"max_turns {dict(mix['max_turns'])}")
    if set(mix["history_mode"]) != {"subquery"}: problems.append(f"history_mode {dict(mix['history_mode'])} (not the plain baseline)")
    if set(mix["exclude_read"]) != {"False"}: problems.append(f"exclude_read {dict(mix['exclude_read'])}")
    if "adapter" in path.stem: problems.append("adapter in file name (not a frozen baseline)")
    say("PASS" if not problems else ("WARN" if all("machine" in p or "commit" in p for p in problems) else "FAIL"), "F2",
        "; ".join(problems) if problems else "one engine/workers/commit; released agent; greedy; k=3; <=4 turns; subquery; no adapter")
    # F3 prompt prefix
    if "tok" not in tok_cache:
        import transformers
        tok_cache["tok"] = transformers.AutoTokenizer.from_pretrained("PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3")
    tok = tok_cache["tok"]
    bad_prefix = 0
    gen_part = {}  # qid -> raw text after the prompt (the instruction itself mentions "<information> and </information>")
    for r in recs:
        q = r["question"].strip(); q = q if q.endswith("?") else q + "?"
        p = tok.apply_chat_template([{"role": "user", "content": SEARCH_R1_PROMPT.format(question=q)}], add_generation_prompt=True, tokenize=False)
        if not r["raw"].startswith(p): bad_prefix += 1
        gen_part[r["qid"]] = r["raw"][len(p):] if r["raw"].startswith(p) else r["raw"]
    say("PASS" if not bad_prefix else "FAIL", "F3", f"raw text starts with the templated Search-R1 prompt (question only): {len(recs) - bad_prefix}/{len(recs)}")
    # F4 / F5 / F7 information blocks and retrieval
    blk_mismatch = blk_count_bad = not_after_search = ids_missing = over_k = gen_has_info = overrun = 0
    in_cand = total_ret = 0
    malformed = []  # qids where the agent wrote "</search]" (or similar) so no stop fired and it hallucinated a block
    self_info = []  # qids where the agent wrote "<information>" itself with no <search> before it (e.g. right after </think>)
    for r in recs:
        raw = gen_part[r["qid"]]
        # engine check on every record: after a well-formed </search> the only thing that may follow is the block the
        # loop inserted (or nothing, when the search limit ended the trajectory). Anything else = the engine overran the stop.
        for m in re.finditer(r"</search>", raw):
            tail = raw[m.end():]
            if tail.strip() and not re.match(r"\s*<information>", tail): overrun += 1
        if re.search(r"</search[^>]", raw) or re.search(r"</search\]", raw):
            malformed.append(r["qid"])
            continue  # judged separately below: self-generated block, not a protocol or leakage failure
        if len(re.findall(r"<information>", raw)) > len(re.findall(r"</search>\s*<information>", raw)):
            self_info.append(r["qid"])
            continue  # F7d below: the agent wrote the tag itself; no stop string exists for it in Search-R1 either
        blocks = re.findall(r"<information>(.*?)</information>", raw, re.DOTALL)
        turns = [t for t in r["turns"] if t.get("sub_query")]
        if len(blocks) != len(turns) or len(blocks) != r["n_search"]: blk_count_bad += 1
        for t, b in zip(turns, blocks):
            ids = t["retrieved_ids"]
            if any(i not in cid for i in ids): ids_missing += 1; continue
            expect = passages_to_string([{"document": cid[i]} for i in ids])
            if b != expect: blk_mismatch += 1
            if len(ids) > 3: over_k += 1
            total_ret += len(ids)
            cand = set(exs.get(r["qid"], {}).get("candidate_ids", []))
            in_cand += sum(1 for i in ids if i in cand)
        not_after_search += len(re.findall(r"<information>", raw)) - len(re.findall(r"</search>\s*<information>", raw))
        for t in r["turns"]:
            if "<information>" in (t.get("reasoning") or ""): gen_has_info += 1
        # generated text segments: everything between prompt pieces; cheap proxy = any '<information>' not preceded by </search>
    say("PASS" if not (blk_mismatch or blk_count_bad or ids_missing or over_k) else "FAIL", "F4",
        f"information blocks == corpus text of logged retrieved ids: mismatches {blk_mismatch}, block-count mismatches {blk_count_bad}, "
        f"unknown ids {ids_missing}, turns with > k docs {over_k}")
    frac_cand = in_cand / max(1, total_ret)
    say("PASS" if 0 < frac_cand < 1 else ("WARN" if total_ret == 0 else "FAIL"), "F5",
        f"retrieved docs that are among the question's own candidate paragraphs: {frac_cand:.2f} of {total_ret} "
        f"(1.00 would mean retrieval was confined to the candidates = leakage; 0.00 would mean the corpus is wrong)")
    say("PASS" if not (overrun or not_after_search or gen_has_info) else "FAIL", "F7",
        f"well-formed </search> followed by anything but the inserted block (engine overran a stop string): {overrun}; "
        f"other <information> not directly after </search>: {not_after_search}; generated reasoning containing <information>: {gen_has_info}")
    say("WARN" if malformed else "PASS", "F7c",
        f"agent wrote a malformed close tag (e.g. '</search]') so no stop fired and it invented its own <information> text: "
        f"{len(malformed)}/{len(recs)} {malformed[:3]} (model behaviour, identical under Search-R1's own stop rule; excluded from F4/F7)")
    say("WARN" if self_info else "PASS", "F7d",
        f"agent wrote <information> itself without issuing a <search> (e.g. straight after </think>): {len(self_info)}/{len(recs)} "
        f"{self_info[:3]} (model behaviour: Search-R1's stop strings are only </search> variants, so the reference loop behaves "
        f"identically; excluded from F4/F7)")
    th = Counter()
    for g in gen_part.values():
        th["<think>"] += g.count("<think>"); th["<think]"] += g.count("<think]")
    say("INFO", "F7b", f"think tags as written by the agent: {dict(th)} (the released model emits '<think]' most of the time; parser accepts both)")
    # F6 answer extraction + stopped
    ans_bad = sum(1 for r in recs if (re.findall(r"<answer>(.*?)</answer>", r["raw"], re.DOTALL) or [None])[-1] is not None
                  and re.findall(r"<answer>(.*?)</answer>", r["raw"], re.DOTALL)[-1].strip() != (r["answer"] or ""))
    no_ans = sum(1 for r in recs if r["answer"] is None)
    stopped = Counter(r["stopped"] for r in recs)
    say("PASS" if not ans_bad else "FAIL", "F6", f"answer == last <answer> block: {len(recs) - ans_bad}/{len(recs)}; no answer {no_ans}; stopped {dict(stopped)}")
    # WARN: answer string inside the question (not leakage, but worth knowing)
    in_q = sum(1 for r in recs if any(normalize_answer(a) and normalize_answer(a) in normalize_answer(r["question"]) for a in r.get("answers", [])))
    say("WARN" if in_q else "PASS", "F6b", f"gold answer string appears inside the question text: {in_q}/{len(recs)} (comparison/yes-no questions; informational)")
    # F9 timing validity (a sleeping machine inflates per-record seconds; EM / recall are unaffected)
    secs = sorted(r.get("secs", 0) for r in recs)
    if secs and secs[len(secs) // 2] > 0:
        med = secs[len(secs) // 2]
        slow = sum(1 for x in secs if x > 5 * med)
        say("PASS" if not slow else "WARN", "F9", f"timing: median {med:.1f} s/record, max {secs[-1]:.0f} s, {slow} record(s) > 5x median"
            + (" — do not use this file's timings for Table 4" if slow else ""))
    # F8 metrics
    labs = [label_trajectory(r) for r in recs]
    em = sum(l["em"] for l in labs) / len(labs); rc = sum(l["recall_traj"] for l in labs) / len(labs)
    mpath = path.with_suffix(".metrics.json")
    if mpath.exists():
        m = read_json(mpath)
        same = m.get("n") == len(recs) and abs(m.get("EM", -1) - em) < 1e-6 and abs(m.get("Rec", -1) - rc) < 1e-6
        say("PASS" if same else "WARN", "F8", f"metrics.json matches recomputation (n {m.get('n')} vs {len(recs)}, EM {m.get('EM', 0):.3f} vs {em:.3f}, Rec {m.get('Rec', 0):.3f} vs {rc:.3f}){'' if same else ' — rerun er evaluate'}")
    else:
        say("INFO", "F8", f"EM {em:.3f} Rec {rc:.3f} (no metrics.json yet)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=["hotpotqa", "musique"])
    a = ap.parse_args()
    files = [Path(f) for f in a.files] or sorted(list((RESULTS / "chunks").glob("*/*.jsonl")) + list((RESULTS / "baselines").glob("*.jsonl")))
    print("# Baseline audit\n")
    corpus, cid, splits, chunks = data_checks(a.datasets)
    tok_cache = {}
    for f in files:
        print()
        file_checks(f, cid, splits, chunks, tok_cache)
    c = Counter(l for l, _, _ in REPORT)
    print(f"\nSUMMARY: {c.get('PASS', 0)} pass, {c.get('WARN', 0)} warn, {c.get('FAIL', 0)} fail over {len(files)} file(s)")
    if a.strict and c.get("FAIL"):
        sys.exit(1)


if __name__ == "__main__":
    main()
