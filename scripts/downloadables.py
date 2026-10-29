"""Share built data and indexes through Google Drive instead of rebuilding them on every machine.

    uv run python scripts/downloadables.py manifest   # (uploader) record sha256 + size of every shareable file
    uv run python scripts/downloadables.py pack       # (uploader) zip them into to_export/downloadable_files/*.zip
    uv run python scripts/downloadables.py export-results   # zip complete results/chunks/<chunk>/ into to_export/results/
    uv run python scripts/downloadables.py unpack ~/Downloads/some_folder_or.zip   # (downloader) extract + verify
    uv run python scripts/downloadables.py verify     # (anyone) compare local files with MANIFEST.json

Shareable = everything under downloadable_files/data/ and downloadable_files/indexes/. The manifest
(downloadable_files/MANIFEST.json) is committed to git, so a downloader can always check that what they got is
byte-identical to what the uploader built. Zips are plain ZIP (no tar), so Windows Explorer opens them too; large
binary matrices are stored uncompressed because float32 does not compress and it keeps pack/unpack fast.
"""
from __future__ import annotations

import argparse
import hashlib
import platform
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from earned_retrieval.paths import CHUNKS, DOWNLOADS, RESULTS, ROOT, git_commit, read_json, read_jsonl, write_json  # noqa: E402

MANIFEST = DOWNLOADS / "MANIFEST.json"
EXPORT = ROOT / "to_export"                 # everything waiting to be uploaded to Drive (git-ignored)
PACKED = EXPORT / "downloadable_files"
EXPORT_RESULTS = EXPORT / "results"
SHARE_DIRS = ("data", "indexes")
STORE_SUFFIXES = {".npy", ".faiss", ".parquet"}  # already dense; ZIP_STORED


def sha256(path: Path, block: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def shareable_files() -> list[Path]:
    out = []
    for d in SHARE_DIRS:
        base = DOWNLOADS / d
        if base.exists():
            out += [p for p in base.rglob("*") if p.is_file() and not p.name.startswith(".") and ".parts" not in p.parts]
    return sorted(out)


def rel(p: Path) -> str:
    return p.relative_to(DOWNLOADS).as_posix()


def cmd_manifest(_):
    files = shareable_files()
    if not files:
        sys.exit(f"nothing under {DOWNLOADS}/data or /indexes")
    old = read_json(MANIFEST)["files"] if MANIFEST.exists() else {}
    entries = {}
    for p in files:
        st = p.stat()
        prev = old.get(rel(p))
        if prev and prev["bytes"] == st.st_size and prev.get("mtime") == int(st.st_mtime):
            entries[rel(p)] = prev  # unchanged since last manifest: skip the hash
            continue
        print(f"hashing {rel(p)} ({st.st_size / 1e6:.1f} MB)")
        entries[rel(p)] = {"bytes": st.st_size, "sha256": sha256(p), "mtime": int(st.st_mtime)}
    # one logical "item" per index stem / data folder, so people can download only what they need
    items = sorted({_item_of(k) for k in entries})
    write_json(MANIFEST, {"written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "by": {"machine": platform.node(), "platform": f"{platform.system()}-{platform.machine()}",
                                 "commit": git_commit()},
                          "items": items, "files": entries})
    print(f"wrote {MANIFEST}: {len(entries)} files, {sum(e['bytes'] for e in entries.values()) / 1e9:.2f} GB, items: {items}")


def _item_of(relpath: str) -> str:
    """Grouping for zips: data/<dataset> → 'data__<dataset>'; indexes/<corpus>/<stem>[.ext|/…] → 'indexes__<stem>'."""
    parts = relpath.split("/")
    if parts[0] == "data":
        return f"data__{parts[1]}"
    stem = parts[2]
    for suf in (".npy", ".faiss"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
    return f"indexes__{parts[1]}__{stem}"


def cmd_pack(_):
    if not MANIFEST.exists():
        cmd_manifest(None)
    man = read_json(MANIFEST)
    PACKED.mkdir(parents=True, exist_ok=True)
    groups = {}
    for k in man["files"]:
        groups.setdefault(_item_of(k), []).append(k)
    for item, keys in sorted(groups.items()):
        zpath = PACKED / f"{item}.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as z:
            for k in keys:
                p = DOWNLOADS / k
                ct = zipfile.ZIP_STORED if p.suffix in STORE_SUFFIXES else zipfile.ZIP_DEFLATED
                z.write(p, arcname=k, compress_type=ct)
            z.writestr("MANIFEST.json", MANIFEST.read_text(encoding="utf-8"))
        print(f"{zpath.name}: {zpath.stat().st_size / 1e6:.1f} MB ({len(keys)} files)")
    write_upload_list()
    print(f"upload the zips in {PACKED} to the shared Drive folder; keep MANIFEST.json committed")


def cmd_export_results(a):
    """Zip every results/chunks/<chunk>/ folder whose runs are complete (or all with --partial) into to_export/results/."""
    chunks = {p.stem: read_json(p) for p in CHUNKS.glob("*.json")}
    EXPORT_RESULTS.mkdir(parents=True, exist_ok=True)
    n_zip = 0
    for d in sorted((RESULTS / "chunks").glob("*")):
        if not d.is_dir() or d.name not in chunks:
            continue
        runs = sorted(d.glob("*.jsonl"))
        if not runs:
            continue
        want = chunks[d.name]["n"]
        done = {r.stem: len(read_jsonl(r)) for r in runs}
        complete = [k for k, v in done.items() if v >= want]
        partial = {k: f"{v}/{want}" for k, v in done.items() if v < want}
        if not complete and not a.partial:
            print(f"skip {d.name}: nothing complete yet {partial}")
            continue
        zpath = EXPORT_RESULTS / f"{d.name}.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(d.iterdir()):
                if f.is_file() and (a.partial or f.stem.split(".")[0] in complete):
                    z.write(f, arcname=f"results/chunks/{d.name}/{f.name}")
        n_zip += 1
        print(f"{zpath.relative_to(ROOT)}: complete {complete}" + (f", partial {partial}" if partial else ""))
    write_upload_list()
    print(f"{n_zip} chunk zip(s) in {EXPORT_RESULTS}")


def write_upload_list():
    """to_export/UPLOAD.md: what is waiting and where it goes on Drive."""
    EXPORT.mkdir(exist_ok=True)
    rows = []
    for sub, dest in (("downloadable_files", "Drive: IR_Project / downloadable_files /"),
                      ("results", "Drive: IR_Project / results / chunks /")):
        for f in sorted((EXPORT / sub).glob("*.zip")):
            rows.append(f"| `{sub}/{f.name}` | {f.stat().st_size / 1e6:.1f} MB | {dest} |")
    md = ["# Waiting to be uploaded", "", f"Written {datetime.now(timezone.utc).isoformat(timespec='seconds')} by "
          f"{platform.node()} at commit {git_commit()}. Upload each file to the Drive folder in the last column, then "
          "delete it here (or delete the whole `to_export/` folder).", "",
          "| file | size | destination |", "|---|---|---|", *rows]
    if not rows:
        md.append("| (nothing) | | |")
    (EXPORT / "UPLOAD.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def cmd_unpack(a):
    src = Path(a.source).expanduser()
    zips = [src] if src.is_file() else sorted(src.glob("*.zip"))
    if not zips:
        sys.exit(f"no .zip files at {src}")
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            names = [n for n in z.namelist() if n != "MANIFEST.json" and not n.endswith("/")]
            bad = [n for n in names if n.startswith(("/", "..")) or ".." in n.split("/")]
            if bad:
                sys.exit(f"{zp.name} contains unsafe paths: {bad[:3]}")
            print(f"extracting {zp.name}: {len(names)} files → {DOWNLOADS}")
            z.extractall(DOWNLOADS, members=names)
    cmd_verify(a)


def cmd_verify(_):
    if not MANIFEST.exists():
        sys.exit(f"{MANIFEST} missing (git pull?)")
    man = read_json(MANIFEST)["files"]
    ok = missing = bad = 0
    for k, e in sorted(man.items()):
        p = DOWNLOADS / k
        if not p.exists():
            missing += 1
            print(f"MISSING  {k}")
            continue
        if p.stat().st_size != e["bytes"] or sha256(p) != e["sha256"]:
            bad += 1
            print(f"MISMATCH {k}  (re-download this item: {_item_of(k)})")
            continue
        ok += 1
    extra = [rel(p) for p in shareable_files() if rel(p) not in man]
    print(f"ok {ok}, missing {missing}, mismatched {bad}, not in manifest {len(extra)}")
    for k in extra[:20]:
        print(f"UNLISTED {k}  (built locally; run `manifest` + `pack` if it should be shared)")
    if bad:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest").set_defaults(fn=cmd_manifest)
    sub.add_parser("pack").set_defaults(fn=cmd_pack)
    u = sub.add_parser("unpack"); u.add_argument("source", help="a .zip or a folder of .zips"); u.set_defaults(fn=cmd_unpack)
    sub.add_parser("verify").set_defaults(fn=cmd_verify)
    e = sub.add_parser("export-results"); e.add_argument("--partial", action="store_true", help="also zip incomplete runs")
    e.set_defaults(fn=cmd_export_results)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
