# Project rules for Claude (Earned, Not Lucky — CS646 F26)

- **Cross-platform.** Every code path must run on macOS (Apple Silicon / MPS), CUDA and CPU; auto-detect the device,
  no CUDA-only dependencies outside optional extras. Text files are always opened with `encoding="utf-8"` (Windows).
- **Built artefacts are shared, not rebuilt.** Data, indexes and chunk manifests live in `downloadable_files/`
  (see its README). Index file names are unique and corpus-bound; never rename them by hand.
- **`to_export/` after every completed run.** Whenever a run finishes (an index build, a chunk of rollouts, an
  aggregated table, anything a teammate would otherwise have to recompute), stage what should be uploaded into
  `to_export/` at the repo root before ending the turn:
  `uv run python scripts/downloadables.py pack` (new data / index zips → `to_export/downloadable_files/`) and
  `uv run python scripts/downloadables.py export-results` (completed `results/chunks/<chunk>/` folders →
  `to_export/results/<chunk>.zip`). `to_export/UPLOAD.md` is regenerated each time and lists what goes where
  on Drive. The folder is git-ignored.
- **Remind the user to upload.** At the end of every chat in which anything landed in `to_export/`, the closing
  message must say so explicitly: list the files in `to_export/` and the Drive destination, and ask them to upload
  and then clear the folder. If `to_export/` is non-empty at the start of a chat, say so in the first reply.
- **Provenance.** Every trajectory record carries machine / platform / device / engine / commit / chunk; one
  engine and one batching setting per results table (docs/IDEAS.md, 29 Oct).
- **Narrate.** Say what is about to run and where its log is before starting any long job.
