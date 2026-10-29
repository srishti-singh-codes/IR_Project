# Team hub source

`earned-not-lucky-hub.html` is the source of the team hub published as a Claude artifact at
https://claude.ai/artifact/XGQ8F46dHdcwBxbi2DRCqE#notes. It renders copies of the repo's Markdown docs and the PDFs
and hosts the shared Notes board. To refresh after editing docs: `bash scripts/stage_hub.sh` and republish the staged
folder (`docs/hub/stage/`, git-ignored) to the same artifact URL with the files under `docs/` and the PDFs attached.
