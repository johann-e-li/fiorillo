#!/usr/bin/env bash
# Add the Apache License 2.0 text to Fiorillo v0.1's Hugging Face repository (docs/closeout_session5.md, open item;
# the roadmap after session 10: before the preprint or the JAMIA version is posted). Johann approved it in the chat at
# 02:37 Eastern on 4 October 2026. Run by Johann only, by hand, in Terminal on the project Mac:
#     bash ~/Documents/Research/ed-decision-model/scripts/add_license_v0_1_macos.sh
# It uploads one file, LICENSE, to johanneli/fiorillo-v0.1, and nothing else: the weights, the card and every other file
# stay as they are. The file is the project's Apache 2.0 text, byte-identical to the LICENSE released with reader v1 and
# Fiorillo v0.5 (models/fiorillo_v0_5/release/LICENSE, SHA-256 cfc7749b...). It stops unless the repository's main
# branch is still c90fecda0eb6 (the corrected card of 28 September) with no LICENSE file, or, on a second run, reports
# that the LICENSE is already there. It uploads only if you type yes (or y), then reads the file back from the new
# commit and checks its SHA-256. The DOI 10.57967/hf/10639 stays with revision 0a2e55e. Nothing is deleted.
# The upload command is the one in scripts/fix_card_v0_1_macos.sh (hf upload REPO_ID LOCAL_PATH PATH_IN_REPO
# --commit-message, huggingface_hub as in uv.lock).
set -euo pipefail
cd "$HOME/Documents/Research/ed-decision-model"
if ! command -v uv >/dev/null 2>&1 && [ -x "$HOME/.local/bin/uv" ]; then export PATH="$HOME/.local/bin:$PATH"; fi

REPO=johanneli/fiorillo-v0.1
EXPECTED_COMMIT=c90fecda0eb6d49bf33b4d8268bc2ae235e3a263
SRC=models/fiorillo_v0_5/release/LICENSE
SRC_SHA=cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30

if [ ! -s "$SRC" ]; then echo "Stop: $SRC is missing; nothing uploaded."; exit 1; fi
if [ "$(shasum -a 256 "$SRC" | cut -d' ' -f1)" != "$SRC_SHA" ]; then
  echo "Stop: $SRC is not the checked Apache 2.0 text (its SHA-256 differs); nothing uploaded."; exit 1
fi

set +e
uv run python - "$REPO" "$EXPECTED_COMMIT" "$SRC_SHA" <<'PY'
import hashlib, sys
from huggingface_hub import HfApi, hf_hub_download
repo, expected, want = sys.argv[1:4]
info = HfApi().model_info(repo)
names = [s.rfilename for s in info.siblings]
if "LICENSE" in names:
    got = hashlib.sha256(open(hf_hub_download(repo, "LICENSE", revision=info.sha), "rb").read()).hexdigest()
    if got == want:
        print(f"Already done: {repo} at {info.sha} has the LICENSE (SHA-256 matches). Nothing to upload.")
        sys.exit(3)
    sys.exit(f"Stop: {repo} at {info.sha} already has a LICENSE with SHA-256 {got}, not the project's; nothing uploaded.")
if info.sha != expected:
    sys.exit(f"Stop: {repo} main is at {info.sha}, not {expected}; nothing uploaded. Paste this into the chat.")
print(f"{repo} is at {expected[:12]} with {len(names)} files and no LICENSE.")
PY
status=$?
set -e
if [ "$status" -eq 3 ]; then exit 0; fi
if [ "$status" -ne 0 ]; then exit "$status"; fi

echo
echo "The file to upload, $SRC (first lines):"
head -n 4 "$SRC"
echo
read -r -p "Upload it as LICENSE to $REPO? Type yes to upload: " ANSWER
case "$ANSWER" in yes|YES|Yes|y|Y) ;; *) echo "Nothing uploaded (the answer was not yes)."; exit 0 ;; esac

uv run hf upload "$REPO" "$SRC" LICENSE --commit-message "Add the Apache License 2.0 text (section 4(a) of the license)"

uv run python - "$REPO" "$SRC_SHA" <<'PY'
import datetime, hashlib, sys
from huggingface_hub import HfApi, hf_hub_download
repo, want = sys.argv[1:3]
info = HfApi().model_info(repo)
got = hashlib.sha256(open(hf_hub_download(repo, "LICENSE", revision=info.sha), "rb").read()).hexdigest()
now = datetime.datetime.now(datetime.timezone.utc)
print(f"New revision: {info.sha} (checked {now:%Y-%m-%d %H:%M} UTC)")
print("LICENSE on the page is the project's Apache 2.0 text." if got == want else f"MISMATCH: LICENSE at {info.sha} has SHA-256 {got}.")
print(f"Files in the repository: {len(info.siblings)}")
PY
echo
echo "Done. Paste everything above into the chat so it can be recorded."
