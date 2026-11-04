#!/bin/bash
# Session 11's usage check from whole articles (docs/prompt_session11.md, THE USAGE CHECK FROM WHOLE ARTICLES; I-146;
# step 7). Johann runs it on the Mac, from the project folder:
#     caffeinate -i bash scripts/usage_check_whole_v0_5.sh
# It is session 10's usage check (scripts/usage_check_v0_5.sh and usage_check_v0_5_rerun.sh, and its fourth run as
# scripts/fix_release_v0_5.sh made it) for Evidence Inference alone, with whole articles:
# (1) It checks the release folder against its SHA256SUMS.txt (shasum -a 256 -c), after checking SHA256SUMS.txt's own
#     SHA-256 and predict_v0_5.py's against the plan's FIXED INPUTS, and stops on any mismatch.
# (2) It builds the 60 records with src/eval/usage_check_whole_v0_5.py build (session 10's 60 Evidence Inference test
#     prompts, results/fiorillo_v0_5/usage_check/ids.json, each with its article's whole text from EI's raw files in
#     place of the cut text), or, when they were built before, checks them against
#     results/session11/usage_check_whole/ids.json; then check, which stops on any mismatch.
# (3) It runs predict_v0_5.py, unchanged, once on the 60 records, as session 10's fourth run did: uv run with xgboost
#     3.2.0 and catboost 1.2.10 added (every other package from uv.lock), Python's fault handler on, --device auto; on an
#     out-of-memory error on the Mac's GPU, once more with --device cpu, said in its log. Its output and errors go to
#     results/session11/usage_check_whole/run_evidence_effect.log with its start and end times (UTC) and its exit status.
# (4) It runs compare, which writes results/session11/usage_check_whole/usage_check.json by session 10's verdict rules
#     for Evidence Inference; the script's exit status is compare's (0 is PASS, 1 is FAIL).
# Qwen3-4B-Base is read from the Hugging Face cache, where session 10's run put it (about 8 GB if it is not there); no
# token is needed. About an hour: session 10's run took 56.7 seconds a record on this Mac.
# How the plan's open points are read here (the rest are in src/eval/usage_check_whole_v0_5.py's docstring):
# - "As session 10's script ran it" is read as session 10's last run, the fourth (scripts/fix_release_v0_5.sh, correction
#   9), whose verdict stands: the same uv command with the two tree libraries added, the fault handler on, --device auto,
#   the same log lines, and the same fall-back to the CPU after an out-of-memory error.
# - The records are built by the script itself (build), from files already on the Mac, so the check needs no step on the
#   linked shell first; build writes them once and afterwards only checks them.
# - A run that finished (usage_check.json written) is not run again. An attempt that stopped before compare leaves its log
#   and answers; they are moved, unchanged, into results/session11/usage_check_whole/attempt_<UTC time>/ (nothing is
#   deleted) and the run starts again from its beginning.
set -u
cd "$(dirname "$0")/.." || exit 1
if ! command -v uv >/dev/null 2>&1 && [ -x "$HOME/.local/bin/uv" ]; then export PATH="$HOME/.local/bin:$PATH"; fi

RELEASE=models/fiorillo_v0_5/release
OUT=results/session11/usage_check_whole
RECORDS=data/processed/session11/usage_check_evidence_effect_whole_records.jsonl
SUMS_SHA256=e4d5190ea789f8fdd70f0baaf4e05f2a9ab9a27a750eca5f39145b09ccddd44c
PREDICT_SHA256=cbcc15277e5f468b66dc64e057423a8deaa68b5b23794b9481f1891b16b2027c
WITH=(--with xgboost==3.2.0 --with catboost==1.2.10)
QID=evidence_effect
LOG="$OUT/run_${QID}.log"
ANSWERS="$OUT/answers_${QID}.jsonl"

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
stop() { echo "STOP: $*" >&2; exit 1; }
sha() { shasum -a 256 "$1" | awk '{print $1}'; }

[ -f pyproject.toml ] && [ -d "$RELEASE" ] || stop "run this from the project folder (no $RELEASE here)"
command -v uv >/dev/null 2>&1 || stop "uv is not on PATH"
command -v shasum >/dev/null 2>&1 || stop "shasum is not on PATH"
mkdir -p "$OUT"
[ -f "$OUT/usage_check.json" ] && stop "$OUT/usage_check.json exists: this check has run and is written once. Tell Claude."

# (1) The release folder, before anything runs.
echo "== (1) the release folder against SHA256SUMS.txt"
sums=$(sha "$RELEASE/SHA256SUMS.txt")
[ "$sums" = "$SUMS_SHA256" ] || stop "SHA256SUMS.txt has SHA-256 $sums, not $SUMS_SHA256 (FIXED INPUTS)"
predict=$(sha "$RELEASE/predict_v0_5.py")
[ "$predict" = "$PREDICT_SHA256" ] || stop "predict_v0_5.py has SHA-256 $predict, not $PREDICT_SHA256 (FIXED INPUTS)"
(cd "$RELEASE" && shasum -a 256 -c SHA256SUMS.txt) || stop "the release folder does not match SHA256SUMS.txt"

# (2) The records: built once from session 10's ids.json and EI's raw files, then checked against this check's ids.json.
echo "== (2) the 60 records with whole articles"
uv run python src/eval/usage_check_whole_v0_5.py build || stop "the records could not be built (see above)"
uv run python src/eval/usage_check_whole_v0_5.py check || stop "the records do not match $OUT/ids.json"

# An attempt that stopped before compare: its log and answers are kept, moved as they are, and the run starts again.
if [ -s "$LOG" ] || [ -s "$ANSWERS" ]; then
  KEEP="$OUT/attempt_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$KEEP"
  [ -e "$LOG" ] && mv "$LOG" "$KEEP/"
  [ -e "$ANSWERS" ] && mv "$ANSWERS" "$KEEP/"
  echo "   an earlier attempt that stopped before compare is kept in $KEEP; the run starts again"
fi

# What --device auto resolves to on this machine (written into the run's log).
AUTO=$(uv run python -c "import torch; print('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))" 2>/dev/null)
[ -n "$AUTO" ] || AUTO=unknown
echo "   --device auto resolves to: $AUTO"
df -h "${HF_HOME:-$HOME/.cache/huggingface}" 2>/dev/null | tail -1 | awk '{print "   free space where the base model is cached: " $4}'

run_one() {
  local device=$1 n resolved status
  n=$(grep -c . "$RECORDS")
  resolved=$device
  [ "$device" = auto ] && resolved=$AUTO
  {
    echo "usage_check question: $QID"
    echo "usage_check records: $RECORDS ($n records)"
    echo "usage_check mode: whole articles"
    echo "usage_check device_requested: $device"
    echo "usage_check device_resolved: $resolved"
    echo "usage_check start_utc: $(stamp)"
  } >> "$LOG"
  PYTHONFAULTHANDLER=1 uv run "${WITH[@]}" python "$RELEASE/predict_v0_5.py" --records "$RECORDS" --release "$RELEASE" \
    --device "$device" --out "$ANSWERS" >> "$LOG" 2>&1
  status=$?
  { echo; echo "usage_check end_utc: $(stamp)"; echo "usage_check exit_status: $status"; } >> "$LOG"
  return $status
}

out_of_memory() {
  # the text after the log's last start line holds an out-of-memory error
  awk '/^usage_check start_utc:/{buf=""} {buf = buf "\n" $0} END{print buf}' "$1" \
    | grep -E -i -q 'out of memory|OutOfMemoryError|MPS backend out of memory'
}

# (3) One run of predict_v0_5.py, unchanged, in its own process.
: > "$LOG"
: > "$ANSWERS"
echo "== (3) $QID: predict_v0_5.py on the 60 records with whole articles (log: $LOG)"
if run_one auto; then
  echo "   finished"
elif out_of_memory "$LOG"; then
  echo "usage_check out_of_memory: the run above ended with an out-of-memory error on the GPU; it runs once more with --device cpu" >> "$LOG"
  echo "== (3) $QID: out of memory on the GPU; running it once more with --device cpu"
  if run_one cpu; then echo "   finished on the CPU"; else echo "   the CPU run failed too (see $LOG)"; fi
else
  echo "   failed (see $LOG); compare counts its records as failures"
fi

# (4) The comparison.
echo "== (4) compare"
uv run "${WITH[@]}" python src/eval/usage_check_whole_v0_5.py compare
status=$?
echo "== done: $OUT/usage_check.json (compare's exit status $status; 0 is PASS, 1 is FAIL). Tell Claude it has finished."
exit $status
