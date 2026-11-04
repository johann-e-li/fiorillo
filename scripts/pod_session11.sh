#!/usr/bin/env bash
# Session 11 pod driver (docs/prompt_session11.md, THE POD, step 6), modeled on scripts/pod_session9.sh: the only way the pod
# is driven. It runs on the Runpod pod from /root/eddm_s11/repo (the uploaded files at their repository paths, sent with
# src/tools/upload_to_pod.py --driver /root/eddm_s11/repo/scripts/pod_session11.sh, which writes
# /root/eddm_s11/uploads_manifest.json and starts the stages). Every stage detaches itself under nohup, so that a closed
# connection does not stop it, and appends its output to /root/eddm_s11/logs/<stage>.log; one line for each stage's start,
# refusal, stop and finish goes to /root/eddm_s11/logs/console.log. One stage runs at a time (one lock,
# /root/eddm_s11/locks/stage.lock; a stage started while another runs refuses). A stage that stops resumes when it is run
# again: the release runs on its records in chunks of 250 (one process a chunk, since predict_v0_5.py writes its answers
# only at its end), a chunk whose answers hold its records' IDs in order is not run again, and the extractor writes its
# outputs article by article. A stage whose commands all succeeded writes /root/eddm_s11/stage_done/<stage>.txt (the time)
# and results/session11/pod/<stage>_timing.json (its attempts, each step's and each chunk's times, the GPU). Every stage
# after prepare refuses to run (exit status 5) before /root/eddm_s11/osf_filed.txt exists with the lines
# "link <the registration's address>" and "filed_utc <time>", which Claude writes once the filing is recorded (step 4),
# and refuses (exit status 1) before prepare has finished. Stages:
#   prepare         in this order, so that a missing or changed file stops it before the installs and downloads: every
#                   uploaded file checked against /root/eddm_s11/uploads_manifest.json (as upload_to_pod.py writes it);
#                   the release folder checked against its SHA256SUMS.txt (after SHA256SUMS.txt's and predict_v0_5.py's
#                   own SHA-256 against FIXED INPUTS); every input file checked against
#                   results/session11/new_trials/manifest.json and data/processed/session11/checks/manifest.json, the
#                   extractor's two input files (333 articles each, the same in the same order) and order/shards.json
#                   checked to be there and readable; the GPU checked; the installs (session 9's versions);
#                   Qwen/Qwen3-4B-Base and Qwen/Qwen3-4B-Instruct-2507 downloaded at their pinned revisions into
#                   /root/eddm_s11/hf/ (each with a REVISION.txt), the base's weights checked against
#                   results/fiorillo_v0_5/fixed_versions.json and the extractor's files' SHA-256 recorded
#   new_trials      the release's predict_v0_5.py, unchanged, --device cuda, --base the downloaded Qwen3-4B-Base, on
#                   data/processed/session11/new_trials_{full,title,none,abstract}.jsonl and abstract_arm.jsonl:
#                   results/session11/pod/answers/s9_ei_wavg_<input>_evidence_effect_newtrials.jsonl (the release's own
#                   JSON Lines) and results/session11/predictions/s9_ei_wavg_<input>_evidence_effect_newtrials.csv for
#                   <input> in full, title, none, abstract and abstractarm (label -1: the new trials carry none)
#   ei_checks       the same on data/processed/session11/checks/<input>/evidence_effect_test.jsonl for <input> in
#                   reversal, pmcid, doi, abstract, lower and noparen, and checks/<input>/evidence_effect_validation.jsonl
#                   for deletion and deletioncontrol: answers and predictions s9_ei_wavg_<input>_evidence_effect_<split>
#                   (label: each record's expected answer)
#   pubmedqa_title  the same on data/processed/session11/checks/question/pubmedqa_answer_test.jsonl (s7_b3 in the
#                   release): answers and predictions s7_b3_question_pubmedqa_answer_test
#   base_order      I-70's likelihoods on Qwen3-4B-Base: ORDER_CMD below (contamination_session11.py order, its
#                   likelihoods part), which writes results/session11/pod/order_likelihoods.json
#   extractor       THE EXTRACTOR CHECK's extract (src/eval/extractor_session11.py extract --part generate:
#                   results/session11/pod/extractor_outputs.jsonl and extracted_prompts.jsonl), then the release on the
#                   extracted prompts (answers and predictions s9_ei_wavg_extracted_evidence_effect_test, label -1), then
#                   extract --part timing (results/session11/pod/extracted_timing.json), each timed
#   package         the stage logs copied into results/session11/pod/logs/ and console.log into results/session11/pod/;
#                   results/session11/pod/package_timing.json and package_manifest.json (every file's SHA-256 and size);
#                   then /root/eddm_s11/outputs/session11_pod_results.zip (results/session11/predictions/ and
#                   results/session11/pod/, at their repository paths) with /root/eddm_s11/outputs/SHA256SUMS.txt
#                   ("<SHA-256>  <bytes>  <name>"), and the zip checked (its CRCs, and every file against the manifest).
#                   It also runs before every stage has finished, and then says which have not (a partial package).
# Helpers, not stages (in the foreground, no lock, no OSF check):
#   upload_list     (the linked shell, from the repository) prints the files the pod needs, one path a line relative to
#                   the repository, for upload_to_pod.py --list; it complains on stderr, and exits 1, about a file that
#                   is missing; it runs no git command.
#   convert <records> <answers> <csv> [<summary json>]   the release's answers as a prediction CSV (the stages' own step)
# Uploads, from the repository root on the linked shell, each run again until it reports nothing left:
#   bash scripts/pod_session11.sh upload_list > /tmp/eddm_s11/upload_list.txt
#   EDDM_POD_TOKEN="$(cat <the pod's token file>)" python3 src/tools/upload_to_pod.py --url "$POD_URL" \
#       --driver /root/eddm_s11/repo/scripts/pod_session11.sh upload --local-root . --remote-root /root/eddm_s11/repo \
#       --list /tmp/eddm_s11/upload_list.txt
# Usage on the pod: bash /root/eddm_s11/repo/scripts/pod_session11.sh <stage>
# From the linked shell, upload_to_pod.py's run starts a stage and its log prints a stage's log; run accepts only the
# names in its DRIVER_COMMANDS, which hold prepare and package but not yet new_trials, ei_checks, pubmedqa_title,
# base_order and extractor: they are added there (as sessions 7 to 9 added their stages) before this driver is used.
# How the plan's open points are read here:
# - The prediction CSVs (CONTRACT.md: id,label,p0,p1,p2) hold the release's probabilities, the calibrated ones it writes,
#   in the question's order (EI: significantly increased, significantly decreased, no significant difference; PubMedQA:
#   yes, no, maybe), printed "%.9g" as the project's prediction files are, one row a record in the input file's order;
#   label is the record's "label" (its expected answer), or -1 when the record has none. A record the release answered
#   with an error has no row; it is counted, with its ID and the error's text, in the stage's timing file.
# - The release's answers file for an input is its chunks' answers joined in order, each as the release wrote it.
# - v0.5's times on the extracted prompts are the chunks' wall times, the release's loading of its models included.
# - The stage logs are copied into results/session11/pod/logs/ by package; console.log is the driver's own line for every
#   stage event, copied to results/session11/pod/console.log.
# - The OSF check reads the file's lines "link <address>" and "filed_utc <time>" with awk, before anything else the stage
#   does, so that it needs nothing installed; prepare is the only stage that runs before the filing.
# - Stages after prepare run with Hugging Face's offline switches on: they read only what prepare downloaded.
# Another module's command line used here: ORDER_CMD (contamination_session11.py order likelihoods).
BASE=${EDDM_S11_ROOT:-/root/eddm_s11}  # the pod's folder; EDDM_S11_ROOT only for a test run of this script off the pod
REPO=$BASE/repo
LOGS=$BASE/logs
LOCKS=$BASE/locks
DONE=$BASE/stage_done
HF=$BASE/hf
WORK=$BASE/work
OUTS=$BASE/outputs
RES=$REPO/results/session11
PRED=$RES/predictions
POD=$RES/pod
ANSWERS=$POD/answers
DATA=$REPO/data/processed/session11
RELEASE=$REPO/models/fiorillo_v0_5/release
BASE_MODEL=$HF/qwen3_4b_base
EXTRACTOR_MODEL=$HF/qwen3_4b_instruct_2507
QWEN_BASE_REPO=Qwen/Qwen3-4B-Base
QWEN_BASE_REV=906bfd4b4dc7f14ee4320094d8b41684abff8539
QWEN_INSTRUCT_REPO=Qwen/Qwen3-4B-Instruct-2507
QWEN_INSTRUCT_REV=cdbee75f17c01a7cc42f958dc650907174af0554
SUMS_SHA256=e4d5190ea789f8fdd70f0baaf4e05f2a9ab9a27a750eca5f39145b09ccddd44c     # FIXED INPUTS: SHA256SUMS.txt
PREDICT_SHA256=cbcc15277e5f468b66dc64e057423a8deaa68b5b23794b9481f1891b16b2027c  # FIXED INPUTS: predict_v0_5.py
N_ARTICLES=333
CHUNK=${EDDM_CHUNK:-250}
STOP_OSF=5
STAGES="prepare new_trials ei_checks pubmedqa_title base_order extractor package"
NEW_TRIALS="full:new_trials_full.jsonl title:new_trials_title.jsonl none:new_trials_none.jsonl abstract:new_trials_abstract.jsonl abstractarm:abstract_arm.jsonl"
EI_TEST_CHECKS="reversal pmcid doi abstract lower noparen"
EI_VALIDATION_CHECKS="deletion deletioncontrol"
# I-70's likelihoods (contamination_session11.py order likelihoods): it reads
# data/processed/session11/order/shards.json and writes results/session11/pod/order_likelihoods.json.
ORDER_CMD=(python3 src/eval/contamination_session11.py order likelihoods --base "$BASE_MODEL" --device cuda)
ORDER_OUT=$POD/order_likelihoods.json
PIP_PINS=("transformers==5.17.0" "tokenizers==0.23.2" "huggingface-hub==1.33.0" "hf-xet==1.6.0" "safetensors==0.8.0"
          "pyyaml==6.0.3" "scipy==1.17.1" "numpy==2.4.6" "accelerate==1.15.0" "laya==0.3.20" "requests==2.34.2")
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

say() { printf '%s  %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"; }
now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }

# ---------------------------------------------------------------- helpers that run before any stage

to_csv() {  # to_csv <records> <answers> <csv> [<summary json>]: the release's answers as a prediction CSV
  python3 - "$@" <<'PY'
import csv, json, sys
from pathlib import Path
records_path, answers_path, csv_path = (Path(a) for a in sys.argv[1:4])
summary_path = Path(sys.argv[4]) if len(sys.argv) > 4 else None
OPTIONS = {"evidence_effect": ["significantly increased", "significantly decreased", "no significant difference"],
           "pubmedqa_answer": ["yes", "no", "maybe"]}
recs, answers = [], {}
with open(records_path, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            r = json.loads(line)
            recs.append((r["id"], r.get("qid"), r.get("label")))
with open(answers_path, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            a = json.loads(line)
            if a.get("id") in answers:
                sys.exit(f"{answers_path}: the ID {a.get('id')} appears twice")
            answers[a.get("id")] = a
ids = [i for i, _, _ in recs]
missing = [i for i in ids if i not in answers]
unknown = sorted(set(answers) - set(ids))
if missing or unknown:
    sys.exit(f"{answers_path} does not answer {records_path}: {len(missing)} records without an answer, "
             f"{len(unknown)} answers for no record")
rows, errors = [], []
for i, qid, label in recs:
    a = answers[i]
    if "error" in a:
        errors.append({"id": i, "error": a["error"]})
        continue
    options = OPTIONS.get(a.get("qid"))
    if a.get("qid") != qid or options is None:
        sys.exit(f"{i}: answered as {a.get('qid')}, the record asks {qid}")
    probs = a.get("probabilities") or {}
    if set(probs) != set(options):
        sys.exit(f"{i}: the answer's options {sorted(probs)} are not {options}")
    rows.append([i, -1 if label is None else int(label)] + [f"{float(probs[o]):.9g}" for o in options])
csv_path.parent.mkdir(parents=True, exist_ok=True)
tmp = csv_path.with_name(csv_path.name + ".tmp")
with open(tmp, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "label", "p0", "p1", "p2"])
    w.writerows(rows)
tmp.replace(csv_path)
summary = {"records": len(recs), "rows": len(rows), "answered_with_an_error": len(errors), "errors": errors,
           "records_file": str(records_path), "answers_file": str(answers_path), "csv": str(csv_path)}
if summary_path is not None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
print(f"{csv_path.name}: {len(rows):,} rows for {len(recs):,} records; {len(errors):,} answered with an error")
PY
}

upload_list() {  # upload_list <repository root>: the files the pod needs, one path a line (upload_to_pod.py --list)
  local root="$1" paths p missing=0 sums=models/fiorillo_v0_5/release/SHA256SUMS.txt
  cd "$root" || return 1
  paths=$(
    printf '%s\n' scripts/pod_session11.sh
    find src -type f ! -path 'src/tests/*' ! -path 'src/vendor/*' ! -path '*/__pycache__/*' ! -name '*.pyc' | LC_ALL=C sort
    printf '%s\n' "$sums"
    if [ -f "$sums" ]; then awk 'NF >= 2 {name = $2; sub(/^\*/, "", name); print "models/fiorillo_v0_5/release/" name}' "$sums"; fi
    printf '%s\n' results/fiorillo_v0_5/fixed_versions.json results/session11/new_trials/manifest.json
    for pair in $NEW_TRIALS; do printf '%s\n' "data/processed/session11/${pair#*:}"; done
    printf '%s\n' data/processed/session11/checks/manifest.json data/processed/session11/order/shards.json \
      data/processed/session11/extractor/articles.jsonl data/processed/session11/extractor/whole_articles.jsonl
    if [ -d data/processed/session11/checks ]; then
      find data/processed/session11/checks -type f ! -name '*.tmp' | LC_ALL=C sort
    fi
  )
  paths=$(printf '%s\n' "$paths" | awk 'NF && !seen[$0]++')
  while IFS= read -r p; do
    if [ ! -f "$p" ]; then echo "upload_list: $p does not exist here" >&2; missing=1; fi
  done <<< "$paths"
  printf '%s\n' "$paths"
  return "$missing"
}

STAGE="${1:-}"
case "$STAGE" in
  upload_list) upload_list "$(dirname "$SELF")/.."; exit $? ;;
  convert)
    shift
    if [ "$#" -lt 3 ]; then echo "convert takes <records> <answers> <csv> [<summary json>]"; exit 1; fi
    to_csv "$@"
    exit $? ;;
esac
if [ -z "$STAGE" ] || [[ " $STAGES " != *" $STAGE "* ]]; then
  if [ -n "$STAGE" ]; then echo "unknown stage $STAGE"; fi
  awk 'NR > 1 && !/^#/ {exit} NR > 1 {print}' "$SELF"
  exit 1
fi
if [ -z "${EDDM_DETACHED:-}" ]; then
  mkdir -p "$LOGS"
  EDDM_DETACHED=1 nohup bash "$SELF" "$STAGE" >> "$LOGS/$STAGE.log" 2>&1 < /dev/null &
  echo "started $STAGE (process $!); log $LOGS/$STAGE.log"
  exit 0
fi
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$HF/cache"
mkdir -p "$LOGS" "$LOCKS" "$DONE" "$WORK"
console() { printf '%s  %s  %s\n' "$(now)" "$STAGE" "$*" >> "$LOGS/console.log"; }
exec 9> "$LOCKS/stage.lock"
if command -v flock > /dev/null 2>&1 && ! flock -n 9; then
  say "another stage is running (the lock $LOCKS/stage.lock is held); one stage runs at a time, so $STAGE does not start"
  console "refused: another stage is running"
  exit 1
fi
trap 'rc=$?; if [ "$rc" != 0 ]; then console "stopped (exit status $rc; log $LOGS/$STAGE.log)"; fi' EXIT
say "stage $STAGE started"

# ---------------------------------------------------------------- the checks every stage after prepare makes first

require_osf() {  # the registration's filing (Claude writes osf_filed.txt on the pod once docs/log.md records it)
  local f="$BASE/osf_filed.txt" link filed
  if [ ! -f "$f" ]; then
    say "STOP: $f is missing (the lines 'link <the registration's address>' and 'filed_utc <time>', written by Claude once docs/log.md records the filing); stage $STAGE does not run"
    exit "$STOP_OSF"
  fi
  link=$(awk '$1 == "link" && NF >= 2 {print $2; exit}' "$f")
  filed=$(awk '$1 == "filed_utc" && NF >= 2 {$1 = ""; sub(/^ +/, ""); print; exit}' "$f")
  if [ -z "$link" ] || [ -z "$filed" ]; then
    say "STOP: $f needs the lines 'link <the registration's address>' and 'filed_utc <time>'; stage $STAGE does not run"
    exit "$STOP_OSF"
  fi
  say "the registration: $link, filed $filed"
}

require_prepared() {
  if [ ! -f "$DONE/prepare.txt" ]; then
    say "prepare has not finished (no $DONE/prepare.txt); stage $STAGE does not run"
    exit 1
  fi
}

if [ "$STAGE" != prepare ]; then
  require_osf
  require_prepared
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
console "started"
now >> "$WORK/${STAGE}_attempts.txt"
cd "$REPO"
mkdir -p "$PRED" "$POD" "$ANSWERS" "$OUTS"

# ---------------------------------------------------------------- helpers of the stages

gpu_used_mib() {  # the GPU's used memory in MiB (a container may not list other processes, so memory is what is checked)
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' '
}

gpu_name() {
  nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -n 1 || true
}

gpu_alone() {  # stops unless the GPU's used memory is under 1,000 MiB (waits up to 5 minutes for a leaving process)
  local used waited=0
  used=$(gpu_used_mib)
  while [ "${used:-0}" -ge 1000 ]; do
    if [ "$waited" -ge 300 ]; then say "the GPU holds $used MiB; this stage runs alone on the GPU; stopping"; nvidia-smi; exit 1; fi
    sleep 15
    waited=$((waited + 15))
    used=$(gpu_used_mib)
  done
  say "GPU free: $used MiB used"
}

step_time() {  # step_time <file> <name> <start utc> <start epoch> <exit status> [<records>]: one line of times
  python3 - "$@" "$(now)" "$(date +%s.%N)" <<'PY'
import json, sys
args = sys.argv[1:]
path, name, start, t0, rc = args[:5]
records = int(args[5]) if len(args) == 8 else None
end, t1 = args[-2], args[-1]
line = {"name": name, "start_utc": start, "end_utc": end, "seconds": round(float(t1) - float(t0), 3), "exit_status": int(rc)}
if records is not None:
    line = {"chunk": name, "records": records, **{k: v for k, v in line.items() if k != "name"}}
with open(path, "a", encoding="utf-8") as f:
    f.write(json.dumps(line) + "\n")
PY
}

timed() {  # timed <name> <command...>: runs the command, its times in the stage's steps
  local name="$1" start t0 rc=0
  shift
  start=$(now)
  t0=$(date +%s.%N)
  "$@" || rc=$?
  step_time "$WORK/${STAGE}_steps.jsonl" "$name" "$start" "$t0" "$rc"
  return "$rc"
}

split_records() {  # split_records <records> <work folder> <chunk size>: the records in chunks, once (split.json)
  python3 - "$1" "$2" "$3" <<'PY'
import hashlib, json, sys
from pathlib import Path
records, work, size = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
data = records.read_bytes()
digest = hashlib.sha256(data).hexdigest()
meta = work / "split.json"
if meta.exists():
    old = json.loads(meta.read_text(encoding="utf-8"))
    if old["sha256"] != digest or old["chunk_size"] != size:
        sys.exit(f"{records} has changed since it was split into {work} (or the chunk size has); stopping")
    print(f"{records.name}: split before into {old['chunks']} chunks of up to {size} records")
    sys.exit(0)
# split at "\n" only: str.splitlines would also split at characters such as U+2028 inside a record's strings
lines = [line + "\n" for line in data.decode("utf-8").split("\n") if line.strip()]
work.mkdir(parents=True, exist_ok=True)
chunks = 0
for k in range(0, len(lines), size):
    chunks += 1
    (work / f"records_{chunks:04d}.jsonl").write_text("".join(lines[k:k + size]), encoding="utf-8")
meta.write_text(json.dumps({"records_file": str(records), "sha256": digest, "records": len(lines), "chunk_size": size,
                            "chunks": chunks}, indent=1) + "\n", encoding="utf-8")
print(f"{records.name}: {len(lines):,} records split into {chunks} chunks of up to {size}")
PY
}

chunk_done() {  # chunk_done <records chunk> <answers chunk>: true when the answers hold the chunk's IDs in order
  [ -f "$2" ] || return 1
  python3 - "$1" "$2" <<'PY'
import json, sys
def ids(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line).get("id"))
    return out
try:
    sys.exit(0 if ids(sys.argv[1]) == ids(sys.argv[2]) else 1)
except ValueError:
    sys.exit(1)
PY
}

run_release() {  # run_release <name> <records>: the release, unchanged, on the records, a chunk at a time; answers and CSV
  local stem="$1" records="$2" work="$WORK/$1" chunk answers k n start t0 rc
  if [ ! -f "$records" ]; then say "$records does not exist; stopping"; exit 1; fi
  mkdir -p "$work"
  split_records "$records" "$work" "$CHUNK"
  for chunk in "$work"/records_*.jsonl; do
    [ -e "$chunk" ] || continue  # an empty records file has no chunk
    k=$(basename "$chunk" .jsonl)
    k=${k#records_}
    answers="$work/answers_$k.jsonl"
    if chunk_done "$chunk" "$answers"; then continue; fi
    n=$(grep -c . "$chunk" || true)
    say "$stem: chunk $k ($n records); GPU memory used now: $(gpu_used_mib) MiB"
    start=$(now)
    t0=$(date +%s.%N)
    rc=0
    python3 "$RELEASE/predict_v0_5.py" --records "$chunk" --release "$RELEASE" --base "$BASE_MODEL" --device cuda \
      --out "$answers.part" || rc=$?
    step_time "$work/chunks.jsonl" "records_$k.jsonl" "$start" "$t0" "$rc" "$n"
    if [ "$rc" != 0 ]; then say "$stem: the release stopped on chunk $k (exit $rc); run the stage again to continue from it"; exit 1; fi
    mv "$answers.part" "$answers"
    if ! chunk_done "$chunk" "$answers"; then say "$stem: chunk $k's answers do not hold its records' IDs in order; stopping"; exit 1; fi
  done
  : > "$ANSWERS/$stem.jsonl.tmp"
  for answers in "$work"/answers_*.jsonl; do
    if [ -e "$answers" ]; then cat "$answers" >> "$ANSWERS/$stem.jsonl.tmp"; fi
  done
  mv "$ANSWERS/$stem.jsonl.tmp" "$ANSWERS/$stem.jsonl"
  to_csv "$records" "$ANSWERS/$stem.jsonl" "$PRED/$stem.csv" "$work/convert.json"
  echo "$stem" >> "$WORK/${STAGE}_runs.txt"
}

write_stage_timing() {  # results/session11/pod/<stage>_timing.json: attempts, steps, each input's chunks and conversion
  python3 - "$STAGE" "$WORK" "$POD/${STAGE}_timing.json" "$(gpu_name)" "$(now)" <<'PY'
import datetime, json, sys
from pathlib import Path
stage, work, out, gpu, end = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
def lines(path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]
def text_lines(path):
    return [x.strip() for x in path.read_text(encoding="utf-8").split("\n") if x.strip()] if path.exists() else []
attempts = text_lines(work / f"{stage}_attempts.txt")
runs = {}
for stem in dict.fromkeys(text_lines(work / f"{stage}_runs.txt")):
    d = work / stem
    chunks = lines(d / "chunks.jsonl")
    last = {}
    for c in chunks:
        if c["exit_status"] == 0:
            last[c["chunk"]] = c
    ok = list(last.values())
    seconds, records = sum(c["seconds"] for c in ok), sum(c["records"] for c in ok)
    runs[stem] = {"split": json.loads((d / "split.json").read_text(encoding="utf-8")) if (d / "split.json").exists() else None,
                  "chunk_runs": chunks, "records": records, "seconds": seconds,
                  "seconds_per_record": seconds / records if records else None,
                  "note": "each chunk's seconds include the release's own loading of its models",
                  "conversion": json.loads((d / "convert.json").read_text(encoding="utf-8")) if (d / "convert.json").exists() else None}
fmt = "%Y-%m-%dT%H:%M:%SZ"
span = None
if attempts:
    span = (datetime.datetime.strptime(end, fmt) - datetime.datetime.strptime(attempts[0], fmt)).total_seconds()
extra = work / f"{stage}_extra.json"
data = {"stage": stage, "plan": "docs/prompt_session11.md, THE POD (scripts/pod_session11.sh)", "attempts_utc": attempts,
        "start_utc": attempts[0] if attempts else None, "end_utc": end, "seconds_from_first_start": span, "gpu": gpu or None,
        "steps": lines(work / f"{stage}_steps.jsonl"), "runs": runs,
        "details": json.loads(extra.read_text(encoding="utf-8")) if extra.exists() else None}
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_name(out.name + ".tmp")
tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
tmp.replace(out)
print(f"{out.name} written: {len(runs)} inputs, {len(data['steps'])} steps, {len(attempts)} attempts")
PY
}

# ---------------------------------------------------------------- prepare's checks

check_uploads() {  # every uploaded file against /root/eddm_s11/uploads_manifest.json (upload_to_pod.py's form)
  python3 - "$BASE/uploads_manifest.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.exists():
    sys.exit(f"{path} does not exist: the uploads are made first, with upload_to_pod.py --driver (it writes this file)")
manifest = json.loads(path.read_text(encoding="utf-8"))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
bad, n = [], 0
for root, files in manifest["roots"].items():
    for rel, digest in files.items():
        n += 1
        p = Path(root) / rel
        if not p.exists() or sha(p) != digest:
            bad.append(str(p))
if bad:
    sys.exit(f"{len(bad)} uploaded files missing or changed, for example {bad[:5]}")
print(f"uploads present and checked: {n} files")
PY
}

check_gpu() {
  nvidia-smi
  python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA device'; print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__)"
}

download_model() {  # download_model <repository> <revision> <folder>: the model at its revision, then its REVISION.txt
  python3 - "$1" "$2" "$3" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev, out = sys.argv[1:4]
snapshot_download(repo, revision=rev, local_dir=out)
print(f"{repo} downloaded at {rev} into {out}")
PY
  printf 'revision %s\nrepository %s, downloaded with huggingface_hub snapshot_download at %s\n' "$2" "$1" "$(now)" > "$3/REVISION.txt"
}

check_models() {  # the base's weights against fixed_versions.json; the extractor's files' SHA-256 recorded
  python3 - results/fiorillo_v0_5/fixed_versions.json "$BASE_MODEL" "$QWEN_BASE_REV" "$EXTRACTOR_MODEL" "$QWEN_INSTRUCT_REPO" \
    "$QWEN_INSTRUCT_REV" "$WORK/prepare_extra.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
fixed_path, base, base_rev, ext, ext_repo, ext_rev, out = sys.argv[1:8]
fixed = json.loads(Path(fixed_path).read_text(encoding="utf-8"))["qwen3_4b_base"]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
if fixed["revision"] != base_rev:
    sys.exit(f"fixed_versions.json fixes revision {fixed['revision']}, the driver {base_rev}")
for name, want in fixed["weights"].items():
    p = Path(base) / name
    if not p.exists():
        sys.exit(f"{p} is missing")
    if p.stat().st_size != want["bytes"] or sha(p) != want["sha256"]:
        sys.exit(f"{name}: its size or SHA-256 differs from fixed_versions.json's")
for folder, rev in ((base, base_rev), (ext, ext_rev)):
    words = (Path(folder) / "REVISION.txt").read_text(encoding="utf-8").split()
    if len(words) < 2 or words[1] != rev:
        sys.exit(f"{folder}/REVISION.txt does not name revision {rev}")
files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(Path(ext).iterdir())
         if p.is_file() and p.name != "REVISION.txt"}
details = {"base_model": {"repository": "Qwen/Qwen3-4B-Base", "revision": base_rev, "folder": base,
                          "weights_checked_against": fixed_path, "weights": fixed["weights"]},
           "extractor_model": {"repository": ext_repo, "revision": ext_rev, "folder": ext, "files": files}}
Path(out).write_text(json.dumps(details, indent=1) + "\n", encoding="utf-8")
print(f"Qwen3-4B-Base at {base_rev}: its {len(fixed['weights'])} weight files as fixed_versions.json records them; "
      f"Qwen3-4B-Instruct-2507 at {ext_rev}: {len(files)} files recorded")
PY
}

check_release() {  # SHA256SUMS.txt's and predict_v0_5.py's own SHA-256, then every file SHA256SUMS.txt lists
  python3 - "$RELEASE" "$SUMS_SHA256" "$PREDICT_SHA256" <<'PY'
import hashlib, sys
from pathlib import Path
release, sums_want, predict_want = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
got = sha(release / "SHA256SUMS.txt")
if got != sums_want:
    sys.exit(f"SHA256SUMS.txt has SHA-256 {got}, not {sums_want} (FIXED INPUTS)")
got = sha(release / "predict_v0_5.py")
if got != predict_want:
    sys.exit(f"predict_v0_5.py has SHA-256 {got}, not {predict_want} (FIXED INPUTS)")
bad, n = [], 0
for line in (release / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    digest, name = line.split(None, 1)
    name = name.strip().lstrip("*")
    n += 1
    if not (release / name).exists() or sha(release / name) != digest:
        bad.append(name)
if bad:
    sys.exit(f"{len(bad)} release files differ from SHA256SUMS.txt: {bad[:5]}")
print(f"the release folder: {n} files as SHA256SUMS.txt lists them; SHA256SUMS.txt and predict_v0_5.py as FIXED INPUTS give them")
PY
}

check_inputs() {  # every input file against its manifest; the extractor's inputs and the order test's shards
  python3 - "$REPO" "$DATA" "$N_ARTICLES" "$NEW_TRIALS" "$EI_TEST_CHECKS" "$EI_VALIDATION_CHECKS" <<'PY'
import hashlib, json, re, sys
from pathlib import Path
repo, data, n_articles = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
new_trials = [p.split(":", 1)[1] for p in sys.argv[4].split()]
needed = ([f"checks/{i}/evidence_effect_test.jsonl" for i in sys.argv[5].split()]
          + [f"checks/{i}/evidence_effect_validation.jsonl" for i in sys.argv[6].split()]
          + ["checks/question/pubmedqa_answer_test.jsonl"])
HEX = re.compile(r"^[0-9a-f]{64}$")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
def count(p):
    with open(p, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())
problems, checked = [], 0
# the new trials' inputs against results/session11/new_trials/manifest.json (names relative to data/processed/session11/)
nt = json.loads((repo / "results/session11/new_trials/manifest.json").read_text(encoding="utf-8"))
for name in new_trials:
    want = nt["sha256"].get(name)
    p = data / name
    if want is None:
        problems.append(f"new_trials/manifest.json does not list {name}")
    elif not p.exists() or sha(p) != want:
        problems.append(f"{p} is missing or differs from new_trials/manifest.json")
    else:
        checked += 1
        print(f"{name}: {count(p):,} records, as new_trials/manifest.json gives it")
# the checks' inputs against data/processed/session11/checks/manifest.json, in any of the forms a manifest of
# "each file's SHA-256 and count" takes: {"files": {path: {"sha256", "count"}}}, {"files": {path: sha256}},
# {"sha256": {path: sha256}}, a list of {"path" or "file", "sha256", ...}, or {path: {...}} itself
cm = json.loads((data / "checks" / "manifest.json").read_text(encoding="utf-8"))
listed = {}
def add(path, v):
    if isinstance(v, str) and HEX.match(v):
        listed[path] = (v, None)
    elif isinstance(v, dict) and isinstance(v.get("sha256"), str) and HEX.match(v["sha256"]):
        n = next((v[k] for k in ("count", "records", "n", "rows", "lines") if isinstance(v.get(k), int)), None)
        listed[path] = (v["sha256"], n)
def walk_block(block):
    if isinstance(block, dict):
        for p, v in block.items():
            add(p, v)
    elif isinstance(block, list):
        for v in block:
            if isinstance(v, dict):
                p = v.get("path") or v.get("file") or v.get("name")
                if p:
                    add(p, v)
if isinstance(cm, dict):
    # checks_session11.py build writes {"files": {path: {"sha256", "count", ...}}} beside "inputs", the SHA-256 of the
    # sources it read on the Mac, which are not uploaded: only "files" is read when it is there
    for key in (("files",) if isinstance(cm.get("files"), dict) else ("sha256", "inputs")):
        walk_block(cm.get(key))
    if not listed:
        walk_block({p: v for p, v in cm.items() if p.endswith(".jsonl")})
else:
    walk_block(cm)
def where(rel):
    for base in (repo, data, data / "checks"):
        if (base / rel).exists():
            return (base / rel).resolve()
    return None
resolved = {}
for rel, (digest, n) in listed.items():
    p = where(rel)
    if p is None:
        problems.append(f"checks/manifest.json lists {rel}, which is not here")
        continue
    resolved[p] = rel
    if sha(p) != digest:
        problems.append(f"{rel} differs from checks/manifest.json")
    elif n is not None and count(p) != n:
        problems.append(f"{rel} holds {count(p)} records, checks/manifest.json says {n}")
    else:
        checked += 1
for rel in needed:
    p = (data / rel).resolve()
    if not p.exists():
        problems.append(f"{data / rel} is missing")
    elif p not in resolved:
        problems.append(f"checks/manifest.json does not list {rel}")
    else:
        print(f"{rel}: {count(p):,} records, as checks/manifest.json gives it")
# the extractor's inputs: the same articles, in the same order, in both files
def pmcids(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line)["pmcid"] for line in f if line.strip()]
a, w = data / "extractor" / "articles.jsonl", data / "extractor" / "whole_articles.jsonl"
if not a.exists() or not w.exists():
    problems.append("the extractor's articles.jsonl or whole_articles.jsonl is missing")
else:
    pa, pw = pmcids(a), pmcids(w)
    if len(pa) != n_articles or pa != pw:
        problems.append(f"the extractor's inputs hold {len(pa)} and {len(pw)} articles, not the same {n_articles}")
    else:
        print(f"the extractor's inputs: {n_articles} articles in both files, in the same order")
# the order test's shards
s = data / "order" / "shards.json"
try:
    json.loads(s.read_text(encoding="utf-8"))
    print(f"{s.name}: present and readable")
except (OSError, ValueError) as error:
    problems.append(f"{s} is missing or unreadable ({error})")
if problems:
    sys.exit("input check failed:\n  " + "\n  ".join(problems))
print(f"inputs checked: {checked} files against their manifests")
PY
}

# ---------------------------------------------------------------- the stages

case "$STAGE" in
  prepare)
    # the uploads, the release and the inputs first, so that a missing or changed file stops the stage before the
    # installs and the downloads
    timed uploads check_uploads
    timed release check_release
    timed inputs check_inputs
    timed gpu check_gpu
    timed installs python3 -m pip install -q "${PIP_PINS[@]}"
    python3 -c "import transformers, tokenizers, huggingface_hub, laya, numpy, scipy, torch; print('transformers', transformers.__version__, '| tokenizers', tokenizers.__version__, '| huggingface_hub', huggingface_hub.__version__, '| laya', laya.__version__, '| numpy', numpy.__version__, '| scipy', scipy.__version__, '| torch', torch.__version__)"
    timed download_base download_model "$QWEN_BASE_REPO" "$QWEN_BASE_REV" "$BASE_MODEL"
    timed download_extractor download_model "$QWEN_INSTRUCT_REPO" "$QWEN_INSTRUCT_REV" "$EXTRACTOR_MODEL"
    timed models check_models
    df -h "$BASE" | tail -n 1
    ;;
  new_trials)
    gpu_alone
    for pair in $NEW_TRIALS; do
      run_release "s9_ei_wavg_${pair%%:*}_evidence_effect_newtrials" "$DATA/${pair#*:}"
    done
    ;;
  ei_checks)
    gpu_alone
    for input in $EI_TEST_CHECKS; do
      run_release "s9_ei_wavg_${input}_evidence_effect_test" "$DATA/checks/$input/evidence_effect_test.jsonl"
    done
    for input in $EI_VALIDATION_CHECKS; do
      run_release "s9_ei_wavg_${input}_evidence_effect_validation" "$DATA/checks/$input/evidence_effect_validation.jsonl"
    done
    ;;
  pubmedqa_title)
    gpu_alone
    run_release s7_b3_question_pubmedqa_answer_test "$DATA/checks/question/pubmedqa_answer_test.jsonl"
    ;;
  base_order)
    gpu_alone
    timed likelihoods "${ORDER_CMD[@]}"
    if [ ! -s "$ORDER_OUT" ]; then say "$ORDER_OUT was not written; stopping"; exit 1; fi
    ;;
  extractor)
    gpu_alone
    timed extract python3 src/eval/extractor_session11.py extract --part generate --model "$EXTRACTOR_MODEL" --device cuda
    gpu_alone  # the extractor's process has ended, so v0.5 runs alone on the GPU
    run_release s9_ei_wavg_extracted_evidence_effect_test "$POD/extracted_prompts.jsonl"
    timed timing python3 src/eval/extractor_session11.py extract --part timing --model "$EXTRACTOR_MODEL" \
      --release-chunks "$WORK/s9_ei_wavg_extracted_evidence_effect_test/chunks.jsonl"
    ;;
  package)
    mkdir -p "$POD/logs"
    for f in "$LOGS"/*.log; do
      if [ -e "$f" ] && [ "$(basename "$f")" != console.log ]; then cp "$f" "$POD/logs/"; fi
    done
    if [ -f "$LOGS/console.log" ]; then cp "$LOGS/console.log" "$POD/console.log"; fi
    write_stage_timing
    python3 - "$REPO" "$OUTS" "$DONE" <<'PY'
import datetime, hashlib, json, sys, zipfile
from pathlib import Path
repo, outs, done = (Path(a) for a in sys.argv[1:4])
REL = "results/session11"
NAME = "session11_pod_results.zip"
GPU_STAGES = ("new_trials", "ei_checks", "pubmedqa_title", "base_order", "extractor")
def sha(data):
    return hashlib.sha256(data).hexdigest()
files = sorted(p for sub in ("predictions", "pod") for p in (repo / REL / sub).rglob("*")
               if p.is_file() and not p.name.endswith((".tmp", ".part")) and p.name != "package_manifest.json")
stages = {p.stem: p.read_text(encoding="utf-8").strip() for p in sorted(done.glob("*.txt"))}
manifest = {"plan": "docs/prompt_session11.md, THE POD (package)",
            "written_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "stages_finished": stages, "not_finished": [s for s in GPU_STAGES if s not in stages],
            "files": {str(p.relative_to(repo)): {"sha256": sha(p.read_bytes()), "bytes": p.stat().st_size} for p in files}}
mpath = repo / REL / "pod" / "package_manifest.json"
mpath.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
outs.mkdir(parents=True, exist_ok=True)
tmp = outs / (NAME + ".tmp")
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files + [mpath]:
        z.write(p, str(p.relative_to(repo)))
tmp.replace(outs / NAME)
zip_path = outs / NAME
digest = sha(zip_path.read_bytes())
(outs / "SHA256SUMS.txt").write_text(f"{digest}  {zip_path.stat().st_size}  {NAME}\n", encoding="utf-8")
problems = []
with zipfile.ZipFile(zip_path) as z:
    bad = z.testzip()
    if bad:
        problems.append(f"{bad} fails its CRC check")
    names = set(z.namelist())
    for rel, want in manifest["files"].items():
        if rel not in names:
            problems.append(f"missing from the zip: {rel}")
        elif sha(z.read(rel)) != want["sha256"]:
            problems.append(f"{rel}: its SHA-256 in the zip differs from the manifest's")
print(f"{NAME}: {len(manifest['files']) + 1} files, {zip_path.stat().st_size:,} bytes, SHA-256 {digest} (SHA256SUMS.txt)")
if manifest["not_finished"]:
    print("PARTIAL PACKAGE: these stages have not finished: " + ", ".join(manifest["not_finished"]))
if problems:
    print("PACKAGE CHECK FAILED:\n  " + "\n  ".join(problems))
    sys.exit(1)
print("PACKAGE CHECK PASSED: the zip's CRCs, and every file against package_manifest.json")
PY
    ;;
  *)
    echo "unknown stage $STAGE"; exit 1 ;;
esac
if [ "$STAGE" != package ]; then write_stage_timing; fi
now > "$DONE/$STAGE.txt"
console "finished"
say "stage $STAGE finished"
