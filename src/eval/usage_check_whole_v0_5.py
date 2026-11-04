"""Session 11's usage check from whole articles (docs/prompt_session11.md, THE USAGE CHECK FROM WHOLE ARTICLES; I-146;
step 7): build, check and compare.

Session 10's usage check (src/eval/usage_check_v0_5.py; its last run, correction 9's fourth, by scripts/fix_release_v0_5.sh)
gave the release the inputs that v0.5's evaluated predictions read, articles already cut by session 9's selection. This
check gives the release what a user gives it: each of the same 60 Evidence Inference test prompts with its article's whole
text from EI's raw files in place of the cut text, so that the release's own passage selection does the cutting. The
release's predict_v0_5.py runs unchanged on the Mac, as session 10's script ran it (scripts/usage_check_whole_v0_5.sh),
and its answers are compared with the evaluated predictions by session 10's verdict rules for Evidence Inference.

Subcommands:
  build    (the linked shell or the Mac, the script's step 2; no tokenizer) the 60 IDs of
           results/fiorillo_v0_5/usage_check/ids.json (session 10's usage check), in its order, each record copied from
           that file's own record file for Evidence Inference (checked against its SHA-256 and IDs there) with
           state.article replaced by the article's whole text, EI's raw file data/raw/evidence_inference/annotations/
           txt_files/PMC<digits>.txt read whole (each raw file checked against data/raw/evidence_inference/
           download_progress.json, which records EI's files at the fixed commit); every other field kept. Writes
           data/processed/session11/usage_check_evidence_effect_whole_records.jsonl and
           results/session11/usage_check_whole/ids.json (the IDs, every input's SHA-256, each raw file's SHA-256 and the
           records file's). Both are written once: run again, build checks the records it would write against ids.json
           and writes nothing new (a missing records file is written again and must give the same SHA-256).
  check    (the script's step 2) 0 when the records file matches ids.json (SHA-256 and IDs), 1 otherwise.
  compare  (the Mac, the script's step 4) the answers (answers_evidence_effect.jsonl) beside the evaluated file,
           record by record, by session 10's rules; results/session11/usage_check_whole/usage_check.json, with the run's
           device, times and seconds per record (from run_evidence_effect.log), the versions of Python, torch,
           transformers, xgboost and catboost, the release's two fixed SHA-256 values as found, and every record that
           failed. Exit status 0 for PASS, 1 for FAIL.

The verdict, session 10's for Evidence Inference (src/eval/usage_check_v0_5.py's compare_question, whose rules this module
applies unchanged): PASS when (a) on every record whose evaluated top probability is at least 0.6 the released top answer
is the evaluated one and (b) the mean absolute difference over all records and answers is at most 0.02. Records whose
evaluated top probability is below 0.6 are listed with both answers and do not count against (a). A record answered with
an error, or not answered, is a failure, and a question with a failure does not pass.

How the plan's open points are read here:
- "Each with its article's whole text from EI's raw files in place of the cut text": the records are those session 10's
  ids.json names for Evidence Inference (its records_file), each with only state.article replaced, so that the prompt's
  three texts, its ID and its group are exactly those of session 10's check. The raw text is read as
  src/tasks/evidence_inference.py's article_text reads it (Path.read_text in UTF-8, whole, nothing removed); its
  SHA-256 is taken on the file's bytes.
- The evaluated file is the one session 10's ids.json names (results/fiorillo_v0_5/predictions/
  s9_ei_wavg_evidence_effect_test.csv, v0.5's calibrated test predictions), checked against the SHA-256 recorded there.
- The records file goes under data/processed/session11/ (git ignores data/, and the records hold EI's article texts),
  beside the step's other inputs, as session 10 wrote its records under data/processed/session10/; ids.json, the answers,
  the run's log and usage_check.json go to results/session11/usage_check_whole/, as session 10's went to its folder.
- The run (scripts/usage_check_whole_v0_5.sh) is session 10's fourth run's: uv run with xgboost 3.2.0 and catboost 1.2.10
  added, Python's fault handler on, --device auto, and once more with --device cpu after an out-of-memory error on the
  Mac's GPU; the log carries the same "usage_check <key>: <value>" lines, which compare reads (each key's last value).
- A finished run (usage_check.json written) is not run again. An attempt that stopped before compare leaves its log and
  answers; the script moves both, unchanged, into attempt_<UTC time>/ beside them and runs again, so nothing is lost.

Usage: python3 src/eval/usage_check_whole_v0_5.py build | check     (the linked shell or the Mac, the project folder)
       uv run --with xgboost==3.2.0 --with catboost==1.2.10 python src/eval/usage_check_whole_v0_5.py compare   (the Mac)
"""
import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = "docs/prompt_session11.md, THE USAGE CHECK FROM WHOLE ARTICLES (I-146)"
EI = "evidence_effect"
FIRST_IDS = "results/fiorillo_v0_5/usage_check/ids.json"
OUT_DIR = "results/session11/usage_check_whole"
RECORDS = "data/processed/session11/usage_check_evidence_effect_whole_records.jsonl"
RAW = "data/raw/evidence_inference"
RAW_TXT = "annotations/txt_files"
RAW_PROGRESS = "download_progress.json"
RELEASE = "models/fiorillo_v0_5/release"
SUMS_SHA256 = "e4d5190ea789f8fdd70f0baaf4e05f2a9ab9a27a750eca5f39145b09ccddd44c"  # FIXED INPUTS
PREDICT_SHA256 = "cbcc15277e5f468b66dc64e057423a8deaa68b5b23794b9481f1891b16b2027c"  # FIXED INPUTS
N_EI = 60
CONFIDENT = 0.6
MEAN_LIMIT = 0.02
VERSIONS = ("torch", "transformers", "xgboost", "catboost")
RULES = {
    EI: ("PASS when (a) on every record whose evaluated top probability is at least 0.6 the released top answer is the "
         "evaluated one and (b) the mean absolute difference over all records and answers is at most 0.02"),
    "all": "a record answered with an error, or not answered, is a failure; the check PASSES when the question passes",
}
LOG_KEY = re.compile(r"usage_check (question|records|mode|device_requested|device_resolved|start_utc|end_utc|exit_status|"
                     r"out_of_memory): ?(.*)$")


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def record_lines(path):
    """{id: (qid, the record's line as bytes, ending in a newline)} of a JSON Lines records file, in its order."""
    out = {}
    with open(path, "rb") as f:
        for raw in f:
            if not raw.strip():
                continue
            r = json.loads(raw)
            if r["id"] in out:
                raise SystemExit(f"{path}: the ID {r['id']} appears twice")
            out[r["id"]] = (r.get("qid"), raw if raw.endswith(b"\n") else raw + b"\n")
    return out


def evaluated_rows(path):
    """The IDs in the file's order and {id: (label, [p0, p1, p2])} (session 10's reader)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    order, out = [], {}
    for r in rows:
        i = r["id"]
        if i in out:
            raise SystemExit(f"{path}: the ID {i} appears twice")
        out[i] = (int(r["label"]), [float(r["p0"]), float(r["p1"]), float(r["p2"])])
        order.append(i)
    return order, out


# ---------------------------------------------------------------- build and check

def with_whole_article(line, text):
    """A record's line with state.article replaced by the whole text, every other field kept (ei_session9.with_article's
    form: json.dumps with ensure_ascii False, then a newline)."""
    rec = json.loads(line)
    rec["state"]["article"] = text
    return json.dumps(rec, ensure_ascii=False) + "\n"


def whole_records(root=ROOT, first_ids=FIRST_IDS, raw=RAW, n=N_EI):
    """(the records file's bytes, the facts ids.json records) for the 60 prompts with their whole articles."""
    root = Path(root)
    first = json.loads((root / first_ids).read_text(encoding="utf-8"))
    q = first["questions"][EI]
    ids = list(q["ids"])
    if n is not None and len(ids) != n:
        raise SystemExit(f"{first_ids} lists {len(ids)} Evidence Inference IDs, not {n}")
    src = root / q["records_file"]
    got = sha256_file(src)
    if got != q["records_file_sha256"]:
        raise SystemExit(f"{q['records_file']} has SHA-256 {got}, not the {q['records_file_sha256']} {first_ids} gives")
    lines = record_lines(src)
    if list(lines) != ids:
        raise SystemExit(f"{q['records_file']} does not hold {first_ids}'s IDs in its order")
    ev = root / q["evaluated"]
    ev_sha = sha256_file(ev)
    if ev_sha != q["evaluated_sha256"]:
        raise SystemExit(f"{q['evaluated']} has SHA-256 {ev_sha}, not the {q['evaluated_sha256']} {first_ids} gives")
    progress = json.loads((root / raw / RAW_PROGRESS).read_text(encoding="utf-8")).get("files", {})
    out, raw_sha = [], {}
    for i in ids:
        qid, line = lines[i]
        if qid != EI:
            raise SystemExit(f"{q['records_file']}: {i} is not an {EI} record")
        rec = json.loads(line)
        p = str(rec["group"]["pmcid"]).removeprefix("PMC")
        rel = f"{RAW_TXT}/PMC{p}.txt"
        data = (root / raw / rel).read_bytes()
        digest = sha256_bytes(data)
        want = (progress.get(rel) or {}).get("sha256")
        if digest != want:
            raise SystemExit(f"{raw}/{rel} has SHA-256 {digest}, not the {want} that {raw}/{RAW_PROGRESS} records")
        raw_sha[f"PMC{p}"] = digest
        out.append(with_whole_article(line, (root / raw / rel).read_text(encoding="utf-8")))
    body = "".join(out).encode("utf-8")
    facts = {"n": len(ids), "draw": f"the {len(ids)} Evidence Inference IDs of {first_ids} (session 10's usage check), "
                                    "in the same order",
             "ids": ids, "records_source": q["records_file"], "records_source_sha256": got,
             "article": f"the whole text of EI's raw file, {raw}/{RAW_TXT}/PMC<digits>.txt, in place of the cut text",
             "raw_texts_sha256": raw_sha, "raw_texts_checked_against": f"{raw}/{RAW_PROGRESS}",
             "evaluated": q["evaluated"], "evaluated_sha256": ev_sha,
             "records_file": RECORDS, "records_file_sha256": sha256_bytes(body)}
    return body, facts


def build(root=ROOT, first_ids=FIRST_IDS, raw=RAW, n=N_EI):
    root = Path(root)
    body, facts = whole_records(root, first_ids, raw, n)
    ids_path = root / OUT_DIR / "ids.json"
    rec_path = root / RECORDS
    if ids_path.exists():
        old = json.loads(ids_path.read_text(encoding="utf-8"))["questions"][EI]
        if old["records_file_sha256"] != facts["records_file_sha256"] or old["ids"] != facts["ids"]:
            raise SystemExit(f"{OUT_DIR}/ids.json exists, and the records built now differ from those it lists; it is "
                             "written once (tell Claude)")
        if rec_path.exists() and sha256_file(rec_path) == facts["records_file_sha256"]:
            print(f"{RECORDS}: built before, as {OUT_DIR}/ids.json lists it ({facts['n']} records)", flush=True)
            return facts
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = rec_path.with_name(rec_path.name + ".tmp")
    tmp.write_bytes(body)
    tmp.replace(rec_path)
    if not ids_path.exists():
        write_json(ids_path, {"plan": PLAN, "written_utc": now(), "from": first_ids, "run_order": [EI],
                              "questions": {EI: facts}})
        print(f"wrote {OUT_DIR}/ids.json", flush=True)
    print(f"{EI}: {facts['n']} records written to {RECORDS}", flush=True)
    return facts


def check_records(root=ROOT):
    """0 when the records file matches ids.json (SHA-256 and IDs), 1 otherwise (the script's step 2)."""
    root = Path(root)
    path = root / OUT_DIR / "ids.json"
    if not path.exists():
        print(f"{OUT_DIR}/ids.json is missing", flush=True)
        return 1
    q = json.loads(path.read_text(encoding="utf-8"))["questions"][EI]
    f = root / q["records_file"]
    if not f.exists():
        print(f"{q['records_file']}: missing", flush=True)
        return 1
    got = sha256_file(f)
    try:
        ids = list(record_lines(f))
    except (ValueError, KeyError, TypeError, SystemExit) as error:
        print(f"{q['records_file']}: not a records file ({type(error).__name__}: {error})", flush=True)
        return 1
    if got != q["records_file_sha256"] or ids != q["ids"]:
        print(f"{q['records_file']}: SHA-256 {got}, ids.json has {q['records_file_sha256']}"
              + ("" if ids == q["ids"] else "; its IDs differ from ids.json's"), flush=True)
        return 1
    print(f"{q['records_file']}: OK ({len(ids):,} records)", flush=True)
    return 0


# ---------------------------------------------------------------- compare (session 10's rules)

def read_answers(path):
    """{id: answer} from predict_v0_5.py's JSON Lines output; {} when the file is missing or empty."""
    out = {}
    path = Path(path)
    if not path.exists():
        return out
    for line in open(path, encoding="utf-8"):
        if line.strip():
            a = json.loads(line)
            out[a.get("id")] = a
    return out


def argmax(values):
    best = 0
    for k in range(1, len(values)):
        if values[k] > values[best]:
            best = k
    return best


def compare_question(qid, ids, evaluated, answers):
    """Session 10's record-by-record comparison of an Evidence Inference question and its verdict (the rules of
    src/eval/usage_check_v0_5.py's compare_question for Evidence Inference, unchanged)."""
    failures, row_max, diffs, below, changed_confident = [], [], [], [], []
    options = None
    for i in ids:
        label, ep = evaluated[i]
        a = answers.get(i)
        if a is None:
            failures.append({"id": i, "reason": "not answered"})
            continue
        if "error" in a:
            failures.append({"id": i, "reason": f"answered with an error: {a['error']}"})
            continue
        if a.get("qid") != qid:
            failures.append({"id": i, "reason": f"answered as {a.get('qid')}, not {qid}"})
            continue
        probs = a.get("probabilities")
        if not isinstance(probs, dict) or len(probs) != 3:
            failures.append({"id": i, "reason": "the answer does not hold three probabilities"})
            continue
        if options is None:
            options = list(probs)
        rp = [float(v) for v in probs.values()]
        if not all(math.isfinite(v) for v in rp):
            failures.append({"id": i, "reason": "a probability is not finite"})
            continue
        d = [abs(x - y) for x, y in zip(rp, ep)]
        diffs.extend(d)
        row_max.append(max(d))
        top_e, top_r = argmax(ep), argmax(rp)
        if ep[top_e] < CONFIDENT:
            below.append({"id": i, "evaluated_top": top_e, "released_top": top_r, "same": top_e == top_r,
                          "evaluated_top_probability": ep[top_e], "evaluated": ep, "released": rp})
        elif top_e != top_r:
            changed_confident.append({"id": i, "evaluated_top": top_e, "released_top": top_r,
                                      "evaluated_top_probability": ep[top_e], "evaluated": ep, "released": rp})
    answered = len(row_max)
    mean = sum(diffs) / len(diffs) if diffs else None
    largest = max(row_max) if row_max else None
    crit_a = not changed_confident
    crit_b = mean is not None and mean <= MEAN_LIMIT
    out = {"n": len(ids), "answered": answered, "failures": failures, "options": options,
           "largest_absolute_difference": largest, "mean_absolute_difference": mean, "rule": RULES[EI],
           "top_answer_changed_at_0_6_or_more": changed_confident, "evaluated_top_probability_below_0_6": below,
           "below_0_6_count": len(below), "below_0_6_top_changed": sum(1 for b in below if not b["same"]),
           "criterion_a": "PASS" if crit_a else "FAIL", "criterion_b": "PASS" if crit_b else "FAIL"}
    out["verdict"] = "PASS" if (not failures and answered == len(ids) and crit_a and crit_b) else "FAIL"
    return out


def read_log(path):
    """The keys the script writes (lines "usage_check <key>: <value>", also after other text on a line, as a fault
    handler's report can leave it); each key's last value, so that a run made again on the CPU replaces the first run's
    device and times; None when the log is missing."""
    path = Path(path)
    if not path.exists():
        return None
    out = {"rerun_on_cpu": False}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = LOG_KEY.search(line.rstrip("\n"))
        if not m:
            continue
        if m.group(1) == "out_of_memory":
            out["rerun_on_cpu"] = True
            out["out_of_memory"] = m.group(2).strip()
        else:
            out[m.group(1)] = m.group(2).strip()
    return out


def parse_utc(text):
    return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def versions():
    out = {"python": platform.python_version()}
    for name in VERSIONS:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def compare(root=ROOT):
    root = Path(root)
    out_dir = root / OUT_DIR
    ids_json = json.loads((out_dir / "ids.json").read_text(encoding="utf-8"))
    q = ids_json["questions"][EI]
    _, evaluated = evaluated_rows(root / q["evaluated"])
    missing = [i for i in q["ids"] if i not in evaluated]
    if missing:
        raise SystemExit(f"{q['evaluated']} lacks {len(missing)} of the sample's IDs")
    result = {"plan": PLAN, "written_utc": now(), "rules": RULES, "versions": versions(), "questions": {}}
    sums, predict = root / RELEASE / "SHA256SUMS.txt", root / RELEASE / "predict_v0_5.py"
    result["release"] = {"folder": RELEASE,
                         "SHA256SUMS.txt_sha256": sha256_file(sums) if sums.exists() else None,
                         "predict_v0_5.py_sha256": sha256_file(predict) if predict.exists() else None,
                         "fixed_inputs": {"SHA256SUMS.txt": SUMS_SHA256, "predict_v0_5.py": PREDICT_SHA256}}
    answers_path = out_dir / f"answers_{EI}.jsonl"
    block = compare_question(EI, q["ids"], evaluated, read_answers(answers_path))
    block.update({"evaluated": q["evaluated"], "records_file": q["records_file"],
                  "answers_file": f"{OUT_DIR}/answers_{EI}.jsonl",
                  "answers_sha256": sha256_file(answers_path) if answers_path.exists() else None})
    log = read_log(out_dir / f"run_{EI}.log")
    if log is None:
        block["run"] = None
    else:
        seconds = None
        if log.get("start_utc") and log.get("end_utc"):
            seconds = (parse_utc(log["end_utc"]) - parse_utc(log["start_utc"])).total_seconds()
        block["run"] = {"log": f"{OUT_DIR}/run_{EI}.log", "mode": log.get("mode"),
                        "device_requested": log.get("device_requested"), "device": log.get("device_resolved"),
                        "rerun_on_cpu": log["rerun_on_cpu"], "start_utc": log.get("start_utc"),
                        "end_utc": log.get("end_utc"), "exit_status": log.get("exit_status"), "seconds": seconds,
                        "seconds_per_record": (seconds / len(q["ids"])) if seconds is not None else None}
    result["questions"][EI] = block
    result["verdict"] = block["verdict"]
    write_json(out_dir / "usage_check.json", result)
    print(f"{EI}: {block['verdict']} ({block['answered']:,} of {block['n']:,} answered; largest absolute difference "
          f"{block['largest_absolute_difference']}; mean {block['mean_absolute_difference']})", flush=True)
    print(f"the usage check from whole articles: {result['verdict']} ({OUT_DIR}/usage_check.json)", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("build", "check", "compare"))
    parser.add_argument("--root", type=Path, default=ROOT, help="the project folder (default: this file's)")
    args = parser.parse_args(argv)
    if args.command == "build":
        build(args.root)
        return 0
    if args.command == "check":
        return check_records(args.root)
    return 0 if compare(args.root)["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
