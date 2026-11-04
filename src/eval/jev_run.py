"""The Jev client for session 6 (docs/prompt_session6.md, steps 2, 7, 8 and 9).

Every request asks one named question (named by its qid) about one record's state: POST <base-url>/v1/systemone with the
body {"model": "jev-1.13.0", "state": <the record's state, unchanged>, "questions": {<qid>: <wording>}}. The wordings are
in src/configs/jev_questions_session6.yaml. Responses are appended to data/jev/<stage>_<split>_<wording>_<qid>.jsonl as
they arrive (ignored by git), which is also the resume point.

Subcommands:
  check        the records' SHA-256 values against results/public_v0/checksums.json, and base against the question bank
  plan         a stage's requests without sending anything: count, characters and projected cost
  run          send a stage's requests: pilot (the first 20 calibrate items of each question's validation split, base
               wording), validation (the three wordings on every validation record sent) or test (the chosen wording, and
               base if it was not chosen); at most 10 requests a second and 8 in flight; stops at the $5 cap
  choose       after the validation stage: the wording rule, temperatures, decision weights, the validation predictions
               and results/jev_head_to_head/jev_choice.json
  predictions  after the test stage: the test predictions (session 4's format)

The key is read only from the environment variable TYPESAFE_API_KEY, and only by run. It is never printed, logged or
written, and it is removed from any error text before printing. --base-url and --root exist for the tests.

Usage: python src/eval/jev_run.py check | plan --stage S | run --stage S | choose | predictions
"""
import argparse
import concurrent.futures as cf
import csv
import datetime
import hashlib
import io
import json
import os
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import yaml

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
sys.path.insert(0, str(SRC / "eval"))

MODEL = "jev-1.13.0"
BASE_URL = "https://api.typesafe.ai"
PRICE_PER_TOKEN = 0.042 / 1_000_000
CAP = 5.0
QIDS = ("pubmedqa_answer", "readmit_window")
WORDINGS = ("base", "w1", "w2")
STAGES = ("pilot", "validation", "test")
PILOT_N = 20
# correction 3: Jev reports each probability to two decimals, so the reported values can sum to 1 +/- 0.005 per option,
# and a probability under 0.005 is reported as 0; a reported 0 is read as 0.0025, the middle of the values that round to 0
ROUNDING = 0.005
ZERO_READ = 0.0025
MAX_RPS, MAX_IN_FLIGHT = 10.0, 8
TOKENS_PER_CHAR_BEFORE_PILOT = 0.25
RATE_TRIES, OTHER_RETRIES, FAILURES_IN_A_ROW = 6, 3, 20
MAX_CSV_BYTES = 1_000_000
KEY_ENV = "TYPESAFE_API_KEY"
MIN_KEY_CHARS = 20  # API keys are long random strings; a shorter value is a typing or pasting mistake


class Stop(Exception):
    """A condition that stops the command: a refused key, a request that failed validation, another model, an answer that
    fails a check, the cap, too many failures in a row, or a missing input."""


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Paths:
    def __init__(self, root=ROOT):
        root = Path(root)
        self.records = root / "data" / "processed" / "public"
        self.checksums = root / "results" / "public_v0" / "checksums.json"
        self.bank = root / "src" / "questions" / "public_v0.yaml"
        self.questions = root / "src" / "configs" / "jev_questions_session6.yaml"
        self.raw = root / "data" / "jev"
        self.results = root / "results" / "jev_head_to_head"
        self.calls = self.results / "calls"
        self.predictions = self.results / "predictions"
        self.cost = self.results / "cost.json"
        self.choice = self.results / "jev_choice.json"
        self.testpreds_log = self.results / "testpreds_log.json"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_questions(paths):
    return yaml.safe_load(paths.questions.read_text(encoding="utf-8"))["questions"]


def check(paths):
    sums = json.loads(paths.checksums.read_text(encoding="utf-8"))
    for qid in QIDS:
        for split in ("validation", "test"):
            name = f"{qid}_{split}.jsonl"
            got = sha256(paths.records / name)
            if got != sums.get(name):
                raise Stop(f"{name}: SHA-256 {got} is not the one in results/public_v0/checksums.json")
    bank = yaml.safe_load(paths.bank.read_text(encoding="utf-8"))["questions"]
    ours = load_questions(paths)
    for qid in QIDS:
        if ours[qid]["base"] != bank[qid]:
            raise Stop(f"{qid}: base in {paths.questions.name} is not the question bank's entry")
        for w in WORDINGS:
            q = ours[qid][w]
            if q["type"] != bank[qid]["type"]:
                raise Stop(f"{qid} {w}: type {q['type']} is not the bank's {bank[qid]['type']}")
            if q["type"] == "choice" and list(q["criteria"]) != list(bank[qid]["criteria"]):
                raise Stop(f"{qid} {w}: options {list(q['criteria'])} are not the bank's, in its order")
            if q["type"] == "score" and len(q["criteria"]) != len(bank[qid]["criteria"]):
                raise Stop(f"{qid} {w}: {len(q['criteria'])} levels, not the bank's {len(bank[qid]['criteria'])}")
    print("records match results/public_v0/checksums.json; base matches the question bank; every wording keeps the bank's options")


def split_records(paths, qid, split):
    rows = read_jsonl(paths.records / f"{qid}_{split}.jsonl")
    return [r for r in rows if r.get("calibrate", True)] if split == "validation" else rows


def chosen_wordings(paths):
    choice = json.loads(paths.choice.read_text(encoding="utf-8"))
    return {qid: choice["questions"][qid]["chosen"] for qid in QIDS}


def stage_requests(paths, stage, chosen=None):
    """[(split, wording, qid, record)] in a fixed order."""
    out = []
    if stage == "pilot":
        for qid in QIDS:
            out += [("validation", "base", qid, r) for r in split_records(paths, qid, "validation")[:PILOT_N]]
    elif stage == "validation":
        for qid in QIDS:
            rows = split_records(paths, qid, "validation")
            for w in WORDINGS:
                out += [("validation", w, qid, r) for r in rows]
    elif stage == "test":
        chosen = chosen or chosen_wordings(paths)
        for qid in QIDS:
            rows = split_records(paths, qid, "test")
            for w in [chosen[qid]] + (["base"] if chosen[qid] != "base" else []):
                out += [("test", w, qid, r) for r in rows]
    else:
        raise Stop(f"unknown stage {stage}")
    return out


def raw_path(paths, stage, split, wording, qid):
    return paths.raw / f"{stage}_{split}_{wording}_{qid}.jsonl"


def answered(paths, split, wording, qid):
    """{record id: response line} from every stage's file for this split, wording and question (the pilot's validation
    answers count for the validation stage)."""
    got = {}
    for stage in STAGES:
        path = raw_path(paths, stage, split, wording, qid)
        if path.exists():
            for line in read_jsonl(path):
                got.setdefault(line["id"], line)
    return got


def all_lines(paths):
    lines = []
    if paths.raw.exists():
        for path in sorted(paths.raw.glob("*.jsonl")):
            lines += read_jsonl(path)
    return lines


def chars(record, question):
    return len(json.dumps(record["state"], ensure_ascii=False)) + len(json.dumps(question, ensure_ascii=False))


def tokens_per_char(paths):
    if paths.cost.exists():
        value = json.loads(paths.cost.read_text(encoding="utf-8")).get("tokens_per_char")
        if value:
            return float(value)
    return TOKENS_PER_CHAR_BEFORE_PILOT


def spent(paths):
    return sum((line.get("input_tokens") or 0) for line in all_lines(paths)) * PRICE_PER_TOKEN


def request_body(record, qid, question):
    return {"model": MODEL, "state": record["state"], "questions": {qid: question}}


def parse_answer(resp, qid, question):
    """The probabilities in the wording's option order, checked; stops the run on anything unexpected."""
    if resp.get("model") != MODEL:
        raise Stop(f"the response names the model {resp.get('model')!r}, not {MODEL}")
    ans = (resp.get("answers") or {}).get(qid)
    if not isinstance(ans, dict) or ans.get("type") != question["type"]:
        raise Stop(f"the response has no {question['type']} answer named {qid}")
    probs = ans.get("probabilities")
    if not isinstance(probs, dict):
        raise Stop(f"the {qid} answer has no probabilities")
    crit = question["criteria"]
    if question["type"] == "choice":
        options = list(crit)
        if set(probs) != set(options):
            raise Stop(f"choice probabilities are given for {sorted(probs)}, not the options {options}")
        p = [float(probs[o]) for o in options]
        answer = ans.get("choice")
    else:
        n = len(crit)
        legend = ans.get("legend")
        if legend is not None:
            if isinstance(legend, dict) and set(legend) == {str(i) for i in range(n)}:
                listed = [legend[str(i)] for i in range(n)]
            elif isinstance(legend, list) and len(legend) == n:
                listed = legend
            else:
                raise Stop(f"the score legend has an unexpected form (keys {sorted(legend) if isinstance(legend, dict) else len(legend)})")
            if [str(x).strip() for x in listed] != [c.strip() for c in crit]:
                raise Stop("the score legend does not list the wording's criteria in order")
        levels = [str(i) for i in range(n)]
        if set(probs) == set(levels):
            p = [float(probs[k]) for k in levels]
        elif set(probs) == set(crit):
            p = [float(probs[c]) for c in crit]
        else:
            raise Stop(f"score probabilities are keyed {sorted(probs)}, not the levels 0 to {n - 1}")
        answer = ans.get("score")
    total = sum(p)
    if min(p) < 0 or abs(total - 1.0) > ROUNDING * len(p) + 1e-9:
        raise Stop(f"the {qid} probabilities sum to {total:.6f}")
    usage = resp.get("usage") or {}
    return {"probabilities": [x / total for x in p], "probabilities_reported": p, "answer": answer,
            "confidence": ans.get("confidence"),
            "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")}


class RateLimiter:
    def __init__(self, per_second):
        self.interval, self.lock, self.next = 1.0 / per_second, threading.Lock(), time.monotonic()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            at = max(now, self.next)
            self.next = at + self.interval
        if at > now:
            time.sleep(at - now)


def scrub(text, key):
    return str(text).replace(key, "[key removed]") if key else str(text)


_TLS = None


def tls_context():
    """Certificate checking with certifi's bundle when it is installed (some Python builds cannot find the Mac's own
    certificates), otherwise Python's default."""
    global _TLS
    if _TLS is None:
        try:
            import certifi
            _TLS = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            _TLS = ssl.create_default_context()
    return _TLS


def post(url, body, key, timeout=60):
    """(HTTP status, parsed JSON or None, milliseconds). Local test servers are reached without a proxy."""
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    local = urlparse(url).hostname in ("127.0.0.1", "localhost")
    opener = (urllib.request.build_opener(urllib.request.ProxyHandler({})) if local
              else urllib.request.build_opener(urllib.request.HTTPSHandler(context=tls_context())))
    t0 = time.monotonic()
    try:
        with opener.open(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8")), (time.monotonic() - t0) * 1000
    except urllib.error.HTTPError as e:
        return e.code, None, (time.monotonic() - t0) * 1000


def send_one(url, body, key, limiter, sleep=time.sleep):
    """Retries 429 and 529 with exponential backoff (6 tries, from 2 seconds) and any other failure 3 times; 401 and 422
    stop at once. Returns (status, response or None, milliseconds, request time in UTC)."""
    rate_tries, other_tries = 0, 0
    while True:
        limiter.wait()
        when = utc_now()
        try:
            status, resp, ms = post(url, body, key)
        except (urllib.error.URLError, OSError, ValueError):
            status, resp, ms = None, None, None
        if status == 200 and resp is not None:
            return status, resp, ms, when
        if status == 401:
            raise Stop("HTTP 401: the key was refused (check the Keychain item eddm-typesafe)")
        if status == 422:
            raise Stop("HTTP 422: the request failed TypeSafe's validation (the request format needs checking)")
        if status in (429, 529):
            rate_tries += 1
            if rate_tries >= RATE_TRIES:
                return status, None, ms, when
            sleep(2.0 * 2 ** (rate_tries - 1))
            continue
        other_tries += 1
        if other_tries > OTHER_RETRIES:
            return status, None, ms, when
        sleep(2.0)


def guard_test(paths):
    """The test stage starts only after jev_choice.json exists, and records that file's SHA-256 and its own start time."""
    if not paths.choice.exists():
        raise Stop("results/jev_head_to_head/jev_choice.json does not exist: run choose after the validation stage first")
    sha = sha256(paths.choice)
    if paths.testpreds_log.exists():
        log = json.loads(paths.testpreds_log.read_text(encoding="utf-8"))
        if log.get("jev_choice_sha256") != sha:
            raise Stop("jev_choice.json has changed since the test stage started; stop")
        return
    paths.testpreds_log.parent.mkdir(parents=True, exist_ok=True)
    paths.testpreds_log.write_text(json.dumps({"jev_choice_sha256": sha, "test_stage_start_utc": utc_now()}, indent=2) + "\n",
                                   encoding="utf-8")


def to_send(paths, stage):
    questions = load_questions(paths)
    reqs = stage_requests(paths, stage)
    cache, todo = {}, []
    for split, w, qid, r in reqs:
        k = (split, w, qid)
        if k not in cache:
            cache[k] = answered(paths, split, w, qid)
        if r["id"] not in cache[k]:
            todo.append((split, w, qid, r))
    n_chars = sum(chars(r, questions[qid][w]) for _, w, qid, r in todo)
    return questions, reqs, todo, n_chars


def plan(paths, stage):
    if stage == "test" and not paths.choice.exists():
        print("test: jev_choice.json does not exist yet, so the projection assumes two wordings per question")
        reqs = stage_requests(paths, "test", chosen={q: "w1" for q in QIDS})
        questions = load_questions(paths)
        todo, n_chars = reqs, sum(chars(r, questions[qid][w]) for _, w, qid, r in reqs)
    else:
        _, reqs, todo, n_chars = to_send(paths, stage)
    tpc = tokens_per_char(paths)
    dollars = n_chars * tpc * PRICE_PER_TOKEN
    print(f"{stage}: {len(reqs):,} requests, {len(todo):,} not yet answered, {n_chars:,} characters of state and question; "
          f"at {tpc:.4f} tokens a character about {n_chars * tpc:,.0f} input tokens, ${dollars:.4f}; spent so far ${spent(paths):.4f}")
    return {"requests": len(reqs), "to_send": len(todo), "characters": n_chars, "projected_dollars": dollars}


def run(paths, stage, base_url=BASE_URL, key=None, cap=CAP, per_second=MAX_RPS, workers=MAX_IN_FLIGHT, sleep=time.sleep):
    # spaces or a line break pasted around the key would make the header invalid (HTTP 401); keys hold none
    key = (key if key is not None else os.environ.get(KEY_ENV, "")).strip()
    if not key:
        raise Stop(f"{KEY_ENV} is empty: scripts/run_jev_macos.sh reads the key from the Keychain item eddm-typesafe")
    if len(key) < MIN_KEY_CHARS:  # a typed password, not a key: refuse before it is sent anywhere
        raise Stop(f"the Keychain item eddm-typesafe holds {len(key)} characters, too few for a TypeSafe API key; "
                   "copy the key from https://console.typesafe.ai/keys and store it again with "
                   "security add-generic-password -U -a \"$USER\" -s eddm-typesafe -w")
    if stage == "test":
        guard_test(paths)
    questions, reqs, todo, n_chars = to_send(paths, stage)
    already = spent(paths)
    projected = n_chars * tokens_per_char(paths) * PRICE_PER_TOKEN
    print(f"{stage}: {len(reqs):,} requests, {len(reqs) - len(todo):,} already answered, {len(todo):,} to send; "
          f"spent so far ${already:.4f}, projected for the rest ${projected:.4f} (cap ${cap:.2f})", flush=True)
    if already + projected > cap:
        raise Stop(f"the projected total ${already + projected:.2f} is above the ${cap:.2f} cap; nothing sent")
    url = base_url.rstrip("/") + "/v1/systemone"
    limiter = RateLimiter(per_second)
    lock = threading.Lock()
    state = {"fails": 0, "sent": 0, "billed": 0, "stop": None}
    files = {}
    paths.raw.mkdir(parents=True, exist_ok=True)

    def work(item):
        if state["stop"]:
            return
        split, w, qid, record = item
        question = questions[qid][w]
        status, resp, ms, when = send_one(url, request_body(record, qid, question), key, limiter, sleep)
        if resp is None:
            with lock:
                state["fails"] += 1
                if state["fails"] >= FAILURES_IN_A_ROW and not state["stop"]:
                    state["stop"] = f"{FAILURES_IN_A_ROW} failures in a row (last HTTP status {status})"
            return
        parsed = parse_answer(resp, qid, question)
        line = {"id": record["id"], "label": record.get("label"), "stage": stage, "split": split, "wording": w, "qid": qid,
                "time_utc": when, "status": status, "latency_ms": round(ms, 1), "model": resp.get("model"), **parsed}
        with lock:
            state["fails"] = 0
            state["sent"] += 1
            state["billed"] += parsed["input_tokens"] or 0
            k = (split, w, qid)
            if k not in files:
                files[k] = open(raw_path(paths, stage, split, w, qid), "a", encoding="utf-8")
            files[k].write(json.dumps(line, ensure_ascii=False) + "\n")
            files[k].flush()
            if already + state["billed"] * PRICE_PER_TOKEN > cap and not state["stop"]:
                state["stop"] = f"the ${cap:.2f} cap was reached"
            if state["sent"] % 500 == 0:
                print(f"  {state['sent']:,} answered", flush=True)

    try:
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            pending = set()
            for item in todo:
                if state["stop"]:
                    break
                pending.add(ex.submit(work, item))
                if len(pending) >= workers * 4:
                    done, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                    for fu in done:
                        if fu.exception() is not None and not state["stop"]:
                            state["stop"] = fu.exception()
            for fu in cf.as_completed(pending):
                if fu.exception() is not None and not state["stop"]:
                    state["stop"] = fu.exception()
    finally:
        for f in files.values():
            f.close()
        write_calls(paths)
        write_cost(paths, stage)
    if state["stop"]:
        raise Stop(scrub(state["stop"], key))
    left = len(to_send(paths, stage)[2])
    print(f"{stage}: {state['sent']:,} answered in this run; {left:,} still unanswered", flush=True)
    if left:
        raise Stop(f"{left:,} requests are still unanswered; run the stage again to send them")
    return state["sent"]


CALL_COLUMNS = ("id", "time_utc", "status", "latency_ms", "input_tokens", "output_tokens", "model", "answer", "confidence")


def write_calls(paths):
    """results/jev_head_to_head/calls/<split>_<wording>_<qid>.csv, one row per answered request (every stage), split into
    numbered parts if a file would pass 1 MB."""
    groups = {}
    for line in all_lines(paths):
        groups.setdefault((line["split"], line["wording"], line["qid"]), []).append(line)
    paths.calls.mkdir(parents=True, exist_ok=True)
    for (split, w, qid), lines in groups.items():
        lines.sort(key=lambda x: (x["time_utc"], x["id"]))
        rows = [[line.get(c, "") if line.get(c) is not None else "" for c in CALL_COLUMNS] for line in lines]
        buf = io.StringIO()
        csv.writer(buf).writerows([CALL_COLUMNS] + rows)
        text, name = buf.getvalue(), f"{split}_{w}_{qid}"
        if len(text.encode("utf-8")) <= MAX_CSV_BYTES:
            (paths.calls / f"{name}.csv").write_text(text, encoding="utf-8")
            continue
        per = max(1, int(len(rows) * MAX_CSV_BYTES * 0.9 / len(text.encode("utf-8"))))
        for n, start in enumerate(range(0, len(rows), per), 1):
            buf = io.StringIO()
            csv.writer(buf).writerows([CALL_COLUMNS] + rows[start:start + per])
            (paths.calls / f"{name}_part-{n:02d}.csv").write_text(buf.getvalue(), encoding="utf-8")


def write_cost(paths, stage=None):
    lines = all_lines(paths)
    stages = {}
    for line in lines:
        s = stages.setdefault(line["stage"], {"requests": 0, "input_tokens": 0, "characters": 0})
        s["requests"] += 1
        s["input_tokens"] += line.get("input_tokens") or 0
    questions = load_questions(paths)
    for s in stages.values():
        s["dollars"] = round(s["input_tokens"] * PRICE_PER_TOKEN, 6)
    cost = json.loads(paths.cost.read_text(encoding="utf-8")) if paths.cost.exists() else {}
    if "pilot" in stages and not cost.get("tokens_per_char"):
        n_chars = 0
        records = {(qid, r["id"]): r for qid in QIDS for r in split_records(paths, qid, "validation")[:PILOT_N]}
        for line in lines:
            if line["stage"] == "pilot":
                n_chars += chars(records[(line["qid"], line["id"])], questions[line["qid"]][line["wording"]])
        if n_chars:
            cost["tokens_per_char"] = round(stages["pilot"]["input_tokens"] / n_chars, 6)
            cost["tokens_per_char_measured_on"] = f"the pilot's {stages['pilot']['requests']} requests"
    total = {"requests": sum(s["requests"] for s in stages.values()),
             "input_tokens": sum(s["input_tokens"] for s in stages.values())}
    total["dollars"] = round(total["input_tokens"] * PRICE_PER_TOKEN, 6)
    cost.update({"model": MODEL, "price_per_million_input_tokens": PRICE_PER_TOKEN * 1_000_000, "output_tokens": "free",
                 "cap_dollars": CAP, "stages": stages, "total": total, "updated_utc": utc_now()})
    if stage == "pilot":
        tpc = cost.get("tokens_per_char", TOKENS_PER_CHAR_BEFORE_PILOT)
        _, _, todo_val, chars_val = to_send(paths, "validation")
        test_reqs = stage_requests(paths, "test", chosen={q: "w1" for q in QIDS})
        chars_test = sum(chars(r, questions[qid][w]) for _, w, qid, r in test_reqs)
        cost["projection_after_pilot"] = {
            "validation_dollars": round(chars_val * tpc * PRICE_PER_TOKEN, 4),
            "test_dollars_two_wordings": round(chars_test * tpc * PRICE_PER_TOKEN, 4),
            "session_total_dollars": round(total["dollars"] + (chars_val + chars_test) * tpc * PRICE_PER_TOKEN, 4)}
    paths.results.mkdir(parents=True, exist_ok=True)
    paths.cost.write_text(json.dumps(cost, indent=2) + "\n", encoding="utf-8")
    return cost


def write_predictions(path, ids, labels, probs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "label"] + [f"p{j}" for j in range(probs.shape[1])])
        for i, y, p in zip(ids, labels, probs):
            w.writerow([i, int(y)] + [f"{v:.6f}" for v in p])


def read_reported(probs):
    """Correction 3: a reported 0 is read as ZERO_READ and each row renormalized to sum to 1."""
    probs = np.array(probs, dtype=float)
    probs = np.where(probs <= 0, ZERO_READ, probs)
    return probs / probs.sum(axis=1, keepdims=True)


def split_probs(paths, qid, split, wording, reported=False):
    """The split's probabilities in record order, read as correction 3 says (reported=True: as reported)."""
    rows = split_records(paths, qid, split)
    got = answered(paths, split, wording, qid)
    missing = [r["id"] for r in rows if r["id"] not in got]
    if missing:
        raise Stop(f"{split} is incomplete: {len(missing):,} of {len(rows):,} {qid} records have no {wording} answer")
    ids, labels = [r["id"] for r in rows], np.array([r["label"] for r in rows])
    probs = np.array([got[i]["probabilities"] for i in ids])
    return ids, labels, (probs if reported else read_reported(probs)), {got[i]["model"] for i in ids}


def oof_temperature(y, probs, folds=5, repeats=20):
    """Out-of-fold log loss of the temperature family and the temperature fitted on all items, exactly as
    src/eval/calibration_family_cv.py computes them (its folds, repeats, seed and fit)."""
    import calibration_family_cv as CF
    logp = np.log(np.clip(probs, 1e-12, None))
    k = logp.shape[1]
    rng = np.random.default_rng(CF.SEED)
    fold_sets = [CF.folds_for(y, folds, rng) for _ in range(repeats)]
    losses = []
    for fold in fold_sets:
        oof = np.empty_like(logp)
        for f in range(folds):
            test = fold == f
            oof[test] = CF.calibrated(logp[test], CF.fit(logp[~test], y[~test], "temperature"), k)
        losses.append(float(np.mean(-np.log(np.clip(oof[np.arange(len(y)), y], 1e-12, None)))))
    temperature = float(np.clip(np.exp(CF.fit(logp, y, "temperature")[0]), CF.T_MIN, CF.T_MAX))
    return float(np.mean(losses)), temperature


def with_temperature(probs, temperature):
    z = np.log(np.clip(probs, 1e-12, None)) / temperature
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def choose(paths):
    import metrics as M
    out = {"model": MODEL, "time_utc": utc_now(), "questions": {},
           "rule": "for each question, the wording with the lowest out-of-fold log loss with a temperature (calibration_family_cv.py's "
                   "temperature family, 5 folds, 20 repeats, seed 20260927) on the validation items used for the temperature; an exact "
                   "tie goes to base, then w1"}
    seen = set()
    for qid in QIDS:
        per = {}
        for w in WORDINGS:
            ids, y, probs, models = split_probs(paths, qid, "validation", w)
            seen |= models
            write_predictions(paths.predictions / f"jev_{w}-raw_{qid}_validation.csv", ids, y, probs)
            oof, temperature = oof_temperature(y, probs)
            as_reported = split_probs(paths, qid, "validation", w, reported=True)[2]
            per[w] = {"raw_log_loss": M.log_loss(y, probs), "out_of_fold_log_loss": oof, "temperature": temperature, "probs": probs,
                      "reported_zero_on_the_label": int((as_reported[np.arange(len(y)), y] <= 0).sum())}
        best = min(WORDINGS, key=lambda w: (per[w]["out_of_fold_log_loss"], WORDINGS.index(w)))
        cal = with_temperature(per[best]["probs"], per[best]["temperature"])
        write_predictions(paths.predictions / f"jev-raw_{qid}_validation.csv", ids, y, per[best]["probs"])
        write_predictions(paths.predictions / f"jev_{qid}_validation.csv", ids, y, cal)
        if best != "base":
            write_predictions(paths.predictions / f"jev_base_{qid}_validation.csv", ids, y,
                              with_temperature(per["base"]["probs"], per["base"]["temperature"]))
        entry = {"n": len(ids), "chosen": best, "temperature": per[best]["temperature"],
                 "wordings": {w: {k: v for k, v in per[w].items() if k != "probs"} for w in WORDINGS}}
        if qid == "readmit_window":
            weights, f1 = M.decision_weights(y, cal)
            entry["decision_weights"] = [float(v) for v in weights]
            entry["validation_macro_f1_with_weights"] = float(f1)
        out["questions"][qid] = entry
    out["models_in_responses"] = sorted(seen)
    if seen != {MODEL}:
        raise Stop(f"the validation responses name {sorted(seen)}, not only {MODEL}")
    paths.choice.parent.mkdir(parents=True, exist_ok=True)
    paths.choice.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({q: {"chosen": e["chosen"], "temperature": round(e["temperature"], 4),
                          "out_of_fold_log_loss": {w: round(v["out_of_fold_log_loss"], 4) for w, v in e["wordings"].items()}}
                      for q, e in out["questions"].items()}, indent=1))
    return out


def predictions(paths):
    import metrics as M
    choice = json.loads(paths.choice.read_text(encoding="utf-8"))
    zeros = {"rule": "correction 3: a reported 0 is read as 0.0025 and the row renormalized; here, the test items whose right answer "
                     "Jev reported as 0, and the uncalibrated log loss with the values as reported (clipped as metrics.py clips) "
                     "beside the log loss as read", "questions": {}}
    for qid in QIDS:
        c = choice["questions"][qid]
        systems = [(c["chosen"], "jev")] + ([("base", "jev_base")] if c["chosen"] != "base" else [])
        for w, name in systems:
            ids, y, probs, models = split_probs(paths, qid, "test", w)
            if models != {MODEL}:
                raise Stop(f"the {qid} test responses name {sorted(models)}, not only {MODEL}")
            write_predictions(paths.predictions / f"{name}-raw_{qid}_test.csv", ids, y, probs)
            as_reported = split_probs(paths, qid, "test", w, reported=True)[2]
            zeros["questions"].setdefault(qid, {})[name] = {
                "wording": w, "n": len(ids), "reported_zero_on_the_label": int((as_reported[np.arange(len(y)), y] <= 0).sum()),
                "raw_log_loss_as_reported": M.log_loss(y, as_reported), "raw_log_loss_as_read": M.log_loss(y, probs)}
            write_predictions(paths.predictions / f"{name}_{qid}_test.csv", ids, y,
                              with_temperature(probs, c["wordings"][w]["temperature"]))
            print(f"{name} ({w}) on {qid}: {len(ids):,} test predictions")
    (paths.results / "reported_zeros.json").write_text(json.dumps(zeros, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="the project folder (the tests use a made-up one)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    p = sub.add_parser("plan")
    p.add_argument("--stage", choices=STAGES, required=True)
    r = sub.add_parser("run")
    r.add_argument("--stage", choices=STAGES, required=True)
    r.add_argument("--base-url", default=BASE_URL, help="TypeSafe's API (another address only for the tests)")
    sub.add_parser("choose")
    sub.add_parser("predictions")
    args = parser.parse_args(argv)
    paths = Paths(args.root)
    key = os.environ.get(KEY_ENV, "").strip()
    try:
        if args.command == "check":
            check(paths)
        elif args.command == "plan":
            plan(paths, args.stage)
        elif args.command == "run":
            run(paths, args.stage, base_url=args.base_url, key=key)
        elif args.command == "choose":
            choose(paths)
        else:
            predictions(paths)
    except Stop as e:
        print(f"Stop: {scrub(e, key)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
