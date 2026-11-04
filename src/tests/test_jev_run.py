"""Tests for session 6's Jev client (src/eval/jev_run.py; docs/prompt_session6.md, steps 2 and 4), against a fake Jev
server on localhost and made-up records: the request body and headers, one question per request, probabilities in the
right order for choice and score answers, a response naming another model, 429 then success, 422, resuming, the cost
guard, the test guard, that the key never appears in any file written or output printed, base against the bank, and
the whole path from the pilot to the test predictions."""
import hashlib
import json
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "eval"))
import jev_run as J  # noqa: E402

KEY = "sk-test-SECRET-KEY-123"
CHOICE_P = {"yes": 0.6, "no": 0.3, "maybe": 0.1}
SCORE_P = {"0": 0.7, "1": 0.2, "2": 0.1}


class Fake:
    def __init__(self):
        self.requests, self.model, self.status, self.fail_once, self.lock = [], J.MODEL, 200, set(), threading.Lock()


def make_server(fake):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            qid = next(iter(body["questions"]))
            question = body["questions"][qid]
            with fake.lock:
                fake.requests.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                      "type": self.headers.get("Content-Type"), "body": body})
                key = json.dumps(body["state"], sort_keys=True)
                first = key in fake.fail_once
                fake.fail_once.discard(key)
            status = 429 if first else fake.status
            if status != 200:
                self.send_response(status)
                self.end_headers()
                return
            if question["type"] == "choice":
                answer = {"type": "choice", "choice": "yes", "probabilities": CHOICE_P, "confidence": 0.6}
            else:
                answer = {"type": "score", "score": 0.4, "probabilities": SCORE_P, "confidence": 0.7,
                          "legend": {str(i): c for i, c in enumerate(question["criteria"])}}
            out = json.dumps({"model": fake.model, "answers": {qid: answer},
                              "usage": {"input_tokens": 100, "output_tokens": 3}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture
def project(tmp_path):
    rec = tmp_path / "data" / "processed" / "public"
    rec.mkdir(parents=True)
    rows = {
        "pubmedqa_answer_validation": [{"id": f"pq-v{i}", "label": i % 3, "calibrate": i < 4,
                                        "state": {"question": f"q{i}?", "contexts": [{"section": "RESULTS", "text": f"text {i}"}]}}
                                       for i in range(6)],
        "pubmedqa_answer_test": [{"id": f"pq-t{i}", "label": i % 3, "state": {"question": f"t{i}?", "contexts": []}} for i in range(3)],
        "readmit_window_validation": [{"id": f"uci-v{i}", "label": i % 3, "state": {"age band": "[70-80)", "n": i}} for i in range(5)],
        "readmit_window_test": [{"id": f"uci-t{i}", "label": i % 3, "group": {"sex": "Female"},
                                 "state": {"age band": "[60-70)", "n": 10 + i}} for i in range(4)],
    }
    sums = {}
    for name, items in rows.items():
        path = rec / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
        sums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "results" / "public_v0").mkdir(parents=True)
    (tmp_path / "results" / "public_v0" / "checksums.json").write_text(json.dumps(sums), encoding="utf-8")
    for rel in ("src/questions/public_v0.yaml", "src/configs/jev_questions_session6.yaml"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(SRC.parent / rel, tmp_path / rel)
    fake = Fake()
    server, url = make_server(fake)
    yield {"root": tmp_path, "paths": J.Paths(tmp_path), "fake": fake, "url": url, "rows": rows}
    server.shutdown()


def run(p, stage, **kw):
    return J.run(p["paths"], stage, base_url=p["url"], key=KEY, per_second=1000, workers=4, sleep=lambda s: None, **kw)


def test_request_body_headers_and_one_question(project):
    run(project, "pilot")
    reqs = project["fake"].requests
    assert len(reqs) == 4 + 5  # every calibrate PubMedQA validation item and every readmission validation record (fewer than 20)
    questions = J.load_questions(project["paths"])
    states = {r["id"]: r["state"] for k, v in project["rows"].items() for r in v}
    for r in reqs:
        assert r["path"] == "/v1/systemone" and r["auth"] == f"Bearer {KEY}" and r["type"] == "application/json"
        body = r["body"]
        assert set(body) == {"model", "state", "questions"} and body["model"] == J.MODEL and len(body["questions"]) == 1
        qid = next(iter(body["questions"]))
        assert body["questions"][qid] == questions[qid]["base"]
        assert body["state"] in states.values()


def test_probabilities_in_the_wordings_order(project):
    run(project, "pilot")
    got = J.answered(project["paths"], "validation", "base", "pubmedqa_answer")
    assert all(line["probabilities"] == pytest.approx([0.6, 0.3, 0.1]) for line in got.values())
    got = J.answered(project["paths"], "validation", "base", "readmit_window")
    assert all(line["probabilities"] == pytest.approx([0.7, 0.2, 0.1]) for line in got.values())


def test_another_model_stops_the_run(project):
    project["fake"].model = "jev-latest-other"
    with pytest.raises(J.Stop, match="not jev-1.13.0"):
        run(project, "pilot")


def test_429_then_success_is_retried(project):
    first = project["rows"]["readmit_window_validation"][0]["state"]
    project["fake"].fail_once.add(json.dumps(first, sort_keys=True))
    run(project, "pilot")
    assert "uci-v0" in J.answered(project["paths"], "validation", "base", "readmit_window")
    assert len(project["fake"].requests) == 4 + 5 + 1


def test_422_stops_at_once(project):
    project["fake"].status = 422
    with pytest.raises(J.Stop, match="422"):
        run(project, "pilot")


def test_resume_sends_only_unanswered_records(project):
    run(project, "pilot")
    before = len(project["fake"].requests)
    run(project, "validation")
    # the validation stage sends the three wordings on every validation record sent, minus the pilot's base answers
    assert len(project["fake"].requests) - before == 3 * (4 + 5) - (4 + 5)
    run(project, "validation")
    assert len(project["fake"].requests) - before == 18  # nothing left to send


def test_cost_guard_stops_before_sending(project):
    run(project, "pilot")
    before = len(project["fake"].requests)
    with pytest.raises(J.Stop, match="cap"):
        run(project, "validation", cap=0.00001)
    assert len(project["fake"].requests) == before


def test_test_guard_and_the_whole_path(project, capsys):
    with pytest.raises(J.Stop, match="jev_choice.json does not exist"):
        run(project, "test")
    run(project, "pilot")
    run(project, "validation")
    choice = J.choose(project["paths"])
    assert choice["questions"]["pubmedqa_answer"]["chosen"] == "base"  # identical answers for every wording: the tie goes to base
    run(project, "test")
    log = json.loads(project["paths"].testpreds_log.read_text())
    assert log["jev_choice_sha256"] == J.sha256(project["paths"].choice)
    J.predictions(project["paths"])
    pred = project["paths"].predictions
    for qid in J.QIDS:
        for name in (f"jev_{qid}_test.csv", f"jev-raw_{qid}_test.csv", f"jev_{qid}_validation.csv", f"jev_w1-raw_{qid}_validation.csv"):
            assert (pred / name).exists()
    cost = json.loads(project["paths"].cost.read_text())
    assert cost["total"]["requests"] == len(project["fake"].requests) and cost["tokens_per_char"] > 0
    assert (project["paths"].calls / "validation_base_readmit_window.csv").exists()
    printed = capsys.readouterr()
    assert KEY not in printed.out and KEY not in printed.err
    for path in project["root"].rglob("*"):
        if path.is_file():
            assert KEY.encode() not in path.read_bytes(), f"the key was written to {path}"


def test_check_compares_base_with_the_bank(project):
    J.check(project["paths"])
    qfile = project["paths"].questions
    qfile.write_text(qfile.read_text().replace("Based only on this abstract", "Based on this abstract"), encoding="utf-8")
    with pytest.raises(J.Stop, match="not the question bank"):
        J.check(project["paths"])


def test_spaces_pasted_around_the_key_are_not_sent(project):
    p = project
    J.run(p["paths"], "pilot", base_url=p["url"], key=f"  {KEY} \n", per_second=1000, workers=4, sleep=lambda s: None)
    assert p["fake"].requests and all(r["auth"] == f"Bearer {KEY}" for r in p["fake"].requests)


def test_a_short_value_is_refused_before_any_request(project):
    p = project
    with pytest.raises(J.Stop, match="too few for a TypeSafe API key"):
        J.run(p["paths"], "pilot", base_url=p["url"], key="short-pw1", per_second=1000, workers=4, sleep=lambda s: None)
    assert p["fake"].requests == []


def test_two_decimal_sums_are_accepted_and_a_wider_gap_stops():
    """Correction 3: Jev reports probabilities to two decimals, so a sum of 0.99 or 1.01 is rounding."""
    q = {"type": "choice", "criteria": {"yes": "Yes.", "no": "No.", "maybe": "Maybe."}}
    def resp(p):
        return {"model": J.MODEL, "answers": {"q": {"type": "choice", "choice": "yes", "probabilities": p}},
                "usage": {"input_tokens": 10, "output_tokens": 1}}
    for p in ({"yes": 0.33, "no": 0.33, "maybe": 0.33}, {"yes": 0.34, "no": 0.34, "maybe": 0.33}):
        got = J.parse_answer(resp(p), "q", q)
        assert sum(got["probabilities"]) == pytest.approx(1.0) and got["probabilities_reported"] == [p["yes"], p["no"], p["maybe"]]
    with pytest.raises(J.Stop, match="sum to 0.98"):
        J.parse_answer(resp({"yes": 0.33, "no": 0.33, "maybe": 0.32}), "q", q)


def test_a_reported_zero_is_read_as_the_middle_of_its_rounding():
    got = J.read_reported([[0.0, 1.0, 0.0], [0.5, 0.25, 0.25]])
    assert got[0] == pytest.approx([0.0025 / 1.005, 1 / 1.005, 0.0025 / 1.005])
    assert got[1] == pytest.approx([0.5, 0.25, 0.25])
