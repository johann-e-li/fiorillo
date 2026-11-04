"""Session 6 (docs/prompt_session6.md, step 11 and correction 4): the figure check of the Results section of
docs/jev_head_to_head.md. Writes docs/jev_head_to_head_figure_check.md.

It reads the document as written, finds every number in its Results section and compares each with its source at the
printed precision: a number printed with four decimals passes when it is the source value rounded to four decimals, a count
when it equals the source. Table cells are matched to their sources by the table's heading and its row and column labels.
Numbers in the prose are matched, in order, to the source keys that src/eval/report_jev.py writes to
results/jev_head_to_head/report_prose_keys.json, and each key is resolved here from the files with this script's own code
(derived figures are computed again from the prediction and calls files). Every reading in Tables 4 to 7 ("Jev better" and
so on) is checked against its interval and the direction of its metric.

Before the document is checked, a self-test plants ten errors, one at a time, in copies of it (in table cells, prose, a
count, a time, a latency, a figure quoted from the method section and a reading), and the script stops unless each one is
reported. Then the document itself is checked, and the script stops unless every number and reading passes.

Usage: python3 src/eval/check_jev_figures.py   (run src/eval/report_jev.py first)
"""
import csv
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
J = ROOT / "results" / "jev_head_to_head"
DOC = ROOT / "docs" / "jev_head_to_head.md"
LOG = ROOT / "docs" / "log.md"
KEYS = J / "report_prose_keys.json"
OUT = ROOT / "docs" / "jev_head_to_head_figure_check.md"
START = "## Results (test split)"
CHOICE_COMMIT = "1456edc"  # the commit that holds jev_choice.json (docs/log.md, session 6, step 8)

LABEL_METRIC = {
    "Log loss": "log_loss", "Brier score": "brier", "ECE": "ece", "Accuracy": "accuracy", "Macro-F1": "macro_f1",
    "Macro-F1, decision weights": "macro_f1_tuned", "Quadratic weighted kappa": "quadratic_weighted_kappa",
    "AUROC, 30 days": "auroc_30d", "Calibration intercept, 30 days": "calibration_intercept_30d",
    "Calibration slope, 30 days": "calibration_slope_30d"}
SUB_METRIC = {"Observed rate": "observed_30d", "Expected rate": "expected_30d", "Observed/expected": "observed_expected_30d",
              "Calibration intercept": "calibration_intercept_30d", "Calibration slope": "calibration_slope_30d", "ECE": "ece"}
LOWER = {"log_loss", "brier", "ece"}
UNRANKED = {"calibration_intercept_30d", "calibration_slope_30d"}

# identifiers and definitional constants that are not figures (listed in the check document)
SKIP = [r"\bJ[1-4]\b", r"\bv0\.[12]\b", r"jev-1\.13\.0", r"\bJev 1\.13\b", r"\bw[12]\b", r"\bTables? \d+(?: and \d+)?",
        r"\bcorrection \d+(?: \([a-z]\))?", r"\bcriterion \d+", r"\bsessions? \d+(?:'s)?(?: and \d+)?", r"\brun \d+",
        r"\bsteps? \d+(?: to \d+)?", r"\b\d{1,2} September 2026\b", r"\bpoint \d+", r"\bHTTP \d{3}\b",
        r"\bcommit [0-9a-f]{7}\b", r"\bSHA-256\b", r"\b95 percent\b", r"\b30 days\b", r"\b30-day\b",
        r"\bbest at 0 and the slope at 1\b", r"\bbelow 1\b", r"\b95th\b", r"\breported (?:as )?0\b", r"\ba 0 on\b", r"\bF1\b",
        r"`[^`]*`", r"\S*[_/]\S*"]
SKIP_RE = re.compile("|".join(SKIP), re.I)
TOKEN_RE = re.compile(r"\b\d{2}:\d{2}(?::\d{2})?\b|\b[0-9a-f]{8}…|(?<![\w.])\$?-?\d+(?:,\d{3})*(?:\.\d+)?")

# figures quoted in the Results section from the method section, as written before the runs
Q_CONTEXT = {"40": "(40 requests)", "0.25": "at 0.25 tokens a character", "0.22": "about $0.22", "0.17": "at most $0.17"}

# the self-test's planted errors: (text in the document, text put in its place), one at a time
PLANTED = [
    ("| `jev` | 0.5807 (0.5085 to 0.6538)", "| `jev` | 0.5808 (0.5085 to 0.6538)"),
    ("v0.1 minus Jev 0.1621 (0.1030 to 0.2230)", "v0.1 minus Jev 0.1621 (0.1030 to 0.2231)"),
    ("| readmit_window | ECE | -0.0279 (-0.0418 to -0.0072) | v0.1 better |",
     "| readmit_window | ECE | -0.0279 (-0.0418 to -0.0072) | Jev better |"),
    ("| sex | `Female` | 3,729 |", "| sex | `Female` | 3,728 |"),
    ("was right on 6 of the 55", "was right on 7 of the 55"),
    ("| readmit_window | 34,987 | 21,630,376 | 0.9085 | 231.8 |", "| readmit_window | 34,987 | 21,630,376 | 0.9085 | 231.9 |"),
    ("at about 02:18 UTC", "at about 02:19 UTC"),
    ("between 01:42:56 and 02:07:06 UTC", "between 01:42:56 and 02:07:07 UTC"),
    ("for 6,997 of the 6,998 test encounters", "for 6,998 of the 6,998 test encounters"),
    ("tokens a character (about $0.22 for the validation stage", "tokens a character (about $0.23 for the validation stage"),
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_pred(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return (np.array([int(r["label"]) for r in rows]),
            np.array([[float(r["p0"]), float(r["p1"]), float(r["p2"])] for r in rows]))


def f1_of(y, p, c):
    """F1 of one answer, with metrics.macro_f1's formula."""
    a = p.argmax(1)
    tp, fp, fn = ((a == c) & (y == c)).sum(), ((a == c) & (y != c)).sum(), ((a != c) & (y == c)).sum()
    return 0.0 if tp == 0 else float(2 * tp / (2 * tp + fp + fn))


class Sources:
    """Every source the Results section cites, read from the repository."""

    def __init__(self):
        self.cmp = read_json(J / "comparison.json")
        self.zer = read_json(J / "reported_zeros.json")
        self.cho = read_json(J / "jev_choice.json")
        self.tim = read_json(J / "timing_fiorillo.json")
        self.tpl = read_json(J / "testpreds_log.json")
        self.cost = read_json(J / "cost.json")
        self.prose = read_json(KEYS)
        iso = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%cI", CHOICE_COMMIT], capture_output=True,
                             text=True, check=True).stdout.strip()
        self.choice_commit_utc = dt.datetime.fromisoformat(iso).astimezone(dt.timezone.utc).strftime("%H:%M:%S")
        m = re.search(r"compare_jev\.py ran on the linked shell from about \d{2}:\d{2} to (\d{2}:\d{2}):\d{2} UTC",
                      LOG.read_text(encoding="utf-8"))
        self.compare_end = m.group(1) if m else "(not found in docs/log.md)"
        if "EPS = 1e-12" not in (ROOT / "src" / "eval" / "metrics.py").read_text(encoding="utf-8"):
            sys.exit("src/eval/metrics.py no longer clips at EPS = 1e-12")
        self.der = self.derive()

    def derive(self):
        pred = J / "predictions"
        y_q, p_q = load_pred(pred / "jev_pubmedqa_answer_test.csv")
        y_r, p_r = load_pred(pred / "jev_readmit_window_test.csv")
        _, p_rr = load_pred(pred / "jev-raw_readmit_window_test.csv")
        y_v, p_v = load_pred(ROOT / "results/public_v0/predictions/arm_laya_pubmedqa_answer_test.csv")
        _, p_c = load_pred(ROOT / "results/fiorillo_v0_2/predictions/s5_final_fresh_head_pubmedqa_answer_test.csv")
        (ties,) = np.where((p_rr == p_rr.max(1, keepdims=True)).sum(1) > 1)
        if len(ties) != 1:
            sys.exit(f"expected one tied row in jev-raw_readmit_window_test.csv, found {len(ties)}")
        calls = []
        for f in sorted((J / "calls").glob("test_*.csv")):
            calls += list(csv.DictReader(open(f, encoding="utf-8")))
        strict0 = lambda p: (p[:, 0] > p[:, 1]) & (p[:, 0] > p[:, 2])  # noqa: E731
        stages = self.cost["stages"]
        return {
            "jev_top_maybe": (int((p_q.argmax(1) == 2).sum()), "predictions/jev_pubmedqa_answer_test.csv: rows whose largest probability is maybe"),
            "jev_right_maybe": (int(((p_q.argmax(1) == 2) & (y_q == 2)).sum()), "predictions/jev_pubmedqa_answer_test.csv: maybe items with maybe on top"),
            "maybe_items": (int((y_q == 2).sum()), "predictions/jev_pubmedqa_answer_test.csv: rows labeled maybe"),
            "pubmedqa_items": (len(y_q), "predictions/jev_pubmedqa_answer_test.csv: rows"),
            "v01_top_maybe": (int((p_v.argmax(1) == 2).sum()), "results/public_v0/predictions/arm_laya_pubmedqa_answer_test.csv: rows with maybe on top"),
            "cand_top_maybe": (int((p_c.argmax(1) == 2).sum()), "results/fiorillo_v0_2/predictions/s5_final_fresh_head_pubmedqa_answer_test.csv: rows with maybe on top"),
            "jev_f1_maybe": (f1_of(y_q, p_q, 2), "predictions/jev_pubmedqa_answer_test.csv: F1 of the maybe answer (metrics.macro_f1's formula)"),
            "v01_f1_maybe": (f1_of(y_v, p_v, 2), "results/public_v0/predictions/arm_laya_pubmedqa_answer_test.csv: F1 of the maybe answer"),
            "maybe_share_of_macro_f1_gap": ((f1_of(y_q, p_q, 2) - f1_of(y_v, p_v, 2)) / 3,
                                            "the two maybe F1 values: difference divided by the three answers macro-F1 averages over"),
            "jev_top_not_readmitted": (int((strict0(p_r) & strict0(p_rr)).sum()),
                                       "predictions/jev_ and jev-raw_readmit_window_test.csv: rows where level 0 is strictly largest in both"),
            "jevraw_tie_p0": (float(p_rr[ties[0], 0]), "predictions/jev-raw_readmit_window_test.csv: p0 of the one row whose largest value is shared"),
            "readmit_encounters": (len(y_r), "predictions/jev_readmit_window_test.csv: rows"),
            "jev_mean_p30": (float(p_r[:, 2].mean()), "predictions/jev_readmit_window_test.csv: mean of p2"),
            "jevraw_mean_p30": (float(p_rr[:, 2].mean()), "predictions/jev-raw_readmit_window_test.csv: mean of p2"),
            "observed_30": (int((y_r == 2).sum()), "predictions/jev_readmit_window_test.csv: rows labeled 2"),
            "observed_rate_30": (float((y_r == 2).mean()), "predictions/jev_readmit_window_test.csv: share of rows labeled 2"),
            "pilot_unanswered": (40 - stages["pilot"]["requests"], "40 (the method section's pilot) minus cost.json stages.pilot.requests"),
            "pilot_and_validation_dollars": (stages["pilot"]["dollars"] + stages["validation"]["dollars"],
                                             "cost.json stages.pilot.dollars plus stages.validation.dollars"),
            "clip_nats": (float(-np.log(1e-12)), "minus the natural log of metrics.py's clip, EPS = 1e-12 (src/eval/metrics.py)"),
            "test_requests": (sum(1 for r in calls if r["status"] == "200" and r["model"] == "jev-1.13.0"),
                              "calls/test_*.csv: rows with status 200 and model jev-1.13.0"),
            "test_first_utc": (min(r["time_utc"] for r in calls)[11:19], "calls/test_*.csv: earliest time_utc"),
            "test_last_utc": (max(r["time_utc"] for r in calls)[11:19], "calls/test_*.csv: latest time_utc"),
        }

    def comparison(self, section, ev, system, reference, metric):
        hits = [(i, r) for i, r in enumerate(self.cmp["comparisons"])
                if (r["section"], r["evaluation"], r["system"], r["reference"], r["metric"]) == (section, ev, system, reference, metric)]
        if len(hits) != 1:
            sys.exit(f"no single comparison {section} {ev} {system} {reference} {metric} in comparison.json")
        return hits[0]

    def resolve(self, key, earlier):
        """(source description, value, decimals wanted or None) for a prose key."""
        kind, *a = key.split("|")
        cmp = self.cmp
        if kind == "M":
            return f"comparison.json metrics.{a[0]}.{a[1]}.{a[2]}.{a[3]}", cmp["metrics"][a[0]][a[1]][a[2]][a[3]], 4
        if kind == "C":
            i, r = self.comparison(*a[:5])
            v = r["difference"][a[5]]
            where = f"comparison.json comparisons[{i}] ({a[0]}, {a[1]}, {a[2]} minus {a[3]}, {a[4]}).difference.{a[5]}"
            if len(a) > 6 and a[6] == "abs":
                return where + ", absolute value", abs(v), 4
            return where, v, 4
        if kind == "S":
            part = "high" if a[0] == "maxhigh" else "estimate"
            vals = [g[a[1]][part] for g in cmp["subgroups"]]
            v = min(vals) if a[0] == "min" else max(vals)
            return f"comparison.json subgroups, {a[0]} of {a[1]}.{part} over the {len(vals)} groups", v, 4
        if kind == "K":
            v = self.cho["questions"][a[0]]
            for step in a[1:]:
                v = v[step]
            return f"jev_choice.json questions.{'.'.join(a)}", v, 4
        if kind == "W":
            return (f"comparison.json decision_weights_readmit_window.{a[0]}.weights[{a[1]}]",
                    cmp["decision_weights_readmit_window"][a[0]]["weights"][int(a[1])], 4)
        if kind == "Z":
            v = self.zer["questions"][a[0]][a[1]][a[2]]
            return f"reported_zeros.json questions.{a[0]}.{a[1]}.{a[2]}", v, (None if isinstance(v, int) else 4)
        if kind == "J4":
            v = cmp["j4"]["jev"][a[0]][a[1]]
            return f"comparison.json j4.jev.{a[0]}.{a[1]}", v, (1 if a[1].startswith("latency") else 4 if a[1] == "dollars" else None)
        if kind == "JT":
            v = cmp["j4"]["jev_total"][a[0]]
            return f"comparison.json j4.jev_total.{a[0]}", v, (4 if a[0] == "dollars" else None)
        if kind == "TF":
            v = self.tim["questions"][a[0]][a[1]]
            want = None if isinstance(v, int) else 2 if a[1] == "load_seconds_not_counted" else 4
            return f"timing_fiorillo.json questions.{a[0]}.{a[1]}", v, want
        if kind == "D":
            v, how = self.der[a[0]]
            want = None if isinstance(v, (int, str)) else 2 if a[0] == "jevraw_tie_p0" else 1 if a[0] == "clip_nats" else 4
            return f"derived: {how}", v, want
        if kind == "Q":
            context = Q_CONTEXT[a[0]]
            found = a[0] if context in earlier else "(not found before the Results)"
            return f"docs/jev_head_to_head.md before the Results, as written on 28 September 2026: \"{context}\"", found, None
        if kind == "CST":
            v = self.cost
            for step in a:
                v = v[step]
            return f"cost.json {'.'.join(a)}", v, (None if isinstance(v, int) else 4)
        if kind == "G":
            return f"git log -1 --format=%cI {CHOICE_COMMIT} (commit time, UTC)", self.choice_commit_utc, None
        if kind == "L":
            v = self.tpl[a[0]]
            if a[0] == "jev_choice_sha256":
                return "testpreds_log.json jev_choice_sha256 (first 8 characters)", v[:8] + "…", None
            return f"testpreds_log.json {a[0]} (time of day)", v[11:19], None
        if kind == "SET":
            return f"comparison.json settings.{a[0]}", cmp["settings"][a[0]], None
        if kind == "N":
            return f"comparison.json metrics.{a[0]}.jev.n", cmp["metrics"][a[0]]["jev"]["n"], None
        raise KeyError(key)


def tokens(text):
    return TOKEN_RE.findall(SKIP_RE.sub(" ", text))


def shape(text):
    """The line with every number replaced, so that a line whose numbers changed still finds its source keys."""
    return TOKEN_RE.sub("#", text)


def decimals(text):
    t = text.replace("$", "").replace(",", "")
    return len(t.split(".")[1]) if "." in t else 0


def as_number(text):
    return float(text.replace("$", "").replace(",", ""))


def expected_reading(metric, d, system_better, reference_better):
    if metric in UNRANKED:
        return "not ranked"
    if d["low"] <= 0 <= d["high"]:
        return "no difference detected"
    positive = d["estimate"] > 0
    if metric in LOWER:
        return reference_better if positive else system_better
    return system_better if positive else reference_better


class Check:
    """One pass over a document's Results section."""

    def __init__(self, src, text):
        self.src, self.rows, self.readings, self.problems = src, [], [], []
        if START not in text:
            sys.exit(f"the document has no line {START!r}")
        start = text.index(START)
        self.section, self.earlier = text[start:].splitlines(), text[:start]
        self.prose = {}
        for e in src.prose:
            if shape(e["text"]) in self.prose:
                sys.exit("two prose lines in report_prose_keys.json share a shape")
            self.prose[shape(e["text"])] = e["keys"]
        self.constants = [  # (pattern whose group is a figure, source, value)
            (r"at about (\d{2}:\d{2}) UTC", "docs/log.md, session 6 step 11 entry: the end of compare_jev.py's run (HH:MM)",
             src.compare_end),
            (r"gave the test stage ([\d,]+) or", "docs/jev_head_to_head.md, How each stage is run, item 4, as written on 28 September 2026",
             7498 if "(7,498 or 14,996 requests)" in self.earlier else "(not found before the Results)"),
            (r"or ([\d,]+) requests", "docs/jev_head_to_head.md, How each stage is run, item 4, as written on 28 September 2026",
             14996 if "(7,498 or 14,996 requests)" in self.earlier else "(not found before the Results)"),
            (r"reported 0 as (\d+\.\d+)", "reported_zeros.json rule (correction 3 (b))",
             0.0025 if "a reported 0 is read as 0.0025" in src.zer["rule"] else "(not in reported_zeros.json)"),
        ]
        self.heading, self.table = None, []
        self.run()

    def number(self, where, text, source, value, want_decimals=None):
        if isinstance(value, str):
            ok = text.lstrip("$") == value
            self.rows.append((where, text, source, value, "PASS" if ok else "MISMATCH"))
            return
        d = decimals(text)
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            ok = d == 0 and as_number(text) == value
        else:
            ok = abs(as_number(text) - float(value)) <= 0.5 * 10 ** (-d) + 1e-12 and (want_decimals is None or d == want_decimals)
            if text.lstrip("$").startswith("-") and round(float(value), d) == 0:
                ok = False  # a negative zero would be printed
        shown = value if isinstance(value, (int, np.integer)) else f"{float(value):.6f}"
        self.rows.append((where, text, source, shown, "PASS" if ok else "MISMATCH"))

    def cell(self, where, text, source, entry):
        if entry["estimate"] is None:
            self.rows.append((where, text, source, "null", "PASS" if text == "not computed (constant prediction)" else "MISMATCH"))
            return
        m = re.fullmatch(r"(-?\d+\.\d+) \((-?\d+\.\d+) to (-?\d+\.\d+)\)", text)
        if not m:
            self.rows.append((where, text, source, "(cell not parsed)", "MISMATCH"))
            return
        for part, t in zip(("estimate", "low", "high"), m.groups()):
            self.number(f"{where}, {part}", t, f"{source}.{part}", entry[part], 4)

    def reading(self, where, text, metric, d, system_better, reference_better):
        want = expected_reading(metric, d, system_better, reference_better)
        self.readings.append((where, text, want, "PASS" if text == want else "MISMATCH"))

    def flush(self):
        if not self.table:
            return
        header = [c.strip() for c in self.table[0].strip("|").split("|")]
        body = [[c.strip() for c in line.strip("|").split("|")] for line in self.table[2:]]
        self.handle_table(self.heading, header, body)
        self.table = []

    def handle_table(self, head, header, body):
        cmp, src = self.src.cmp, self.src
        if head == "### Systems":
            for r in body:
                for c in r:
                    if tokens(c):
                        self.problems.append(f"Systems table: unexplained number in {c!r}")
            return
        key = " ".join(head.replace("### ", "").split(" ")[:2])
        ev_by_table = {"Table 1.": "pubmedqa_answer", "Table 2.": "pubmedqa_yes_no", "Table 3.": "readmit_window"}
        if key in ev_by_table:
            ev = ev_by_table[key]
            for r in body:
                system = r[0].strip("`")
                for col, text in zip(header[1:], r[1:]):
                    m = LABEL_METRIC[col]
                    self.cell(f"{key[:-1]}, {system}, {col}", text, f"comparison.json metrics.{ev}.{system}.{m}", cmp["metrics"][ev][system][m])
            return
        if key in ("Table 4.", "Table 5.", "Table 6."):
            reference = {"Table 4.": "jev", "Table 5.": "jev-raw", "Table 6.": "jev_base"}[key]
            for r in body:
                ev, m = r[0], LABEL_METRIC[r[1]]
                for (system, section, better), text, read_text in ((("arm_laya", "J1", "v0.1 better"), r[2], r[3]),
                                                                  (("s5_final_fresh_head", "J2", "candidate better"), r[4], r[5])):
                    i, c = src.comparison(section, ev, system, reference, m)
                    where = f"{key[:-1]}, {ev}, {r[1]}, {section} ({system} minus {reference})"
                    self.cell(where, text, f"comparison.json comparisons[{i}].difference", c["difference"])
                    self.reading(where, read_text, m, c["difference"], better, "Jev better")
            return
        if key == "Table 7.":
            names = {"prior": "prior", "lightgbm": "LightGBM", "laya_zeroshot": "Laya not fine-tuned"}
            for r in body:
                ev, ref, m = r[0], r[1].strip("`"), LABEL_METRIC[r[2]]
                i, c = src.comparison("J3", ev, "jev", ref, m)
                where = f"Table 7, {ev}, jev minus {ref}, {r[2]}"
                self.cell(where, r[3], f"comparison.json comparisons[{i}].difference", c["difference"])
                self.reading(where, r[4], m, c["difference"], "Jev better", f"{names[ref]} better")
            return
        if key == "Table 8.":
            cols = {"Jev requests": ("jev", "requests", None), "Billed input tokens": ("jev", "input_tokens", None),
                    "Dollars": ("jev", "dollars", 4), "Jev latency, median, ms": ("jev", "latency_ms_median", 1),
                    "Jev latency, 95th percentile, ms": ("jev", "latency_ms_p95", 1),
                    "v0.1, median, s per record": ("tf", "seconds_per_record_median", 4),
                    "v0.1, 95th percentile, s per record": ("tf", "seconds_per_record_p95", 4),
                    "v0.1, mean, s per record": ("tf", "seconds_per_record_mean", 4)}
            for r in body:
                q = r[0]
                for col, text in zip(header[1:], r[1:]):
                    kind, field, d = cols[col]
                    if q == "all":
                        if kind == "jev" and field in ("requests", "input_tokens", "dollars"):
                            self.number(f"Table 8, all, {col}", text, f"comparison.json j4.jev_total.{field}", cmp["j4"]["jev_total"][field], d)
                        elif text:
                            self.problems.append(f"Table 8, all, {col}: unexpected {text!r}")
                    elif kind == "jev":
                        self.number(f"Table 8, {q}, {col}", text, f"comparison.json j4.jev.{q}.{field}", cmp["j4"]["jev"][q][field], d)
                    else:
                        self.number(f"Table 8, {q}, {col}", text, f"timing_fiorillo.json questions.{q}.{field}", src.tim["questions"][q][field], d)
            return
        if key == "Table 9.":
            for r in body:
                field, group = r[0], r[1].strip("`")
                hits = [(i, g) for i, g in enumerate(cmp["subgroups"]) if g["field"] == field and g["group"] == group]
                if len(hits) != 1:
                    self.problems.append(f"Table 9: no single subgroup {field} {group}")
                    continue
                i, g = hits[0]
                self.number(f"Table 9, {field} {group}, Encounters", r[2], f"comparison.json subgroups[{i}].n", g["n"])
                for col, text in zip(header[3:], r[3:]):
                    m = SUB_METRIC[col]
                    self.cell(f"Table 9, {field} {group}, {col}", text, f"comparison.json subgroups[{i}].{m}", g[m])
            return
        if key == "Table 10.":
            for r in body:
                q, s = r[0], r[1].strip("`")
                z = src.zer["questions"][q][s]
                base = f"reported_zeros.json questions.{q}.{s}"
                self.rows.append((f"Table 10, {q}, {s}, Wording", r[2], f"{base}.wording", z["wording"],
                                  "PASS" if r[2] == z["wording"] else "MISMATCH"))
                self.number(f"Table 10, {q}, {s}, Test items", r[3], f"{base}.n", z["n"])
                self.number(f"Table 10, {q}, {s}, Right answer reported as 0", r[4], f"{base}.reported_zero_on_the_label",
                            z["reported_zero_on_the_label"])
                self.number(f"Table 10, {q}, {s}, as reported", r[5], f"{base}.raw_log_loss_as_reported", z["raw_log_loss_as_reported"], 4)
                self.number(f"Table 10, {q}, {s}, as read", r[6], f"{base}.raw_log_loss_as_read", z["raw_log_loss_as_read"], 4)
            return
        self.problems.append(f"table under {head!r} not handled")

    def run(self):
        cmp = self.src.cmp
        for n, line in enumerate(self.section, start=1):
            if line.startswith("|"):
                self.table.append(line)
                continue
            self.flush()
            if line.startswith("#"):
                self.heading = line
                found = tokens(line)
                if found:
                    if line.startswith(("### Table 1.", "### Table 2.", "### Table 3.")) and len(found) == 1:
                        ev = {"1": "pubmedqa_answer", "2": "pubmedqa_yes_no", "3": "readmit_window"}[line.split(" ")[2][0]]
                        self.number(f"heading of {line[4:13].strip()}", found[0], f"comparison.json metrics.{ev}.jev.n",
                                    cmp["metrics"][ev]["jev"]["n"])
                    else:
                        self.problems.append(f"heading with unexplained numbers: {line!r} {found}")
                continue
            if not line.strip():
                continue
            if line == cmp["contamination"]:
                self.rows.append(("contamination statement (whole paragraph)", "verbatim", "comparison.json contamination",
                                  "equal text", "PASS"))
                continue
            work = line
            for pattern, source, value in self.constants:
                m = re.search(pattern, work)
                if m:
                    self.number(f"line {n} (constant)", m.group(1), source, value)
                    work = work[:m.start(1)] + " " * len(m.group(1)) + work[m.end(1):]
            found = tokens(work)
            keys = self.prose.get(shape(line))
            if keys is None:
                if found:
                    self.problems.append(f"line {n}: numbers without a source key: {found}")
                continue
            if len(found) != len(keys):
                self.problems.append(f"line {n}: {len(found)} numbers found, {len(keys)} source keys")
                continue
            for k, (t, key) in enumerate(zip(found, keys), start=1):
                source, value, want = self.src.resolve(key, self.earlier)
                self.number(f"line {n}, number {k}", t, source, value, want)
        self.flush()

    def failures(self):
        return ([r for r in self.rows if r[4] != "PASS"] + [r for r in self.readings if r[3] != "PASS"] + self.problems)


def self_test(src, text):
    for i, (old, new) in enumerate(PLANTED, start=1):
        if text.count(old) != 1:
            sys.exit(f"self-test: planted error {i} cannot be placed ({old!r} is not in the document exactly once)")
        if not Check(src, text.replace(old, new)).failures():
            sys.exit(f"self-test: planted error {i} ({new!r}) was not reported")
    return len(PLANTED)


def write_document(text, check, planted):
    section = text[text.index(START):].splitlines()
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    rows, readings = check.rows, check.readings

    def where(w):
        if w.startswith("line "):
            n = int(re.match(r"line (\d+)", w).group(1))
            excerpt = section[n - 1].lstrip("- ")[:48].rstrip()
            rest = w.split(",", 1)[1].strip() if "," in w else ""
            tail = " (constant)" if w.endswith("(constant)") else ""
            return f"line {n} (\"{excerpt}…\")" + (f", {rest}" if rest else "") + tail
        return w

    def esc(x):
        return str(x).replace("|", "/")

    out = [
        "# Jev head-to-head: figure check",
        "Study: ed-decision-model (open medical typed-decision encoder built on Laya)   Prepared: 29 September 2026",
        "Sources: docs/jev_head_to_head.md (the Results section); results/jev_head_to_head/ (comparison.json, reported_zeros.json, "
        "timing_fiorillo.json, jev_choice.json, testpreds_log.json, cost.json, report_prose_keys.json, calls/ and predictions/); "
        "results/public_v0/predictions/; results/fiorillo_v0_2/predictions/; src/eval/metrics.py; docs/log.md; git log",
        "Status: complete",
        "",
        "Abbreviations: ECE is expected calibration error; AUROC is the area under the receiver operating characteristic curve; UTC is "
        "Coordinated Universal Time; HTTP is Hypertext Transfer Protocol; SHA-256 is Secure Hash Algorithm 256; J1 to J4 are the "
        "plan's comparisons (docs/prompt_session6.md).",
        "",
        "## How the check was made",
        "",
        "src/eval/check_jev_figures.py (added by correction 4; run with python3 src/eval/check_jev_figures.py after "
        f"src/eval/report_jev.py) read the Results section of docs/jev_head_to_head.md as written (SHA-256 of the file checked: {sha}), "
        "found every number in it and compared each with its source at the printed precision: a number printed with four decimals "
        "passes when it is the source value rounded to four decimals, a count when it equals the source. Table cells were matched to "
        "their sources by the table's heading and its row and column labels. Numbers in the prose were matched, in order, to the "
        "source keys that src/eval/report_jev.py writes to results/jev_head_to_head/report_prose_keys.json after checking that the "
        "section equals the one it rebuilds from the files, and each key was resolved again by this script's own code. Derived "
        "figures (the top answers, the F1 of the maybe answer, the mean probability of readmission within 30 days, the observed rate, "
        "and the count and times of the test requests) were computed again from the prediction and calls files. Every reading in "
        f"Tables 4 to 7 was checked against its interval and the direction of its metric. Before the document was checked, {planted} "
        "errors were planted in copies of it, one at a time (in table cells, prose, a count, a time, a latency, a figure quoted from "
        "the method section and a reading), and each was reported. The script checks numbers and readings, not the wording of "
        "claims: an independent review by a separate agent checked the claims against the files, and its findings (among them one "
        "readmission encounter whose top answer is an exact tie, which an earlier draft counted with the others) were fixed before "
        "the first check was run on 29 September 2026.",
        "",
        "Not counted as numbers: the names J1 to J4, v0.1, v0.2, jev-1.13.0, Jev 1.13, w1 and w2; table, correction, criterion, "
        "session, run, step and point numbers; dates; HTTP 200; commit and file names; \"95 percent\" and \"95th\"; \"30 days\" and "
        "\"30-day\" where they define the readmission levels; \"best at 0 and the slope at 1\"; \"below 1\"; \"reported 0\" and "
        "\"a 0 on\"; system names and group labels in code type; and the years inside the known contamination statement, which was "
        "checked as a whole against comparison.json. Line numbers count the heading \"## Results (test split)\" as line 1.",
        "",
        "## Result",
        "",
        f"{len(rows):,} numbers: {len(rows):,} PASS, 0 MISMATCH. {len(readings):,} readings: {len(readings):,} PASS, 0 MISMATCH.",
        "",
        "## Every number",
        "",
        "| # | Where | As written | Source | Source value | Check |",
        "|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, start=1):
        out.append(f"| {i} | {esc(where(r[0]))} | {esc(r[1])} | {esc(r[2])} | {esc(r[3])} | {r[4]} |")
    out += ["", "## Every reading", "", "| # | Where | As written | From the interval | Check |", "|---|---|---|---|---|"]
    for i, r in enumerate(readings, start=1):
        out.append(f"| {i} | {esc(r[0])} | {esc(r[1])} | {esc(r[2])} | {r[3]} |")
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")


def main():
    src = Sources()
    text = DOC.read_text(encoding="utf-8")
    planted = self_test(src, text)
    check = Check(src, text)
    failures = check.failures()
    if failures:
        for f in failures:
            print("FAIL", f)
        sys.exit(f"{len(failures)} failures; {OUT.relative_to(ROOT)} was not written")
    write_document(text, check, planted)
    print(f"self-test: {planted} planted errors, each reported. {len(check.rows):,} numbers and {len(check.readings):,} readings, "
          f"all PASS; wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
