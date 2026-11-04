"""Session 6 (docs/prompt_session6.md, step 11 and correction 4): rebuilds the Results section of docs/jev_head_to_head.md
from the result files, stops unless the document's Results section matches it character for character, and writes
results/jev_head_to_head/report_prose_keys.json: for each prose line of the section that holds numbers, the source of each of
its numbers in order, which src/eval/check_jev_figures.py resolves against the files with its own code.

The section is built from results/jev_head_to_head/ (comparison.json, reported_zeros.json, jev_choice.json, cost.json,
timing_fiorillo.json, testpreds_log.json, calls/ and predictions/), v0.1's and the v0.2 candidate's PubMedQA test
predictions, and the commit time of jev_choice.json (git). It also asserts the directions and quantifiers its prose states
("all eight ranked metrics", "except", "every") against comparison.json. It never writes the document.

Usage: python3 src/eval/report_jev.py
"""
import csv
import datetime as dt
import difflib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
J = ROOT / "results" / "jev_head_to_head"
DOC = ROOT / "docs" / "jev_head_to_head.md"
KEYS_OUT = J / "report_prose_keys.json"
CHOICE_COMMIT = "1456edc"  # the commit that holds jev_choice.json (docs/log.md, session 6, step 8)
START = "## Results (test split)"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def commit_time_utc(rev):
    iso = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%cI", rev], capture_output=True, text=True,
                         check=True).stdout.strip()
    return dt.datetime.fromisoformat(iso).astimezone(dt.timezone.utc).strftime("%H:%M:%S")


C = read_json(J / "comparison.json")
Z = read_json(J / "reported_zeros.json")
K = read_json(J / "jev_choice.json")
X = read_json(J / "cost.json")
T = read_json(J / "timing_fiorillo.json")
L = read_json(J / "testpreds_log.json")
FACTS = {"choice_commit_utc": commit_time_utc(CHOICE_COMMIT)}

LOWER = {"log_loss", "brier", "ece"}
UNRANKED = {"calibration_intercept_30d", "calibration_slope_30d"}
METRIC_LABEL = {
    "log_loss": "Log loss", "brier": "Brier score", "ece": "ECE", "accuracy": "Accuracy", "macro_f1": "Macro-F1",
    "macro_f1_tuned": "Macro-F1, decision weights", "quadratic_weighted_kappa": "Quadratic weighted kappa",
    "auroc_30d": "AUROC, 30 days", "calibration_intercept_30d": "Calibration intercept, 30 days",
    "calibration_slope_30d": "Calibration slope, 30 days"}
SUB_LABEL = {"observed_30d": "Observed rate", "expected_30d": "Expected rate", "observed_expected_30d": "Observed/expected",
             "calibration_intercept_30d": "Calibration intercept", "calibration_slope_30d": "Calibration slope", "ece": "ECE"}
SYSTEM_ORDER = ["jev", "jev-raw", "jev_base", "jev_base-raw", "arm_laya", "arm_laya-raw", "s5_final_fresh_head",
                "s5_final_fresh_head-raw", "laya_zeroshot", "laya_zeroshot-raw", "lightgbm", "prior"]
EVALS = ["pubmedqa_answer", "pubmedqa_yes_no", "readmit_window"]


def f4(x):
    s = f"{x:.4f}"
    return "0.0000" if s == "-0.0000" else s


def cell(d):
    if d["estimate"] is None:
        return "not computed (constant prediction)"
    return f"{f4(d['estimate'])} ({f4(d['low'])} to {f4(d['high'])})"


def comp(section, ev, system, reference, metric):
    hits = [r for r in C["comparisons"] if (r["section"], r["evaluation"], r["system"], r["reference"], r["metric"])
            == (section, ev, system, reference, metric)]
    assert len(hits) == 1, (section, ev, system, reference, metric)
    return hits[0]


def reading(metric, d, better_system, better_reference):
    """Reading of a difference 'system minus reference'."""
    if metric in UNRANKED:
        return "not ranked"
    if d["low"] <= 0 <= d["high"]:
        return "no difference detected"
    positive = d["estimate"] > 0
    if metric in LOWER:
        return better_reference if positive else better_system
    return better_system if positive else better_reference


def load_pred(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    y = np.array([int(r["label"]) for r in rows])
    p = np.array([[float(r["p0"]), float(r["p1"]), float(r["p2"])] for r in rows])
    return y, p


def f1_of(y, p, c):
    a = p.argmax(1)
    tp, fp, fn = ((a == c) & (y == c)).sum(), ((a == c) & (y != c)).sum(), ((a != c) & (y == c)).sum()
    return 0.0 if tp == 0 else float(2 * tp / (2 * tp + fp + fn))


# ---------- derived values, from the prediction and calls files ----------
P = J / "predictions"
DERIVED = {}
y, p = load_pred(P / "jev_pubmedqa_answer_test.csv")
DERIVED["jev_top_maybe"] = int((p.argmax(1) == 2).sum())
DERIVED["jev_right_maybe"] = int(((p.argmax(1) == 2) & (y == 2)).sum())
DERIVED["maybe_items"] = int((y == 2).sum())
DERIVED["pubmedqa_items"] = len(y)
for name, path in (("v01_top_maybe", ROOT / "results/public_v0/predictions/arm_laya_pubmedqa_answer_test.csv"),
                   ("cand_top_maybe", ROOT / "results/fiorillo_v0_2/predictions/s5_final_fresh_head_pubmedqa_answer_test.csv")):
    DERIVED[name] = int((load_pred(path)[1].argmax(1) == 2).sum())
DERIVED["jev_f1_maybe"] = f1_of(y, p, 2)
yv, pv = load_pred(ROOT / "results/public_v0/predictions/arm_laya_pubmedqa_answer_test.csv")
DERIVED["v01_f1_maybe"] = f1_of(yv, pv, 2)
DERIVED["maybe_share_of_macro_f1_gap"] = (DERIVED["jev_f1_maybe"] - DERIVED["v01_f1_maybe"]) / 3
y, p = load_pred(P / "jev_readmit_window_test.csv")
DERIVED["jev_top_not_readmitted"] = int(((p[:, 0] > p[:, 1]) & (p[:, 0] > p[:, 2])).sum())
tie = np.isclose(p, p.max(1, keepdims=True), rtol=0, atol=1e-12).sum(1) > 1
DERIVED["jev_ties"] = int(tie.sum())
(ti,) = np.where(tie)
DERIVED["jev_tie_label"] = int(y[ti[0]])
DERIVED["readmit_encounters"] = len(y)
DERIVED["jev_mean_p30"] = float(p[:, 2].mean())
DERIVED["observed_30"] = int((y == 2).sum())
DERIVED["observed_rate_30"] = float((y == 2).mean())
yr, pr = load_pred(P / "jev-raw_readmit_window_test.csv")
DERIVED["jevraw_top_not_readmitted"] = int(((pr[:, 0] > pr[:, 1]) & (pr[:, 0] > pr[:, 2])).sum())
DERIVED["jevraw_tie_p0"] = float(pr[ti[0], 0])
DERIVED["jevraw_tie_p2"] = float(pr[ti[0], 2])
DERIVED["pilot_unanswered"] = 40 - X["stages"]["pilot"]["requests"]
DERIVED["pilot_and_validation_dollars"] = X["stages"]["pilot"]["dollars"] + X["stages"]["validation"]["dollars"]
DERIVED["clip_nats"] = float(-np.log(1e-12))
DERIVED["jevraw_mean_p30"] = float(pr[:, 2].mean())
calls = []
for f in sorted((J / "calls").glob("test_*.csv")):
    calls += list(csv.DictReader(open(f, encoding="utf-8")))
DERIVED["test_requests"] = len(calls)
DERIVED["test_http_200"] = sum(1 for r in calls if r["status"] == "200")
DERIVED["test_first_utc"] = min(r["time_utc"] for r in calls)[11:19]
DERIVED["test_last_utc"] = max(r["time_utc"] for r in calls)[11:19]
assert DERIVED["test_http_200"] == DERIVED["test_requests"] == 14496
assert {r["model"] for r in calls} == {"jev-1.13.0"}
assert DERIVED["jev_top_not_readmitted"] == DERIVED["jevraw_top_not_readmitted"] == DERIVED["readmit_encounters"] - 1
assert DERIVED["jev_ties"] == 1 and DERIVED["jev_tie_label"] == 2 and DERIVED["jevraw_tie_p0"] == DERIVED["jevraw_tie_p2"]

# ---------- prose with source keys ----------
KEYRE = re.compile(r"\{\{([^}]+)\}\}")


def value(key):
    """(value, text) for a source key."""
    kind, *a = key.split("|")
    if kind == "M":  # M|evaluation|system|metric|part
        v = C["metrics"][a[0]][a[1]][a[2]][a[3]]
        return v, f4(v)
    if kind == "C":  # C|section|evaluation|system|reference|metric|part[|abs]
        v = comp(*a[:5])["difference"][a[5]]
        if len(a) > 6 and a[6] == "abs":
            v = abs(v)
        return v, f4(v)
    if kind == "S":  # S|field|group|metric|part  (subgroups), or S|min|metric / S|max|metric over group estimates
        if a[0] in ("min", "max", "maxhigh"):
            vals = [g[a[1]]["high" if a[0] == "maxhigh" else "estimate"] for g in C["subgroups"]]
            v = min(vals) if a[0] == "min" else max(vals)
            return v, f4(v)
        g = [g for g in C["subgroups"] if g["field"] == a[0] and g["group"] == a[1]][0]
        v = g[a[2]][a[3]]
        return v, f4(v)
    if kind == "K":  # K|question|path...
        v = K["questions"][a[0]]
        for step in a[1:]:
            v = v[int(step)] if isinstance(v, list) else v[step]
        return v, f4(v)
    if kind == "W":  # W|system|index  decision weights in comparison.json
        v = C["decision_weights_readmit_window"][a[0]]["weights"][int(a[1])]
        return v, f4(v)
    if kind == "Z":  # Z|question|system|field
        v = Z["questions"][a[0]][a[1]][a[2]]
        return v, (f"{v:,}" if isinstance(v, int) else f4(v))
    if kind == "J4":  # J4|question|field
        v = C["j4"]["jev"][a[0]][a[1]]
        if a[1].startswith("latency"):
            return v, f"{v:.1f}"
        if a[1] == "dollars":
            return v, f4(v)
        return v, f"{v:,}"
    if kind == "JT":  # JT|field  jev_total in comparison.json
        v = C["j4"]["jev_total"][a[0]]
        return v, (f4(v) if a[0] == "dollars" else f"{v:,}")
    if kind == "TF":  # TF|question|field  timing_fiorillo.json
        v = T["questions"][a[0]][a[1]]
        if a[1].startswith("max_abs"):
            return v, f4(v)
        if isinstance(v, int):
            return v, f"{v:,}"
        return v, (f"{v:.2f}" if a[1] == "load_seconds_not_counted" else f4(v))
    if kind == "D":  # D|name  derived
        v = DERIVED[a[0]]
        if isinstance(v, str):
            return v, v
        if a[0] in ("jevraw_tie_p0", "jevraw_tie_p2"):
            return v, f"{v:.2f}"
        if a[0] == "clip_nats":
            return v, f"{v:.1f}"
        return v, (f"{v:,}" if isinstance(v, int) else f4(v))
    if kind == "Q":  # Q|text  a figure quoted from the method section written before the runs
        return a[0], a[0]
    if kind == "G":  # G|name  git facts
        v = FACTS[a[0]]
        return v, str(v)
    if kind == "L":  # L|field testpreds_log
        v = L[a[0]]
        if a[0] == "jev_choice_sha256":
            return v, v[:8] + "…"
        return v, v[11:19]
    if kind == "SET":  # SET|field settings in comparison.json
        v = C["settings"][a[0]]
        return v, (str(v) if a[0] == "seed" else f"{v:,}" if isinstance(v, int) else str(v))
    if kind == "N":  # N|evaluation  rows in the metrics
        v = C["metrics"][a[0]]["jev"]["n"]
        return v, f"{v:,}"
    if kind == "CST":  # CST|path in cost.json
        v = X
        for step in a:
            v = v[step]
        return v, (f"{v:,}" if isinstance(v, int) else f4(v))
    raise KeyError(key)


def render(line):
    keys = KEYRE.findall(line)
    return KEYRE.sub(lambda m: value(m.group(1))[1], line), keys


PROSE_KEYS = []


def prose(lines, out):
    for line in lines:
        text, keys = render(line)
        if keys:
            PROSE_KEYS.append({"text": text, "keys": keys})
        out.append(text)


def row(cells):
    return "| " + " | ".join(cells) + " |"


out = []
# ---------- the section ----------
prose([
    "## Results (test split)",
    "",
    "Written on 29 September 2026 from results/jev_head_to_head/comparison.json, which src/eval/compare_jev.py wrote at about "
    "02:18 UTC, with reported_zeros.json, timing_fiorillo.json, jev_choice.json, testpreds_log.json, cost.json, the calls files and "
    "the prediction files in the same folder, and v0.1's and the v0.2 candidate's PubMedQA test predictions "
    "(results/public_v0/predictions/ and results/fiorillo_v0_2/predictions/). Every number in this section is listed with its "
    "source in docs/jev_head_to_head_figure_check.md. Nothing in this section is published unless TypeSafe answers yes in writing "
    "(correction 2).",
    "",
    C["contamination"],
    "",
    "### The test stage",
    "",
    "- Jev's test predictions were made once. The test stage began at {{L|test_stage_start_utc}} UTC on 29 September 2026 "
    "(testpreds_log.json), after jev_choice.json was committed at {{G|choice_commit_utc}} UTC (commit 1456edc); the SHA-256 that "
    "testpreds_log.json records for jev_choice.json ({{L|jev_choice_sha256}}) is the committed file's. All {{D|test_requests}} test "
    "requests ({{D|pubmedqa_items}} PubMedQA items on base; {{D|readmit_encounters}} readmission encounters on w1 and again on base) "
    "returned HTTP 200 from jev-1.13.0, between {{D|test_first_utc}} and {{D|test_last_utc}} UTC (the calls files). The section How each "
    "stage is run gave the test stage 7,498 or 14,996 requests; that was incomplete, because each question's second wording is sent only "
    "when base is not chosen, and with one question on base and the other not, the count is {{D|test_requests}}.",
    "- Other figures written in the method section before the runs: the pilot answered {{CST|stages|pilot|requests}} of its "
    "{{Q|40}} requests before correction 3, and the other {{D|pilot_unanswered}} were sent by the validation stage; the estimate made "
    "before the pilot, at {{Q|0.25}} tokens a character (about ${{Q|0.22}} for the validation stage and at most ${{Q|0.17}} for the "
    "test stage), was below the spend (${{D|pilot_and_validation_dollars}} for the pilot and validation stages together and "
    "${{CST|stages|test|dollars}} for the test stage, cost.json); the pilot measured {{CST|tokens_per_char}} tokens a character.",
    "- Chosen on validation (jev_choice.json): for PubMedQA the question bank's wording (base), temperature "
    "{{K|pubmedqa_answer|temperature}}; for readmission w1, temperature {{K|readmit_window|temperature}}, decision weights "
    "{{W|jev|0}}, {{W|jev|1}} and {{W|jev|2}}. Jev on base for readmission (jev_base) uses base's own temperature, "
    "{{K|readmit_window|wordings|base|temperature}}, and its own decision weights ({{W|jev_base|0}}, {{W|jev_base|1}} and "
    "{{W|jev_base|2}}).",
    "- Every Jev prediction file has a row for every test record ({{D|pubmedqa_items}} for PubMedQA, {{D|readmit_encounters}} for "
    "readmission), and compare_jev.py, which stops on a missing row or on a label that differs from the records, ran to the end.",
    "- Two prediction files are missing by design, not NOT BUILT: jev_base and jev_base-raw for PubMedQA, which comparison.json lists "
    "once for each PubMedQA evaluation (four entries). Base was chosen for PubMedQA, so jev is Jev on base there and the test stage "
    "sent no second wording. comparison.json lists nothing as not built.",
    "- The v0.2 candidate is s5_final_fresh_head (results/fiorillo_v0_2/release_candidate.json). It was not released: session 5's "
    "criterion 4 was not met (docs/closeout_session5.md).",
    "",
    "### How to read the tables",
    "",
    "- A cell gives the estimate and its 95 percent interval, rounded to four decimals from comparison.json, which keeps six. "
    "Intervals come from {{SET|resamples}} bootstrap resamples of test rows (seed {{SET|seed}}, percentile method); a difference, always "
    "\"system minus reference\", uses the same resamples for both (paired).",
    "- Lower is better for log loss, Brier score and ECE. Higher is better for accuracy, macro-F1 (with or without decision weights), "
    "quadratic weighted kappa and AUROC. The calibration intercept is best at 0 and the slope at 1, so differences in these two are "
    "not ranked.",
    "- A difference whose interval includes zero is read as no difference detected, never as equivalence.",
    "- Resampling inflates ECE, so an ECE interval can lie above its estimate: v0.1's ECE on pubmedqa_answer is "
    "{{M|pubmedqa_answer|arm_laya|ece|estimate}}, with an interval of {{M|pubmedqa_answer|arm_laya|ece|low}} to "
    "{{M|pubmedqa_answer|arm_laya|ece|high}}.",
    "- Decision weights (readmission, macro-F1 with decision weights) are fitted on each system's validation predictions and held "
    "fixed in the resamples, so those intervals leave out the uncertainty of choosing the weights. For jev-raw the fitted weight of the "
    "third level is {{W|jev-raw|2}}, the top of the grid session 4 fixed, so its macro-F1 with decision weights may be held down by "
    "the grid.",
    "- pubmedqa_answer: the {{N|pubmedqa_answer}} official PubMedQA test items, three answers (yes, no, maybe). pubmedqa_yes_no: the "
    "{{N|pubmedqa_yes_no}} of them labeled yes or no, with each system's three-answer probabilities renormalized over yes and no. "
    "readmit_window: {{N|readmit_window}} test encounters, three levels (not readmitted; readmitted after more than 30 days; within 30 "
    "days); the 30-day metrics use the probability of the third level.",
    "",
    "### Systems",
    "",
    "| Name in the files | What it is |",
    "|---|---|",
    "| `jev`, `jev-raw` | Jev (jev-1.13.0), zero-shot, one question per request, on the chosen wording, with and without its "
    "temperature; both with correction 3's reading of reported zeros |",
    "| `jev_base`, `jev_base-raw` | Jev on the question bank's wording, readmission only (sensitivity analysis) |",
    "| `arm_laya`, `arm_laya-raw` | Fiorillo v0.1 (session 4, run 3; the released model), with and without its temperatures |",
    "| `s5_final_fresh_head`, `s5_final_fresh_head-raw` | the v0.2 candidate (session 5; not released), with and without its temperatures |",
    "| `laya_zeroshot`, `laya_zeroshot-raw` | Laya not fine-tuned (session 4), with and without a temperature fitted on validation |",
    "| `lightgbm` | session 4's LightGBM on the readmission records (readmission only) |",
    "| `prior` | the label frequencies of the training split |",
    "",
    "### What the comparisons show",
    "",
    "- PubMedQA, three answers (J1). Jev with its temperature had a lower log loss than v0.1, "
    "{{M|pubmedqa_answer|jev|log_loss|estimate}} against {{M|pubmedqa_answer|arm_laya|log_loss|estimate}}: v0.1 minus Jev "
    "{{C|J1|pubmedqa_answer|arm_laya|jev|log_loss|estimate}} ({{C|J1|pubmedqa_answer|arm_laya|jev|log_loss|low}} to "
    "{{C|J1|pubmedqa_answer|arm_laya|jev|log_loss|high}}). Its Brier score was lower, and its accuracy "
    "({{M|pubmedqa_answer|jev|accuracy|estimate}} against {{M|pubmedqa_answer|arm_laya|accuracy|estimate}}) and macro-F1 "
    "({{M|pubmedqa_answer|jev|macro_f1|estimate}} against {{M|pubmedqa_answer|arm_laya|macro_f1|estimate}}) were higher. For ECE no "
    "difference was detected: {{C|J1|pubmedqa_answer|arm_laya|jev|ece|estimate}} ({{C|J1|pubmedqa_answer|arm_laya|jev|ece|low}} to "
    "{{C|J1|pubmedqa_answer|arm_laya|jev|ece|high}}), which excludes v0.1's ECE being more than "
    "{{C|J1|pubmedqa_answer|arm_laya|jev|ece|high}} above Jev's or more than {{C|J1|pubmedqa_answer|arm_laya|jev|ece|low|abs}} below it.",
    "- Jev gave maybe as its top answer for {{D|jev_top_maybe}} of the {{D|pubmedqa_items}} items and was right on "
    "{{D|jev_right_maybe}} of the {{D|maybe_items}} maybe items; v0.1 and the v0.2 candidate never did ({{D|v01_top_maybe}} and "
    "{{D|cand_top_maybe}} of {{D|pubmedqa_items}} items). Jev's F1 on the maybe answer is {{D|jev_f1_maybe}} against v0.1's "
    "{{D|v01_f1_maybe}}, which accounts for {{D|maybe_share_of_macro_f1_gap}} of the {{C|J1|pubmedqa_answer|arm_laya|jev|macro_f1|estimate|abs}} "
    "difference in macro-F1; the rest comes from the yes and no answers (all derived from the three prediction files).",
    "- PubMedQA, yes-or-no items (J1). Jev's accuracy was {{M|pubmedqa_yes_no|jev|accuracy|estimate}} against v0.1's "
    "{{M|pubmedqa_yes_no|arm_laya|accuracy|estimate}}, and its log loss {{M|pubmedqa_yes_no|jev|log_loss|estimate}} against "
    "{{M|pubmedqa_yes_no|arm_laya|log_loss|estimate}}: v0.1 minus Jev {{C|J1|pubmedqa_yes_no|arm_laya|jev|log_loss|estimate}} "
    "({{C|J1|pubmedqa_yes_no|arm_laya|jev|log_loss|low}} to {{C|J1|pubmedqa_yes_no|arm_laya|jev|log_loss|high}}). For ECE no "
    "difference was detected ({{C|J1|pubmedqa_yes_no|arm_laya|jev|ece|estimate}}, {{C|J1|pubmedqa_yes_no|arm_laya|jev|ece|low}} to "
    "{{C|J1|pubmedqa_yes_no|arm_laya|jev|ece|high}}), which excludes v0.1's ECE being more than "
    "{{C|J1|pubmedqa_yes_no|arm_laya|jev|ece|high}} above Jev's or more than {{C|J1|pubmedqa_yes_no|arm_laya|jev|ece|low|abs}} "
    "below it.",
    "- Without its temperature (jev-raw: Jev's probabilities without the temperature, with correction 3's reading of reported zeros; "
    "Table 10), Jev's three-answer log loss was {{M|pubmedqa_answer|jev-raw|log_loss|estimate}}, and against v0.1 no difference was "
    "detected ({{C|J1|pubmedqa_answer|arm_laya|jev-raw|log_loss|estimate}}, {{C|J1|pubmedqa_answer|arm_laya|jev-raw|log_loss|low}} to "
    "{{C|J1|pubmedqa_answer|arm_laya|jev-raw|log_loss|high}}), an interval that excludes an advantage larger than "
    "{{C|J1|pubmedqa_answer|arm_laya|jev-raw|log_loss|low|abs}} for v0.1 or larger than "
    "{{C|J1|pubmedqa_answer|arm_laya|jev-raw|log_loss|high}} for Jev. Raw Jev's Brier score was still lower (v0.1 minus raw Jev "
    "{{C|J1|pubmedqa_answer|arm_laya|jev-raw|brier|estimate}}, {{C|J1|pubmedqa_answer|arm_laya|jev-raw|brier|low}} to "
    "{{C|J1|pubmedqa_answer|arm_laya|jev-raw|brier|high}}), and v0.1's ECE was lower ({{M|pubmedqa_answer|arm_laya|ece|estimate}} "
    "against {{M|pubmedqa_answer|jev-raw|ece|estimate}}). On the yes-or-no items raw Jev's log loss was still lower than v0.1's "
    "({{M|pubmedqa_yes_no|jev-raw|log_loss|estimate}} against {{M|pubmedqa_yes_no|arm_laya|log_loss|estimate}}; v0.1 minus raw Jev "
    "{{C|J1|pubmedqa_yes_no|arm_laya|jev-raw|log_loss|estimate}}, {{C|J1|pubmedqa_yes_no|arm_laya|jev-raw|log_loss|low}} to "
    "{{C|J1|pubmedqa_yes_no|arm_laya|jev-raw|log_loss|high}}). A temperature does not change the top answer, so accuracy and "
    "macro-F1 are the same with and without it.",
    "- Readmission (J1). Jev was worse than v0.1 on all eight ranked metrics. Its log loss was "
    "{{M|readmit_window|jev|log_loss|estimate}} against {{M|readmit_window|arm_laya|log_loss|estimate}}: v0.1 minus Jev "
    "{{C|J1|readmit_window|arm_laya|jev|log_loss|estimate}} ({{C|J1|readmit_window|arm_laya|jev|log_loss|low}} to "
    "{{C|J1|readmit_window|arm_laya|jev|log_loss|high}}). Its AUROC for readmission within 30 days was "
    "{{M|readmit_window|jev|auroc_30d|estimate}} against {{M|readmit_window|arm_laya|auroc_30d|estimate}} (v0.1 minus Jev "
    "{{C|J1|readmit_window|arm_laya|jev|auroc_30d|estimate}}, {{C|J1|readmit_window|arm_laya|jev|auroc_30d|low}} to "
    "{{C|J1|readmit_window|arm_laya|jev|auroc_30d|high}}). Jev's log loss was also above the prior's, "
    "{{M|readmit_window|prior|log_loss|estimate}} (Jev minus the prior {{C|J3|readmit_window|jev|prior|log_loss|estimate}}, "
    "{{C|J3|readmit_window|jev|prior|log_loss|low}} to {{C|J3|readmit_window|jev|prior|log_loss|high}}), and LightGBM's, "
    "{{M|readmit_window|lightgbm|log_loss|estimate}}.",
    "- Jev's top answer was \"not readmitted\" for {{D|jev_top_not_readmitted}} of the {{D|readmit_encounters}} test encounters, "
    "with and without its temperature. The other, a readmission within 30 days, was an exact tie between \"not readmitted\" and "
    "\"within 30 days\" ({{D|jevraw_tie_p0}} each as reported), which the metrics count as \"not readmitted\" (the first of equal "
    "values); so Jev's accuracy, macro-F1 and quadratic weighted kappa equal the prior's (derived from the prediction files). Its "
    "probabilities still ranked the encounters a little: AUROC within 30 days {{M|readmit_window|jev|auroc_30d|estimate}} "
    "({{M|readmit_window|jev|auroc_30d|low}} to {{M|readmit_window|jev|auroc_30d|high}}), above chance.",
    "- Calibration for readmission within 30 days. Without its temperature, Jev's mean probability of readmission within 30 days was "
    "{{D|jevraw_mean_p30}}; with it, {{D|jev_mean_p30}}; the observed rate was {{D|observed_rate_30}} ({{D|observed_30}} of "
    "{{D|readmit_encounters}} encounters; derived from the prediction files). One temperature flattens all three levels together: it "
    "brought Jev's ECE down from {{M|readmit_window|jev-raw|ece|estimate}} to {{M|readmit_window|jev|ece|estimate}}, but put "
    "readmission within 30 days well above the observed rate (calibration intercept "
    "{{M|readmit_window|jev|calibration_intercept_30d|estimate}}, against {{M|readmit_window|arm_laya|calibration_intercept_30d|estimate}} "
    "for v0.1). The same holds in every subgroup (Table 9): Jev's expected rate lies between {{S|min|expected_30d}} and "
    "{{S|max|expected_30d}} in every group, the observed rates between {{S|min|observed_30d}} and {{S|max|observed_30d}}, and every "
    "group's observed/expected interval lies below 1 (the highest upper end is {{S|maxhigh|observed_expected_30d}}).",
    "- The v0.2 candidate (J2) gets the same reading as v0.1 on every metric of every evaluation (Table 4; log loss, candidate minus "
    "Jev: PubMedQA, three answers, {{C|J2|pubmedqa_answer|s5_final_fresh_head|jev|log_loss|estimate}}, "
    "{{C|J2|pubmedqa_answer|s5_final_fresh_head|jev|log_loss|low}} to {{C|J2|pubmedqa_answer|s5_final_fresh_head|jev|log_loss|high}}; "
    "readmission {{C|J2|readmit_window|s5_final_fresh_head|jev|log_loss|estimate}}, "
    "{{C|J2|readmit_window|s5_final_fresh_head|jev|log_loss|low}} to {{C|J2|readmit_window|s5_final_fresh_head|jev|log_loss|high}}), "
    "except ECE on readmission, where no difference was detected between the candidate and Jev "
    "({{C|J2|readmit_window|s5_final_fresh_head|jev|ece|estimate}}, {{C|J2|readmit_window|s5_final_fresh_head|jev|ece|low}} to "
    "{{C|J2|readmit_window|s5_final_fresh_head|jev|ece|high}}), an interval that excludes an ECE for the candidate more than "
    "{{C|J2|readmit_window|s5_final_fresh_head|jev|ece|low|abs}} below Jev's or more than "
    "{{C|J2|readmit_window|s5_final_fresh_head|jev|ece|high}} above it.",
    "- Sensitivity analyses. On readmission, v0.1 was better than Jev on all eight ranked metrics against Jev without its temperature "
    "and against Jev on the question bank's wording as well (Tables 5 and 6); so was the candidate, except ECE against Jev on the "
    "question bank's wording (no difference detected: {{C|J2|readmit_window|s5_final_fresh_head|jev_base|ece|estimate}}, "
    "{{C|J2|readmit_window|s5_final_fresh_head|jev_base|ece|low}} to {{C|J2|readmit_window|s5_final_fresh_head|jev_base|ece|high}}). "
    "On PubMedQA the only sensitivity analysis is Jev without its temperature, above.",
    "- J3 (Table 7). Jev's log loss was lower than that of Laya not fine-tuned, the other typed-decision model not trained on these "
    "questions, on every evaluation (Jev minus Laya {{C|J3|pubmedqa_answer|jev|laya_zeroshot|log_loss|estimate}}, "
    "{{C|J3|pubmedqa_yes_no|jev|laya_zeroshot|log_loss|estimate}} and {{C|J3|readmit_window|jev|laya_zeroshot|log_loss|estimate}}), "
    "and lower than the prior's on PubMedQA ({{C|J3|pubmedqa_answer|jev|prior|log_loss|estimate}}; yes-or-no items "
    "{{C|J3|pubmedqa_yes_no|jev|prior|log_loss|estimate}}). Against LightGBM on readmission Jev was worse on all three metrics "
    "compared (AUROC within 30 days {{C|J3|readmit_window|jev|lightgbm|auroc_30d|estimate}}, log loss "
    "{{C|J3|readmit_window|jev|lightgbm|log_loss|estimate}}, ECE {{C|J3|readmit_window|jev|lightgbm|ece|estimate}}).",
    "- Reported zeros (correction 3). Jev reported 0 for the right answer on {{Z|pubmedqa_answer|jev|reported_zero_on_the_label}} "
    "of the {{Z|pubmedqa_answer|jev|n}} PubMedQA test items and on {{Z|readmit_window|jev|reported_zero_on_the_label}} of the "
    "{{Z|readmit_window|jev|n}} readmission encounters with w1 ({{Z|readmit_window|jev_base|reported_zero_on_the_label}} with base). "
    "Read as reported, the log loss without the temperature would be {{Z|pubmedqa_answer|jev|raw_log_loss_as_reported}} and "
    "{{Z|readmit_window|jev|raw_log_loss_as_reported}} instead of {{Z|pubmedqa_answer|jev|raw_log_loss_as_read}} and "
    "{{Z|readmit_window|jev|raw_log_loss_as_read}} (Table 10).",
    "- J4 (descriptive). The session's {{JT|requests}} Jev requests (validation and test, every wording) were billed "
    "{{JT|input_tokens}} input tokens, ${{JT|dollars}}. Jev's median latency per request, timed on the Mac with the network "
    "included, was {{J4|pubmedqa_answer|latency_ms_median}} ms for PubMedQA and {{J4|readmit_window|latency_ms_median}} ms for "
    "readmission. v0.1's model took a median {{TF|pubmedqa_answer|seconds_per_record_median}} s and "
    "{{TF|readmit_window|seconds_per_record_median}} s per record on the linked shell's CPU ({{TF|pubmedqa_answer|threads}} threads, "
    "batch {{TF|pubmedqa_answer|batch}}), measured with a substitute for the script J4 names (the note under Table 8). The two were "
    "measured on different machines and in different ways and are not compared statistically.",
    "",
], out)


def system_table(ev, title):
    metrics = [m for m in next(iter(C["metrics"][ev].values())) if m != "n"]
    out.append(f"### {title}")
    out.append("")
    out.append(row(["System"] + [METRIC_LABEL[m] for m in metrics]))
    out.append(row(["---"] * (len(metrics) + 1)))
    for s in SYSTEM_ORDER:
        if s in C["metrics"][ev]:
            out.append(row([f"`{s}`"] + [cell(C["metrics"][ev][s][m]) for m in metrics]))
    out.append("")


system_table("pubmedqa_answer", f"Table 1. pubmedqa_answer, every system ({C['metrics']['pubmedqa_answer']['jev']['n']:,} test items)")
system_table("pubmedqa_yes_no", f"Table 2. pubmedqa_yes_no, every system ({C['metrics']['pubmedqa_yes_no']['jev']['n']:,} test items "
                                "labeled yes or no)")
system_table("readmit_window", f"Table 3. readmit_window, every system ({C['metrics']['readmit_window']['jev']['n']:,} test encounters)")
out.append("The prior's calibration slope cannot be computed because its prediction is the same for every encounter.")
out.append("")


def j12_table(title, reference, evals, note=None):
    out.append(f"### {title}")
    out.append("")
    if note:
        out.append(note)
        out.append("")
    out.append(row(["Evaluation", "Metric", "v0.1 minus Jev (J1)", "Reading", "v0.2 candidate minus Jev (J2)", "Reading"]))
    out.append(row(["---"] * 6))
    for ev in evals:
        for m in (["log_loss", "brier", "ece", "accuracy", "macro_f1"] + (["macro_f1_tuned", "quadratic_weighted_kappa", "auroc_30d",
                  "calibration_intercept_30d", "calibration_slope_30d"] if ev == "readmit_window" else [])):
            a = comp("J1", ev, "arm_laya", reference, m)["difference"]
            b = comp("J2", ev, "s5_final_fresh_head", reference, m)["difference"]
            out.append(row([ev, METRIC_LABEL[m], cell(a), reading(m, a, "v0.1 better", "Jev better"), cell(b),
                            reading(m, b, "candidate better", "Jev better")]))
    out.append("")


j12_table("Table 4. J1 and J2: Fiorillo minus Jev with its temperature (primary)", "jev", EVALS)
j12_table("Table 5. Sensitivity: Fiorillo minus Jev without its temperature (jev-raw)", "jev-raw", EVALS)
j12_table("Table 6. Sensitivity: Fiorillo minus Jev on the question bank's wording (jev_base), readmission only", "jev_base",
          ["readmit_window"])

out.append("### Table 7. J3: Jev minus the prior, LightGBM and Laya not fine-tuned")
out.append("")
out.append(row(["Evaluation", "Reference", "Metric", "Jev minus reference", "Reading"]))
out.append(row(["---"] * 5))
REF_LABEL = {"prior": "prior", "lightgbm": "LightGBM", "laya_zeroshot": "Laya not fine-tuned"}
for ev in EVALS:
    for r in [r for r in C["comparisons"] if r["section"] == "J3" and r["evaluation"] == ev]:
        d = r["difference"]
        out.append(row([ev, f"`{r['reference']}`", METRIC_LABEL[r["metric"]], cell(d),
                        reading(r["metric"], d, "Jev better", f"{REF_LABEL[r['reference']]} better")]))
out.append("")
out.append("On pubmedqa_yes_no the prior is renormalized over yes and no.")
out.append("")

out.append("### Table 8. J4: cost and speed (descriptive)")
out.append("")
out.append(row(["Question", "Jev requests", "Billed input tokens", "Dollars", "Jev latency, median, ms",
                "Jev latency, 95th percentile, ms", "v0.1, median, s per record", "v0.1, 95th percentile, s per record",
                "v0.1, mean, s per record"]))
out.append(row(["---"] * 9))
for q in ("pubmedqa_answer", "readmit_window"):
    j, t = C["j4"]["jev"][q], T["questions"][q]
    out.append(row([q, f"{j['requests']:,}", f"{j['input_tokens']:,}", f4(j["dollars"]), f"{j['latency_ms_median']:.1f}",
                    f"{j['latency_ms_p95']:.1f}", f4(t["seconds_per_record_median"]), f4(t["seconds_per_record_p95"]),
                    f4(t["seconds_per_record_mean"])]))
jt = C["j4"]["jev_total"]
out.append(row(["all", f"{jt['requests']:,}", f"{jt['input_tokens']:,}", f4(jt["dollars"]), "", "", "", "", ""]))
out.append("")
prose([
    "Jev's requests cover the whole session (validation and test, every wording), and its latency was timed on the Mac from "
    "opening a new connection for the request to reading its answer, network included; its 95th percentile is numpy's "
    "interpolated percentile. v0.1 was "
    "timed by src/eval/time_fiorillo.py, a substitute for the src/eval/run_laya_model.py that J4 names (step 10 was NOT BUILT as "
    "specified; docs/log.md and docs/closeout_session6.md), on the first {{TF|pubmedqa_answer|n_records}} test records of each "
    "question, batch {{TF|pubmedqa_answer|batch}}, {{TF|pubmedqa_answer|threads}} threads, with its own temperatures, on the linked "
    "shell's CPU (a Linux virtual machine on the Mac). Its timed loop covers the model's forward pass for one record; loading "
    "({{TF|pubmedqa_answer|load_seconds_not_counted}} s and {{TF|readmit_window|load_seconds_not_counted}} s), tokenizing and "
    "building the items, and one warm-up record were not counted, and its 95th percentile is the 95th of the "
    "{{TF|pubmedqa_answer|n_records}} sorted times. Its "
    "probabilities matched v0.1's evaluation predictions for the same records to within "
    "{{TF|pubmedqa_answer|max_abs_difference_from_evaluation_probabilities}} and "
    "{{TF|readmit_window|max_abs_difference_from_evaluation_probabilities}}. Different machines and conditions; not compared "
    "statistically.",
    "",
], out)

out.append("### Table 9. Subgroups: Jev's calibration for readmission within 30 days")
out.append("")
prose([
    "Session 4's subgroup rule: sex, age band and race, groups of at least {{SET|subgroup_min_rows}} test encounters. Race is not in "
    "the state sent to Jev. The rates and the calibration intercept and slope are for readmission within 30 days.",
    "",
], out)
out.append(row(["Field", "Group", "Encounters"] + [SUB_LABEL[m] for m in SUB_LABEL]))
out.append(row(["---"] * 9))
for g in C["subgroups"]:
    out.append(row([g["field"], f"`{g['group']}`", f"{g['n']:,}"] + [cell(g[m]) for m in SUB_LABEL]))
out.append("")

out.append("### Table 10. Reported zeros (correction 3)")
out.append("")
out.append(row(["Question", "System", "Wording", "Test items", "Right answer reported as 0",
                "Log loss without temperature, values as reported", "Log loss without temperature, as read"]))
out.append(row(["---"] * 7))
for q, systems in Z["questions"].items():
    for s, z in systems.items():
        out.append(row([q, f"`{s}`", z["wording"], f"{z['n']:,}", f"{z['reported_zero_on_the_label']:,}",
                        f4(z["raw_log_loss_as_reported"]), f4(z["raw_log_loss_as_read"])]))
out.append("")
prose([
    "As reported, a 0 on the right answer is clipped as metrics.py clips it, so each such item adds about "
    "{{D|clip_nats}} nats (derived); as read, correction 3 reads a reported 0 as 0.0025 and renormalizes the row. The as-read "
    "values are the jev-raw and jev_base-raw log losses of Tables 1 and 3.",
], out)
out.append("")

prose([
    "### What these results do not show",
    "",
    "- I asked Jev zero-shot, one question per request, in three wordings fixed before any call, and the wording rule took Jev's best "
    "of the three on validation. I did not try other wordings, other state formats, several questions per request or Jev's other "
    "question types.",
    "- I gave Jev one temperature per question, the recalibration session 4 gave every system it did not train. A recalibration with "
    "more parameters might change Jev's readmission calibration; it was not in the plan.",
    "- v0.1 and the v0.2 candidate were fine-tuned on the training splits of these two questions; Jev was not. J1 and J2 compare the "
    "systems as a user gets them, not their general ability.",
    "- TypeSafe's documentation lists numbers and counts as a known weakness of Jev 1.13 (point 7 of the terms table above), and the "
    "readmission state is mostly counts. The readmission results are consistent with that note; this session did not test why.",
    "- The known contamination stated at the top of this section applies to every result here: Jev's training data are not "
    "published, and PubMedQA and the UCI data are public and may be in them, which would favor Jev; Laya's and ModernBERT's "
    "pretraining text may include PubMed pages; the notes of sessions 4 and 5 stand.",
    "- J4 is descriptive: Jev's latency includes the network and TypeSafe's servers, while v0.1's covers only the model's forward "
    "pass on the CPU threads of a virtual machine. Neither timing measures a model alone on equal terms.",
], out)

# ---------- consistency checks behind the prose claims ----------
def readings(section, system, reference, ev):
    names = [r["metric"] for r in C["comparisons"] if r["section"] == section and r["evaluation"] == ev and r["system"] == system
             and r["reference"] == reference]
    return {m: reading(m, comp(section, ev, system, reference, m)["difference"], "S", "R") for m in names}


for ev in EVALS:  # J2 reads the same as J1 except readmission ECE
    a, b = readings("J1", "arm_laya", "jev", ev), readings("J2", "s5_final_fresh_head", "jev", ev)
    diff = {m for m in a if a[m] != b[m]}
    assert diff == ({"ece"} if ev == "readmit_window" else set()), (ev, diff)
for ref in ("jev", "jev-raw", "jev_base"):  # all eight ranked readmission metrics favor v0.1
    r = readings("J1", "arm_laya", ref, "readmit_window")
    assert all(v == "S" for m, v in r.items() if m not in UNRANKED), (ref, r)
    r = readings("J2", "s5_final_fresh_head", ref, "readmit_window")
    bad = {m for m, v in r.items() if m not in UNRANKED and v != "S"}
    assert bad == ({"ece"} if ref in ("jev", "jev_base") else set()), (ref, bad)
    if ref in ("jev", "jev_base"):
        assert r["ece"] == "no difference detected"
for ev in EVALS:
    assert comp("J3", ev, "jev", "laya_zeroshot", "log_loss")["difference"]["high"] < 0
for ev in ("pubmedqa_answer", "pubmedqa_yes_no"):
    assert comp("J3", ev, "jev", "prior", "log_loss")["difference"]["high"] < 0
assert comp("J3", "readmit_window", "jev", "prior", "log_loss")["difference"]["low"] > 0
for m in ("auroc_30d",):
    assert comp("J3", "readmit_window", "jev", "lightgbm", m)["difference"]["high"] < 0
for m in ("log_loss", "ece"):
    assert comp("J3", "readmit_window", "jev", "lightgbm", m)["difference"]["low"] > 0
a = readings("J1", "arm_laya", "jev", "pubmedqa_answer")
assert a == {"log_loss": "R", "brier": "R", "ece": "no difference detected", "accuracy": "R", "macro_f1": "R"}, a
a = readings("J1", "arm_laya", "jev", "pubmedqa_yes_no")
assert a == {"log_loss": "R", "brier": "R", "ece": "no difference detected", "accuracy": "R", "macro_f1": "R"}, a
a = readings("J1", "arm_laya", "jev-raw", "pubmedqa_answer")
assert a["log_loss"] == "no difference detected" and a["ece"] == "S", a
a = readings("J1", "arm_laya", "jev-raw", "pubmedqa_yes_no")
assert a["log_loss"] == "R", a
assert C["metrics"]["readmit_window"]["jev"]["auroc_30d"]["low"] > 0.5
assert all(g["observed_expected_30d"]["high"] < 1 for g in C["subgroups"])
for m in ("accuracy", "macro_f1", "quadratic_weighted_kappa"):
    assert C["metrics"]["readmit_window"]["jev"][m]["estimate"] == C["metrics"]["readmit_window"]["prior"][m]["estimate"], m
for ev in EVALS:
    for m in ("accuracy", "macro_f1"):
        assert C["metrics"][ev]["jev"][m] == C["metrics"][ev]["jev-raw"][m]


def main():
    built = "\n".join(out) + "\n"
    doc = DOC.read_text(encoding="utf-8")
    if START not in doc:
        sys.exit(f"{DOC} has no line {START!r}")
    written = doc[doc.index(START):]
    if written != built:
        diff = difflib.unified_diff(written.splitlines(), built.splitlines(), "document", "rebuilt", lineterm="", n=0)
        print("\n".join(list(diff)[:40]))
        sys.exit("The Results section of docs/jev_head_to_head.md differs from the one rebuilt from the files (above); "
                 "report_prose_keys.json was not written.")
    KEYS_OUT.write_text(json.dumps(PROSE_KEYS, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"The Results section of docs/jev_head_to_head.md matches the one rebuilt from the files ({len(out)} lines); "
          f"the claims its prose makes hold; wrote {KEYS_OUT.relative_to(ROOT)} ({len(PROSE_KEYS)} prose lines with numbers).")


if __name__ == "__main__":
    main()
