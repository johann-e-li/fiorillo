"""Session 11's acceptance analyses on EI's validation split, and their new-trial parts (docs/prompt_session11.md: THE
ACCEPTANCE ANALYSES, and THE REGISTRATION's descriptive analyses for I-56 and I-111; rows I-49, I-56, I-77 and I-111 of
docs/ideas_register.md). Descriptive, at $0; nothing here changes v0.5 or its release.

Subcommands (the linked shell, from the project folder, with python3; each runs in well under two minutes):
  validation  step 8: I-49, I-77, I-111 and I-56 on validation, written to results/session11/acceptance.json under the
              key "validation" (a "new_trials" key already there is kept). It reads no new-trial file, no rule label and
              no reader's sheet.
  newtrials   step 9: refuses to run unless results/session11/blinded_sample/settled.csv exists, before it opens any other
              file. I-111's error among accepted answers at the chosen threshold on the new trials, against the rule's
              labels on all prompts and against the settled answers on the sample, with exact binomial intervals and the
              registered reading; and I-56's subgroups where they apply. Written to acceptance.json under the key
              "new_trials" (the "validation" key kept). It prints only the path it wrote.

The analyses (THE ACCEPTANCE ANALYSES):
- I-49: whether the prompts whose answer does not follow the exchange (I-37's swap) are wrong more often: each group's
  error rate and the difference, with its interval from 1,000 resamples of articles.
- I-77: the AUC of the runs' mutual information and of the calibrated confidence for telling v0.5's right answers from
  its wrong ones, and the difference, each with its interval from the same 1,000 resamples of articles.
- I-111: the clean validation prompts split in two by article; v0.5's calibration refitted on the first half by session
  8's rule; the score with the largest AUC on the first half chosen among (a) the calibrated confidence, (b) the
  calibrated confidence set to 0 when the answer does not follow the exchange (I-49) and (c) the negative of the runs'
  mutual information (I-77); on the second half, one prompt per article, Learn then Test's fixed sequence of thresholds
  (the chosen score's 99th percentile on the first half down to its 50th, in steps of one percentile), each tested by a
  one-sided Clopper-Pearson bound at delta 0.05 on the error among accepted answers, stopping at the first threshold whose
  bound exceeds 0.05; the chosen threshold is the last one tested before that, reported with its accepted share. If the
  first threshold already fails, no threshold is guaranteed at this size, and that is the result. The guarantee covers
  one new prompt from a new article.
- I-56: within the subgroups fixed in the plan (each answer; prompts whose annotated evidence lies outside the input;
  prompts whose comparator is a baseline or a time point), the calibration, and the hand-off rate and the accuracy among
  kept answers at I-111's threshold.
- The new trials (step 9): I-111's error among accepted answers at its threshold, read "within the target" when its exact
  binomial interval includes 0.05 or lies below it and "above the target" when it lies wholly above; and I-56's subgroups
  where they apply (each answer).

Inputs of validation (paths from the project folder):
- data/processed/session8/evidence_effect_validation.jsonl: the 1,237 validation prompts (ID, label, group.pmcid, the
  comparator's text).
- data/processed/session9/clean/evidence_effect_validation.jsonl: the 654 clean validation prompts (I-111).
- results/fiorillo_v0_5/predictions/s9_ei_wavg_evidence_effect_validation.csv: v0.5's evaluated (calibrated) validation
  predictions; s9_ei_wavg-raw_evidence_effect_validation.csv: its raw probabilities;
  s9_ei_wavg_exch-raw_evidence_effect_validation.csv: its raw answers to the exchanged prompts (the intervention and the
  comparator exchanged, the expected answer exchanged for "significantly increased" and "significantly decreased").
- results/fiorillo_v0_5/predictions/s9_long_1_evidence_effect_validation.csv, s9_long_2_... and s9_long_3_...: the
  three runs behind v0.5, each calibrated by its own calibration (s9_long_3's from session 10, I-102).
- models/fiorillo_v0_5/release/evidence_effect/calibration.json: the release's calibration (temperature, one parameter).
- data/processed/session9/parts/selection_long_validation.jsonl: the builder's "covered" flag of every validation prompt
  at 6,144 tokens, the input v0.5 reads (I-56).
Inputs of newtrials: results/session11/predictions/s9_ei_wavg_full_evidence_effect_newtrials.csv (the release's
calibrated probabilities on the new trials' full input, label -1), results/session11/new_trials/rule_labels.csv,
results/session11/blinded_sample/settled.csv, the release's calibration and acceptance.json's validation part.

How the plan's open points are read here:
- "On validation" (I-49, I-77, I-56): every validation prompt in v0.5's evaluated validation file (all 1,237), as session
  9's hand-off analyses read validation; I-111 alone uses the 654 clean prompts, as the plan says.
- v0.5's answer is the argmax of its evaluated calibrated probabilities (the first answer in the order on an exact tie, as
  numpy and src/eval/metrics.py take it). Its answer to an exchanged prompt is the argmax of the release's calibration
  applied to the logarithm of its raw exchanged probabilities floored at 1e-300 (the release's own rule).
- "Follows the exchange" is I-37's rule (src/eval/reading_checks_session9.py, exchange_shares): the answer to the
  exchanged prompt is the exchange of the answer to the prompt ("significantly increased" and "significantly decreased"
  swap; "no significant difference" stays). A prompt without an exchanged answer (session 9 left out prompts whose two
  arms are the same text) is in neither group of I-49 and is counted; in I-111's score (b) it keeps its confidence.
- I-49's difference is the error rate among the prompts that do not follow minus the error rate among those that follow.
  Every interval here (I-49, I-77) comes from 1,000 resamples of articles drawn as compare_session8.cluster_bootstrap draws
  them (numpy's default_rng(20261004), articles sorted by PMCID as text, integers(0, m, m), every prompt of a drawn article
  kept): the 2.5th and 97.5th percentiles of the values that are defined (a resample without one of the two groups, or
  without both right and wrong answers, gives none, and the count of defined resamples is written). The readings, by the
  interval of the difference: wholly above 0, wholly below 0, otherwise "no difference was detected".
- I-77's mutual information comes from the three runs' calibrated probabilities (each run's own calibration, as row I-77
  names s9_long_3's calibration from I-102): the entropy of their mean minus the mean of their entropies (natural
  logarithm, 0 log 0 taken as 0; Depeweg et al. 2018). An AUC is the Mann-Whitney statistic with ties counted half
  (src/eval/metrics.py's auroc) of a score for v0.5's right answers against its wrong ones; the confidence (v0.5's top
  calibrated probability) enters as it is and the mutual information negated (more disagreement, more likely wrong). The
  difference is the mutual information's AUC minus the confidence's.
- I-56's "each answer" is the prompts whose expected answer (the label) is that answer: a subgroup is a set of prompts
  fixed before any answer is read.
- I-56's "annotated evidence lies outside the input": the builder's covered flag is false (an accepted annotation has a
  usable evidence span, and none lies wholly within the 6,144-token input). Prompts without usable offsets (covered is
  null) are in neither group and are counted.
- I-56's comparator rule: each listed term matched as a whole word or phrase (word boundaries at both ends), case ignored,
  in the comparator's text as the prompt states it; "<n>" is one or more digits after at least one space; "prior to", "at
  entry" and "time point" take any whitespace between their words; the hyphen of "pre-treatment" and "pre-intervention" is
  the ASCII hyphen or one of the Unicode hyphens and dashes U+2010 to U+2015 and U+2212, as session 9's TIME_POINT accepts
  them. "timepoint" written as one word is not on the list and does not match.
- I-56's "calibration" is the subgroup's ECE (15 equal-width bins on the top-label confidence, src/eval/metrics.py's ece)
  with its mean confidence and accuracy beside it, from v0.5's evaluated calibrated predictions. The hand-off rate is the
  share of the subgroup's prompts whose I-111 score is below I-111's threshold; the accuracy among kept answers is that of
  I-111's answers (the argmax of I-111's calibration) at or above it. Without a threshold the two are not computed and the
  reason is written. The whole validation split is given beside the subgroups as their reference.
- I-111's halves: the clean prompts' articles sorted by PMCID as text; random.Random(20261004).sample of half of them
  (rounded down) is the first half, the rest the second.
- I-111's calibration is session 8's rule unchanged: src/eval/calibrate_session7.py's choose(), which
  calibrate_session8.py applies (the temperature and temperature_intercepts families of calibration_family_cv.py, the
  lower mean out-of-fold log loss over 5 folds and 20 repeats with that module's seed 20260927, an exact tie to
  temperature, fitted on all first-half prompts), on the logarithm of v0.5's raw probabilities floored at 1e-300 (the rule
  the release and calibrate_session8.py apply to a file of probabilities). It is imported from the project when run.
- I-111's scores: (a) the top probability of I-111's calibration; (b) (a) set to 0 when I-111's answer to the exchanged
  prompt (the same calibration on the exchanged raw answer) is not the exchange of its answer to the prompt; (c) the
  negative of I-77's mutual information. The runs' calibrations behind (c) were fitted in sessions 9 and 10 on all 654
  clean prompts, both halves; the plan refits only v0.5's own calibration.
- The score is chosen by the largest AUC over all first-half prompts; an exact tie (within 1e-12) goes to the score listed
  first ((a), then (b), then (c)).
- The thresholds are numpy's percentile (linear interpolation) of the chosen score over all first-half prompts, 99 down to
  50 in steps of 1 (50 thresholds). A prompt is accepted when its score is at or above the threshold.
- One prompt per article: a fresh random.Random(20261004); the second half's articles sorted by PMCID as text; for each,
  rng.choice over its prompts in the records' order.
- The one-sided Clopper-Pearson bound for k errors among n accepted answers is the 0.95 quantile of Beta(k + 1, n - k),
  and 1 when k equals n or when no answer is accepted (nothing shows the error below the target). "Exceeds 0.05" is
  strictly above. The chosen threshold is the last one tested whose bound is at most 0.05 (the fixed-sequence test of
  Angelopoulos et al. 2021, which tests in order and stops at the first failure); its accepted share is its accepted
  answers over the second half's drawn prompts.
- The new trials: v0.5's probabilities are the release's calibrated ones on the full input. I-111's calibration is applied
  to the release's raw probabilities, recovered as T times (the logarithm of the calibrated probabilities minus the
  release's intercepts), which equals the logarithm of the raw probabilities up to a constant in each row that the softmax
  removes. I-111's threshold applies on the new trials only when the chosen score is (a): (b) needs v0.5's answers to
  exchanged new-trial prompts and (c) the three runs' answers, and the pod produces neither (THE POD), so then the
  new-trial part writes NOT BUILT with this reason. With no threshold, it writes that there is nothing to apply.
- New trials, "all prompts": every main-test prompt with a rule label (rule_labels.csv's label not empty; a prompt left
  out at step 5 has none); "the sample": settled.csv's prompts with a rule label whose settled answer is one of the
  three answers (a "can't tell" has no article answer; a sampled prompt left out at step 5 leaves the sample too, as
  THE REGISTRATION says; corrected on 4 November 2026, after the review of the JAMIA version found that the first run kept
  it, and counted as sample_left_out_at_step_5). settled.csv is read by its columns prompt_id (or id) and settled_answer, an answer
  trimmed, case ignored and a curly apostrophe read as straight; every sampled prompt is expected in it. The figures on the
  sample are unweighted, as the plan's exact binomial intervals are.
- The exact binomial interval is the two-sided 95 percent Clopper-Pearson interval; "within the target" when its lower
  limit is at or below 0.05 (it includes 0.05 or lies below it), "above the target" when its lower limit is above 0.05;
  with no accepted answer it is not computed.
- New trials, I-56: each answer, by the rule's label on all prompts and by the settled answer on the sample, with the
  figures computed on validation. The comparator that is a baseline or a time point cannot occur there (both groups are
  arms; THE REGISTRATION records this departure from row I-56), and the evidence subgroup does not apply (the new trials
  carry no annotated evidence).

Usage: python3 src/eval/acceptance_session11.py validation
       python3 src/eval/acceptance_session11.py newtrials
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]

SEED = 20261004
RESAMPLES = 1000
DELTA = 0.05
TARGET = 0.05
PERCENTILES = tuple(range(99, 49, -1))
LOG_FLOOR = 1e-300
EPS = 1e-12
TIE = 1e-12
T_MIN, T_MAX = 0.1, 10.0
ECE_BINS = 15
ANSWERS = ("significantly increased", "significantly decreased", "no significant difference")
CANT_TELL = "can't tell"
EXCHANGE = np.array([1, 0, 2])  # the answer each answer becomes when the two arms are exchanged
SCORES = ("confidence", "confidence_exchange", "negative_mutual_information")
SCORE_TEXT = {"confidence": "(a) the calibrated confidence",
              "confidence_exchange": "(b) the calibrated confidence set to 0 when the answer does not follow the exchange",
              "negative_mutual_information": "(c) the negative of the runs' mutual information"}
PLAN = "docs/prompt_session11.md, THE ACCEPTANCE ANALYSES (I-49, I-56, I-77, I-111) and THE REGISTRATION"
SESSION8_RULE = ("session 8's rule (src/eval/calibrate_session7.py's choose(), as calibrate_session8.py applies it): "
                 "temperature or temperature_intercepts by the lower mean out-of-fold log loss over 5 folds and 20 repeats "
                 "(seed 20260927), an exact tie to temperature, fitted on all first-half prompts, on the logarithm of "
                 "v0.5's raw probabilities floored at 1e-300")
GUARANTEE = "The guarantee covers one new prompt from a new article."
HYPHENS = "-" + "".join(chr(c) for c in range(0x2010, 0x2016)) + chr(0x2212)
TIME_POINT_TERMS = ("baseline", "pre[" + HYPHENS + "]treatment", "pretreatment", "pre[" + HYPHENS + "]intervention",
                    "before", r"prior\s+to", r"at\s+entry", r"week\s+\d+", r"day\s+\d+", r"month\s+\d+", r"time\s+point")
TIME_POINT = re.compile(r"\b(?:" + "|".join(TIME_POINT_TERMS) + r")\b", re.IGNORECASE)

PRED5 = ROOT / "results" / "fiorillo_v0_5" / "predictions"
RES11 = ROOT / "results" / "session11"
DEFAULTS = {
    "records": ROOT / "data" / "processed" / "session8" / "evidence_effect_validation.jsonl",
    "clean": ROOT / "data" / "processed" / "session9" / "clean" / "evidence_effect_validation.jsonl",
    "selection": ROOT / "data" / "processed" / "session9" / "parts" / "selection_long_validation.jsonl",
    "calibrated": PRED5 / "s9_ei_wavg_evidence_effect_validation.csv",
    "raw": PRED5 / "s9_ei_wavg-raw_evidence_effect_validation.csv",
    "exchanged": PRED5 / "s9_ei_wavg_exch-raw_evidence_effect_validation.csv",
    "runs": tuple(PRED5 / f"s9_long_{k}_evidence_effect_validation.csv" for k in (1, 2, 3)),
    "release_calibration": ROOT / "models" / "fiorillo_v0_5" / "release" / "evidence_effect" / "calibration.json",
    "out": RES11 / "acceptance.json",
    "settled": RES11 / "blinded_sample" / "settled.csv",
    "new_predictions": RES11 / "predictions" / "s9_ei_wavg_full_evidence_effect_newtrials.csv",
    "rule_labels": RES11 / "new_trials" / "rule_labels.csv",
}


# ---------------------------------------------------------------- small helpers

def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path):
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def num(x):
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def load_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def file_entry(path):
    return {"file": rel(path), "sha256": sha256_file(path)}


def need(path):
    if not Path(path).exists():
        raise SystemExit(f"{rel(path)} does not exist")
    return Path(path)


def read_records(path):
    """IDs, labels, articles (group.pmcid as text) and comparators of a records file (session 4's format)."""
    ids, labels, clusters, comparators = [], [], [], []
    with open(need(path), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                ids.append(r["id"])
                labels.append(int(r["label"]))
                clusters.append(str(r["group"]["pmcid"]))
                comparators.append(str((r.get("state") or {}).get("comparator", "")))
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{rel(path)}: an ID appears twice")
    return {"ids": ids, "labels": np.array(labels, dtype=np.int64), "clusters": clusters, "comparators": comparators}


def read_predictions(path):
    """(ids, labels, probabilities) of a predictions CSV (id,label,p0,p1,p2), as src/eval/metrics.py reads it."""
    rows = read_csv(need(path))
    if not rows:
        raise SystemExit(f"{rel(path)} holds no rows")
    k = sum(1 for c in rows[0] if c.startswith("p") and c[1:].isdigit())
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{rel(path)}: an ID appears twice")
    labels = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    probs = np.array([[float(r[f"p{j}"]) for j in range(k)] for r in rows], dtype=np.float64)
    return ids, labels, probs


def align(path, ids, labels):
    """The file's probabilities in the order of ids; the file must hold exactly these prompts with these labels."""
    f_ids, f_labels, probs = read_predictions(path)
    pos = {i: k for k, i in enumerate(f_ids)}
    missing = [i for i in ids if i not in pos]
    if missing or len(pos) != len(ids):
        raise SystemExit(f"{Path(path).name}: {len(pos)} rows for {len(ids)} prompts, {len(missing)} prompts missing")
    order = np.array([pos[i] for i in ids], dtype=np.int64)
    if not np.array_equal(f_labels[order], np.asarray(labels)):
        raise SystemExit(f"{Path(path).name}: its labels differ from the records'")
    if probs.shape[1] != 3:
        raise SystemExit(f"{Path(path).name}: {probs.shape[1]} probability columns, not 3")
    return probs[order]


# ---------------------------------------------------------------- calibration

def log_floor(probs):
    return np.log(np.maximum(np.asarray(probs, dtype=np.float64), LOG_FLOOR))


def temperature_family(logp, params):
    """softmax(log p / T + b), T = exp(params[0]) clipped to [0.1, 10], b[0] = 0 and b[1:] = params[1:] (the temperature
    family has no b): src/eval/calibration_family_cv.py's calibrated(), the formula calibrate_session8.py and the release
    apply for the temperature and temperature_intercepts families."""
    logp = np.asarray(logp, dtype=np.float64)
    params = [float(v) for v in np.atleast_1d(params)]
    k = logp.shape[1]
    if len(params) not in (1, k):
        raise ValueError(f"a temperature family takes 1 or {k} parameters, not {len(params)}")
    t = float(np.clip(np.exp(params[0]), T_MIN, T_MAX))
    b = np.zeros(k)
    if len(params) > 1:
        b[1:] = params[1:]
    z = logp / t + b
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def release_calibration(path):
    d = json.loads(need(path).read_text(encoding="utf-8"))
    if d.get("family") not in ("temperature", "temperature_intercepts"):
        raise SystemExit(f"{rel(path)}: the release's family is {d.get('family')!r}, not a temperature family; this module "
                         "applies and inverts only those")
    return {"file": rel(path), "sha256": sha256_file(path), "family": d["family"], "params": [float(v) for v in d["params"]]}


def raw_logits_from_calibrated(probs, params):
    """The logarithm of the raw probabilities, up to a constant in each row, recovered from probabilities that a
    temperature family with these parameters calibrated: T times (log p minus the intercepts)."""
    params = [float(v) for v in np.atleast_1d(params)]
    k = np.asarray(probs).shape[1]
    t = float(np.clip(np.exp(params[0]), T_MIN, T_MAX))
    b = np.zeros(k)
    if len(params) > 1:
        b[1:] = params[1:]
    return t * (log_floor(probs) - b)


def refit_session8(logp, y):
    """Session 8's rule on (logp, y): the project's own src/eval/calibrate_session7.py choose(), imported here (it needs
    the project's src/eval/ beside this file)."""
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from eval.calibrate_session7 import FOLDS, REPEATS, SEED as CAL_SEED, choose  # noqa: E402
    chosen, fams = choose(np.asarray(logp, dtype=np.float64), np.asarray(y))
    return {"rule": SESSION8_RULE, "family": chosen, "params": [float(v) for v in fams[chosen]["params"]],
            "out_of_fold_log_loss": {f: fams[f]["out_of_fold_log_loss"] for f in fams},
            "folds": FOLDS, "repeats": REPEATS, "seed": CAL_SEED}


# ---------------------------------------------------------------- statistics

def entropy(p):
    p = np.asarray(p, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)
    return -terms.sum(axis=-1)


def mutual_information(runs):
    """Runs by prompts by answers: the entropy of the runs' mean minus the mean of their entropies (natural logarithm)."""
    runs = np.asarray(runs, dtype=np.float64)
    return entropy(runs.mean(axis=0)) - entropy(runs).mean(axis=0)


def auroc(y, score):
    """src/eval/metrics.py's auroc: the Mann-Whitney statistic with ties counted half; nan without both classes."""
    y, score = np.asarray(y).astype(int), np.asarray(score, dtype=float)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(score, method="average")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def ece(labels, probs, bins=ECE_BINS):
    """src/eval/metrics.py's ece: 15 equal-width bins on the top-label confidence (the first bin closed)."""
    probs = np.asarray(probs, dtype=float)
    conf = probs.max(1)
    correct = (probs.argmax(1) == np.asarray(labels)).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    which = np.searchsorted(edges[1:-1], conf, side="left")
    gap = np.bincount(which, conf, bins) - np.bincount(which, correct, bins)
    return float(np.abs(gap).sum() / len(conf))


def article_rows(clusters):
    """The rows of each article, articles sorted by PMCID as text (compare_session8.article_rows)."""
    articles = sorted(set(clusters))
    rows = {a: [] for a in articles}
    for i, c in enumerate(clusters):
        rows[c].append(i)
    return [np.array(rows[a], dtype=np.int64) for a in articles]


def cluster_bootstrap(stat, clusters, resamples=RESAMPLES, seed=SEED):
    """compare_session8.cluster_bootstrap's draws with this session's seed: (estimate on every row, low, high, the number
    of resamples where each value is defined, the number of articles); 95 percent percentile intervals."""
    rows_of = article_rows(clusters)
    first = np.atleast_1d(np.asarray(stat(np.arange(len(clusters))), dtype=float))
    rng = np.random.default_rng(seed)
    m = len(rows_of)
    values = np.array([np.atleast_1d(np.asarray(stat(np.concatenate([rows_of[j] for j in rng.integers(0, m, m)])), dtype=float))
                       for _ in range(resamples)]).reshape(resamples, len(first))
    low, high = np.full(len(first), np.nan), np.full(len(first), np.nan)
    used = np.zeros(len(first), dtype=int)
    for j in range(len(first)):
        v = values[:, j][np.isfinite(values[:, j])]
        used[j] = len(v)
        if len(v):
            low[j], high[j] = np.percentile(v, [2.5, 97.5])
    return first, low, high, used, m


def interval(est, low, high, used=None, resamples=None):
    out = {"estimate": num(est), "low": num(low), "high": num(high)}
    if used is not None:
        out["resamples_defined"] = int(used)
        out["resamples"] = int(resamples)
    return out


def difference_reading(low, high, above, below):
    low, high = num(low), num(high)
    if low is None or high is None:
        return "not computed"
    if low > 0:
        return above
    if high < 0:
        return below
    return "no difference was detected"


# ---------------------------------------------------------------- I-49 and I-77

def follows_exchange(answers, exchanged_answers):
    """I-37's rule: the answer to the exchanged prompt is the exchange of the answer to the prompt."""
    return np.asarray(exchanged_answers) == EXCHANGE[np.asarray(answers)]


def i49(labels, answers, exchanged_answers, clusters, resamples=RESAMPLES, seed=SEED):
    """exchanged_answers: -1 where a prompt has no exchanged answer."""
    labels, answers, exchanged_answers = (np.asarray(x) for x in (labels, answers, exchanged_answers))
    idx = np.flatnonzero(exchanged_answers >= 0)
    y, a, e = labels[idx], answers[idx], exchanged_answers[idx]
    follow = follows_exchange(a, e)
    wrong = a != y

    def stat(rows):
        f, w = follow[rows], wrong[rows]
        if f.all() or not f.any():
            return float("nan")
        return float(w[~f].mean() - w[f].mean())

    est, low, high, used, m = cluster_bootstrap(stat, [clusters[i] for i in idx], resamples, seed)
    groups = {}
    for name, mask in (("follows", follow), ("does_not_follow", ~follow)):
        n = int(mask.sum())
        groups[name] = {"prompts": n, "wrong": int(wrong[mask].sum()), "error_rate": num(wrong[mask].mean()) if n else None}
    return {"prompts": int(len(idx)), "articles": m, "without_exchanged_answer": int(len(labels) - len(idx)),
            "groups": groups,
            "difference": {**interval(est[0], low[0], high[0], used[0], resamples),
                           "what": "error rate among prompts that do not follow the exchange minus among those that do"},
            "reading": difference_reading(low[0], high[0], "prompts whose answer does not follow the exchange are wrong "
                                          "more often", "prompts whose answer does not follow the exchange are wrong less "
                                          "often"),
            "resamples": resamples, "seed": seed}


def i77(labels, answers, confidence, mi, clusters, resamples=RESAMPLES, seed=SEED):
    right = np.asarray(answers) == np.asarray(labels)
    confidence, mi = np.asarray(confidence, dtype=float), np.asarray(mi, dtype=float)

    def stat(rows):
        r = right[rows]
        a_mi, a_conf = auroc(r, -mi[rows]), auroc(r, confidence[rows])
        return [a_mi, a_conf, a_mi - a_conf]

    est, low, high, used, m = cluster_bootstrap(stat, clusters, resamples, seed)
    return {"prompts": int(len(right)), "articles": m, "right": int(right.sum()), "wrong": int((~right).sum()),
            "auc_mutual_information": interval(est[0], low[0], high[0], used[0], resamples),
            "auc_confidence": interval(est[1], low[1], high[1], used[1], resamples),
            "difference": {**interval(est[2], low[2], high[2], used[2], resamples),
                           "what": "the mutual information's AUC minus the calibrated confidence's"},
            "reading": difference_reading(low[2], high[2], "the runs' mutual information ranks the errors better than "
                                          "the calibrated confidence", "the calibrated confidence ranks the errors better "
                                          "than the runs' mutual information"),
            "mutual_information": {"mean": num(mi.mean()), "max": num(mi.max())},
            "resamples": resamples, "seed": seed}


# ---------------------------------------------------------------- I-111

def halves(clusters, seed=SEED):
    """(first half's articles, second half's articles), each sorted by PMCID as text."""
    articles = sorted(set(clusters))
    first = set(random.Random(seed).sample(articles, len(articles) // 2))
    return [a for a in articles if a in first], [a for a in articles if a not in first]


def one_per_article(clusters, articles, seed=SEED):
    """Row indices into clusters: one prompt for each article of `articles` (sorted by PMCID as text), drawn by a fresh
    random.Random(seed)'s choice over the article's prompts in their order."""
    rng = random.Random(seed)
    rows = {}
    for i, c in enumerate(clusters):
        rows.setdefault(c, []).append(i)
    return [rng.choice(rows[a]) for a in sorted(articles) if a in rows]


def threshold_sequence(score_first, percentiles=PERCENTILES):
    """LTT's fixed sequence: [(percentile, threshold)], from the strictest (the 99th percentile) down to the 50th."""
    score_first = np.asarray(score_first, dtype=float)
    return [(int(q), float(np.percentile(score_first, q))) for q in percentiles]


def cp_upper(k, n, delta=DELTA):
    """The one-sided Clopper-Pearson upper bound at level 1 - delta for k errors among n: 1 when n is 0 or k is n."""
    if n <= 0 or k >= n:
        return 1.0
    return float(stats.beta.ppf(1.0 - delta, k + 1, n - k))


def ltt(score, wrong, sequence, target=TARGET, delta=DELTA):
    """Learn then Test's fixed sequence: every threshold tested in order until the first whose bound exceeds the target.
    Returns (the tested thresholds, the chosen one or None)."""
    score, wrong = np.asarray(score, dtype=float), np.asarray(wrong, dtype=bool)
    tested, chosen = [], None
    for q, thr in sequence:
        accepted = score >= thr
        n, k = int(accepted.sum()), int((wrong & accepted).sum())
        bound = cp_upper(k, n, delta)
        entry = {"percentile": int(q), "threshold": float(thr), "accepted": n, "of": int(len(score)),
                 "accepted_share": n / len(score) if len(score) else None, "errors": k,
                 "error_rate": k / n if n else None, "bound": bound, "passes": bound <= target}
        tested.append(entry)
        if not entry["passes"]:
            break
        chosen = entry
    return tested, chosen


def choose_score(aucs, names=SCORES):
    """The name with the largest AUC; an exact tie (within 1e-12) goes to the name listed first."""
    finite = [aucs[n] for n in names if aucs.get(n) is not None and np.isfinite(aucs[n])]
    if not finite:
        raise ValueError("no score has a defined AUC")
    best = max(finite)
    for n in names:
        v = aucs.get(n)
        if v is not None and np.isfinite(v) and v >= best - TIE:
            return n
    raise ValueError("unreachable")


def i111_scores(params, logp, exch_logp, has_exch, mi):
    """The three candidate scores and I-111's answers for every prompt, with I-111's calibration (params)."""
    cal = temperature_family(logp, params)
    answers, conf = cal.argmax(1), cal.max(1)
    exch = np.full(len(answers), -1, dtype=np.int64)
    if np.any(has_exch):
        exch[has_exch] = temperature_family(exch_logp[has_exch], params).argmax(1)
    follow = ~has_exch | (exch == EXCHANGE[answers])
    return {"confidence": conf, "confidence_exchange": np.where(follow, conf, 0.0),
            "negative_mutual_information": -np.asarray(mi, dtype=float)}, answers


def i111(labels, raw, exch_raw, has_exch, mi, clusters, clean_idx, refit=refit_session8, seed=SEED, ids=None):
    """I-111 on validation. Returns (its entry, the scores, answers and threshold applied to every prompt, for I-56).
    refit(logp, y) returns {"family", "params", ...}: session 8's rule unless a test gives another."""
    labels, clean_idx = np.asarray(labels), np.asarray(clean_idx, dtype=np.int64)
    ids = list(ids) if ids is not None else [str(i) for i in range(len(labels))]
    has_exch = np.asarray(has_exch, dtype=bool)
    c_clusters = [clusters[i] for i in clean_idx]
    first_articles, second_articles = halves(c_clusters, seed)
    fset = set(first_articles)
    first_idx = np.array([i for i in clean_idx if clusters[i] in fset], dtype=np.int64)
    second_all = np.array([i for i in clean_idx if clusters[i] not in fset], dtype=np.int64)
    logp = log_floor(raw)
    exch_logp = log_floor(np.where(has_exch[:, None], exch_raw, 1.0 / 3.0))
    fit = refit(logp[first_idx], labels[first_idx])
    scores, answers = i111_scores(fit["params"], logp, exch_logp, has_exch, mi)
    right = answers == labels
    aucs = {s: auroc(right[first_idx], scores[s][first_idx]) for s in SCORES}
    chosen = choose_score(aucs)
    sequence = threshold_sequence(scores[chosen][first_idx])
    pick = one_per_article([clusters[i] for i in second_all], second_articles, seed)
    second_idx = second_all[np.array(pick, dtype=np.int64)] if pick else np.array([], dtype=np.int64)
    tested, passed = ltt(scores[chosen][second_idx], ~right[second_idx], sequence)
    if passed:
        result = (f"threshold {passed['threshold']:.9g} on {SCORE_TEXT[chosen]} (its {passed['percentile']}th percentile "
                  f"on the first half): {passed['accepted']} of {passed['of']} second-half prompts accepted "
                  f"({passed['accepted_share']:.4f}), {passed['errors']} wrong, bound {passed['bound']:.4f}")
    else:
        result = ("no threshold: the first threshold's bound already exceeds 0.05, so no threshold is guaranteed at this "
                  "size")
    entry = {
        "prompts": int(len(clean_idx)), "articles": len(set(c_clusters)),
        "halves": {"rule": "articles sorted by PMCID as text; random.Random(20261004).sample of half of them (rounded down) "
                           "is the first half",
                   "first": {"articles": len(first_articles), "prompts": int(len(first_idx))},
                   "second": {"articles": len(second_articles), "prompts": int(len(second_all)),
                              "drawn_one_per_article": int(len(second_idx))},
                   "first_articles": first_articles, "second_articles": second_articles,
                   "second_drawn_ids": [ids[int(i)] for i in second_idx]},
        "calibration": {k: v for k, v in fit.items()},
        "aucs_first_half": {s: num(aucs[s]) for s in SCORES},
        "chosen_score": chosen, "chosen_score_text": SCORE_TEXT[chosen],
        "choice_rule": "the largest AUC on the first half's prompts; an exact tie (within 1e-12) goes to the score listed "
                       "first",
        "sequence": [{"percentile": q, "threshold": t} for q, t in sequence],
        "tested": tested,
        "chosen_threshold": passed,
        "result": result,
        "guarantee": GUARANTEE,
        "target": TARGET, "delta": DELTA,
        "applied": {"score": chosen, "threshold": passed["threshold"] if passed else None,
                    "percentile": passed["percentile"] if passed else None,
                    "calibration": {"family": fit["family"], "params": [float(v) for v in fit["params"]]}},
    }
    return entry, {"scores": scores, "answers": answers, "chosen": chosen,
                   "threshold": passed["threshold"] if passed else None}


# ---------------------------------------------------------------- I-56

def comparator_is_time_point(text):
    return bool(TIME_POINT.search(str(text or "")))


def calibration_summary(labels, probs):
    labels, probs = np.asarray(labels), np.asarray(probs, dtype=float)
    if len(labels) == 0:
        return {"accuracy": None, "mean_confidence": None, "ece": None}
    return {"accuracy": float(np.mean(probs.argmax(1) == labels)), "mean_confidence": float(probs.max(1).mean()),
            "ece": ece(labels, probs)}


def handoff_summary(labels, answers, score, threshold):
    labels, answers, score = np.asarray(labels), np.asarray(answers), np.asarray(score, dtype=float)
    kept = score >= threshold
    n, k = int(len(labels)), int(kept.sum())
    return {"handed_off": n - k, "kept": k, "handoff_rate": (n - k) / n if n else None,
            "accuracy_among_kept": float(np.mean(answers[kept] == labels[kept])) if k else None}


def subgroup_entry(mask, labels, probs, applied=None, no_threshold=None):
    mask = np.asarray(mask, dtype=bool)
    out = {"prompts": int(mask.sum()), **calibration_summary(np.asarray(labels)[mask], np.asarray(probs)[mask])}
    if applied is not None:
        out.update(handoff_summary(np.asarray(labels)[mask], applied["answers"][mask], applied["score"][mask],
                                   applied["threshold"]))
    else:
        out["handoff"] = no_threshold
    return out


def i56_validation(labels, probs, comparators, covered, applied, no_threshold):
    """applied: {"answers", "score", "threshold"} for every prompt, or None with the reason no_threshold."""
    labels = np.asarray(labels)
    tp = np.array([comparator_is_time_point(c) for c in comparators], dtype=bool)
    outside = np.array([c is False for c in covered], dtype=bool)
    groups = [("all validation prompts (the reference)", np.ones(len(labels), dtype=bool))]
    groups += [(f"answer: {a}", labels == k) for k, a in enumerate(ANSWERS)]
    groups += [("annotated evidence outside the input", outside),
               ("comparator a baseline or a time point", tp)]
    return {"groups": {name: subgroup_entry(mask, labels, probs, applied, no_threshold) for name, mask in groups},
            "without_usable_offsets": int(sum(c is None for c in covered)),
            "evidence_inside_the_input": int(sum(c is True for c in covered)),
            "calibration_from": "v0.5's evaluated calibrated validation predictions",
            "handoff_from": "I-111's score and answers (its calibration) at I-111's threshold",
            "comparator_terms": list(TIME_POINT_TERMS)}


# ---------------------------------------------------------------- validation (step 8)

def read_covered(path, ids):
    cov = {}
    with open(need(path), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                cov[r["id"]] = r.get("covered")
    return [cov.get(i) for i in ids], sum(1 for i in ids if i not in cov)


def validation(paths=None, refit=refit_session8, resamples=RESAMPLES, seed=SEED):
    p = dict(DEFAULTS, **(paths or {}))
    rec = read_records(p["records"])
    ids, y, clusters = rec["ids"], rec["labels"], rec["clusters"]
    n = len(ids)
    cal = align(p["calibrated"], ids, y)
    raw = align(p["raw"], ids, y)
    e_ids, e_labels, e_probs = read_predictions(p["exchanged"])
    pos = {i: k for k, i in enumerate(e_ids)}
    has_exch = np.array([i in pos for i in ids], dtype=bool)
    exch_raw = np.full((n, 3), 1.0 / 3.0)
    for k, i in enumerate(ids):
        if i in pos:
            if e_labels[pos[i]] != EXCHANGE[y[k]]:
                raise SystemExit(f"{Path(p['exchanged']).name}: {i}'s label is not the exchange of the record's")
            exch_raw[k] = e_probs[pos[i]]
    if len(pos) != int(has_exch.sum()):
        raise SystemExit(f"{Path(p['exchanged']).name} holds prompts that are not in the validation records")
    runs = [align(r, ids, y) for r in p["runs"]]
    rcal = release_calibration(p["release_calibration"])
    answers, confidence = cal.argmax(1), cal.max(1)
    exch_answers = np.full(n, -1, dtype=np.int64)
    if has_exch.any():
        exch_answers[has_exch] = temperature_family(log_floor(exch_raw[has_exch]), rcal["params"]).argmax(1)
    mi = mutual_information(runs)
    out_i49 = i49(y, answers, exch_answers, clusters, resamples, seed)
    out_i77 = i77(y, answers, confidence, mi, clusters, resamples, seed)
    clean = read_records(p["clean"])
    where = {i: k for k, i in enumerate(ids)}
    missing = [i for i in clean["ids"] if i not in where]
    if missing:
        raise SystemExit(f"{len(missing)} clean prompts are not in the validation records (the first: {missing[0]})")
    clean_idx = np.array([where[i] for i in clean["ids"]], dtype=np.int64)
    if not np.array_equal(y[clean_idx], clean["labels"]):
        raise SystemExit("the clean records' labels differ from the validation records'")
    out_i111, applied = i111(y, raw, exch_raw, has_exch, mi, clusters, clean_idx, refit, seed, ids)
    covered, not_in_selection = read_covered(p["selection"], ids)
    if applied["threshold"] is not None:
        use = {"answers": applied["answers"], "score": applied["scores"][applied["chosen"]],
               "threshold": applied["threshold"]}
        reason = None
    else:
        use, reason = None, "not computed: I-111 found no threshold at this size"
    out_i56 = i56_validation(y, cal, rec["comparators"], covered, use, reason)
    out_i56["not_in_selection_file"] = not_in_selection
    inputs = {k: file_entry(p[k]) for k in ("records", "clean", "selection", "calibrated", "raw", "exchanged",
                                            "release_calibration")}
    inputs["runs"] = [file_entry(r) for r in p["runs"]]
    result = {"plan": PLAN, "written_utc": now(), "split": "validation", "prompts": n, "articles": len(set(clusters)),
              "inputs": inputs, "release_calibration": {"family": rcal["family"], "params": rcal["params"]},
              "i49": out_i49, "i77": out_i77, "i111": out_i111, "i56": out_i56}
    data = load_json(p["out"], {}) or {}
    data["plan"] = PLAN
    data["validation"] = result
    write_json(p["out"], data)
    return result


# ---------------------------------------------------------------- the new trials (step 9)

def canon_answer(text):
    t = " ".join(str(text or "").strip().lower().replace(chr(0x2019), "'").split())
    if t in ANSWERS or t == CANT_TELL:
        return t
    raise SystemExit(f"settled.csv: not one of the four answers: {text!r}")


def read_settled(path):
    """{prompt ID: answer index, or -1 for "can't tell"}."""
    rows = read_csv(path)
    if not rows:
        return {}
    cols = set(rows[0])
    idcol = "prompt_id" if "prompt_id" in cols else ("id" if "id" in cols else None)
    if idcol is None or "settled_answer" not in cols:
        raise SystemExit("settled.csv has no prompt_id (or id) column and settled_answer column")
    out = {}
    for r in rows:
        a = canon_answer(r["settled_answer"])
        out[r[idcol].strip()] = ANSWERS.index(a) if a in ANSWERS else -1
    return out


def read_rule_labels(path):
    """{prompt ID: answer index, or -1 when the rule gives none (left out at step 5)}."""
    out = {}
    for r in read_csv(need(path)):
        lab = (r.get("label") or "").strip()
        out[r["id"]] = ANSWERS.index(lab) if lab in ANSWERS else -1
    return out


def exact_interval(k, n, level=0.95):
    """The two-sided Clopper-Pearson interval for k of n; (None, None) when n is 0."""
    if n <= 0:
        return None, None
    a = 1.0 - level
    low = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    high = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return low, high


def target_reading(low, high, target=TARGET):
    """THE REGISTRATION's reading of I-111 on the new trials."""
    if low is None or high is None:
        return "not computed: no accepted answers"
    return "above the target" if low > target else "within the target"


def accepted_error(answers, labels, accepted):
    answers, labels, accepted = np.asarray(answers), np.asarray(labels), np.asarray(accepted, dtype=bool)
    n, k = int(accepted.sum()), int(((answers != labels) & accepted).sum())
    low, high = exact_interval(k, n)
    return {"prompts": int(len(labels)), "accepted": n, "accepted_share": n / len(labels) if len(labels) else None,
            "errors": k, "error_rate": k / n if n else None, "interval_95": {"low": low, "high": high},
            "reading": target_reading(low, high)}


def newtrials(paths=None):
    p = dict(DEFAULTS, **(paths or {}))
    settled_path = Path(p["settled"])
    if not settled_path.exists():
        raise SystemExit(f"{rel(settled_path)} does not exist: the new-trial part runs only after the settled answers are "
                         "committed (THE BLINDED SAMPLE; step 9)")
    data = load_json(p["out"], {}) or {}
    val = (data.get("validation") or {}).get("i111")
    if not val or "applied" not in val:
        raise SystemExit(f"{rel(p['out'])} has no validation part with I-111: run validation first (step 8)")
    applied = val["applied"]
    settled = read_settled(settled_path)
    rule = read_rule_labels(p["rule_labels"])
    ids, _, probs = read_predictions(p["new_predictions"])
    if probs.shape[1] != 3:
        raise SystemExit("the new trials' predictions must have 3 probability columns")
    rcal = release_calibration(p["release_calibration"])
    rule_y = np.array([rule.get(i, -1) for i in ids], dtype=np.int64)
    set_y = np.array([settled.get(i, -2) for i in ids], dtype=np.int64)  # -2: not in the sample, -1: can't tell
    in_rule = rule_y >= 0
    in_sample = (set_y >= 0) & in_rule  # a sampled prompt left out at step 5 leaves the sample too (THE REGISTRATION)
    notes = []
    if applied["threshold"] is None:
        i111_new = {"result": "no threshold: I-111 found none on validation at this size, so there is nothing to apply"}
        use = None
        reason = "not computed: I-111 found no threshold at this size"
    elif applied["score"] != "confidence":
        need_what = ("v0.5's answers to exchanged new-trial prompts" if applied["score"] == "confidence_exchange"
                     else "the three runs' answers on the new trials")
        i111_new = {"not_built": f"NOT BUILT: I-111's new-trial part. Its chosen score is {SCORE_TEXT[applied['score']]}, "
                                 f"which needs {need_what}; the pod produces neither (THE POD)."}
        use = None
        reason = i111_new["not_built"]
    else:
        z = raw_logits_from_calibrated(probs, rcal["params"])
        calp = temperature_family(z, applied["calibration"]["params"])
        answers, conf = calp.argmax(1), calp.max(1)
        accepted = conf >= applied["threshold"]
        i111_new = {"threshold": applied["threshold"], "percentile": applied["percentile"], "score": applied["score"],
                    "calibration": applied["calibration"],
                    "against_rule_labels": accepted_error(answers[in_rule], rule_y[in_rule], accepted[in_rule]),
                    "against_settled_answers": accepted_error(answers[in_sample], set_y[in_sample], accepted[in_sample]),
                    "reading_rule": ("\"within the target\" when the exact binomial interval includes 0.05 or lies below "
                                     "it, \"above the target\" when it lies wholly above"),
                    "guarantee": GUARANTEE}
        use = {"answers": answers, "score": conf, "threshold": applied["threshold"]}
        reason = None
    groups = {}
    for source, y, mask in (("rule label", rule_y, in_rule), ("settled answer", set_y, in_sample)):
        for k, a in enumerate(ANSWERS):
            m = mask & (y == k)
            entry = {"prompts": int(m.sum()), **calibration_summary(y[m], probs[m])}
            if use is not None:
                entry.update(handoff_summary(y[m], use["answers"][m], use["score"][m], use["threshold"]))
            else:
                entry["handoff"] = reason
            groups[f"{source}: {a}"] = entry
    notes.append("the comparator that is a baseline or a time point cannot occur among these prompts, since both groups "
                 "are arms (THE REGISTRATION records this departure from row I-56)")
    notes.append("prompts whose annotated evidence lies outside the input: does not apply, the new trials carry no "
                 "annotated evidence")
    result = {"plan": PLAN, "written_utc": now(),
              "inputs": {"predictions": file_entry(p["new_predictions"]), "rule_labels": file_entry(p["rule_labels"]),
                         "settled": file_entry(settled_path),
                         "release_calibration": {"file": rcal["file"], "sha256": rcal["sha256"]}},
              "prompts": int(len(ids)), "with_rule_label": int(in_rule.sum()),
              "sample_with_settled_answer": int(in_sample.sum()),
              "sample_cant_tell": int(((set_y == -1) & in_rule).sum()),
              "sample_left_out_at_step_5": int(((set_y != -2) & ~in_rule).sum()),
              "rule_labeled_without_prediction": sum(1 for i, y in rule.items() if y >= 0 and i not in set(ids)),
              "settled_without_prediction": sum(1 for i in settled if i not in set(ids)),
              "i111": i111_new, "i56": {"groups": groups, "notes": notes}}
    data["plan"] = PLAN
    data["new_trials"] = result
    write_json(p["out"], data)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("validation", "newtrials"))
    ap.add_argument("--out", type=Path, default=DEFAULTS["out"])
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    a = ap.parse_args(argv)
    if a.command == "validation":
        r = validation({"out": a.out}, resamples=a.resamples)
        print(json.dumps({"written": rel(a.out), "i111": r["i111"]["result"]}))
    else:
        newtrials({"out": a.out})
        print(json.dumps({"written": rel(a.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
