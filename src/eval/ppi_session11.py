"""The estimators of THE REGISTRATION (docs/prompt_session11.md: THE REGISTRATION, THE BLINDED SAMPLE; I-109), and the
simulation of step 2 that gives the expected widths of H1's and H2's intervals.

The design. Every prompt i of the main test has a stratum h (THE RULE (6)'s case), a trial (its NCT number) and, from
the rule's label, a proxy value f_i. The prompts of THE BLINDED SAMPLE also have, from the readers' settled answer, a
value y_i. The prediction-powered (PPI) mean of the values, stratified as the sample was drawn, is

    sum over strata h of w_h * ( mean of f over all of h's prompts + mean of (y - f) over h's sampled prompts ),

with w_h = N_h / N, the stratum's share of all prompts. The domain of the estimand (the prompts whose article reports
the outcome for the two groups, so that the settled answer is not "can't tell") enters as a ratio: the PPI mean of
(value times reported), whose proxy is the value itself, divided by the PPI mean of reported, whose proxy is 1 for
every prompt. Log loss uses the value -log p(answer); accuracy uses being wrong, and accuracy is 1 minus that ratio;
macro-F1 against the article is computed from the PPI ratios of the nine cells of the confusion matrix (the article's
answer by the system's answer).

Intervals: 10,000 bootstrap resamples. In each resample and each stratum, the stratum's trials are drawn with
replacement, as many as the stratum has; a drawn trial brings all of its prompts in that stratum to the stratum's mean
of f, and its sampled prompts in that stratum to the stratum's mean of (y - f), as many times as it was drawn. Every
statistic and every difference between two systems or inputs is computed on the same resamples (one array of trial
counts per stratum, reused), and an interval is the 2.5th and 97.5th percentiles of its resampled values (numpy's
percentile, linear).

How the plan's open points are read here:
- The strata's weights are the shares of all prompts in the full set and stay fixed across resamples, as the strata
  themselves are fixed by the design.
- A prompt left out at step 5 (THE RULE (9): significant with equal values, so with no rule label) leaves both the full
  set and, if it was drawn, the sample; the strata's sizes and weights are taken after it leaves. Such prompts are
  counted.
- A resample in which a stratum's drawn trials hold no sampled prompt takes 0 for that stratum's correction term; a
  resample whose estimated share reported is not above 0 gives no ratio and is left out of the percentiles. Both are
  counted and reported.
- Log loss clips the probability of the answer at 1e-12, as src/eval/metrics.py does.
- Macro-F1 from the cells: each cell's estimated share is clipped at 0 before use (a PPI estimate of a small share can
  fall below 0); F1 of an answer is 2 TP / (2 TP + FP + FN) from the estimated shares, 0 when TP is 0; the macro average
  is over the answers present (an estimated row or column share above 0), as metrics.macro_f1 averages over the classes
  present in the labels or the predictions.

Command (the linked shell; it reads no result on the new trials):
  python3 src/eval/ppi_session11.py simulate [--replications 200] [--resamples 10000]
prints the simulation of step 2 as JSON: the expected half-width of H1's and H2's intervals for rule error rates of 5,
10 and 20 percent at the pool's size, with the assumptions it states.
"""
import argparse
import collections
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261004
RESAMPLES = 10_000
EPS = 1e-12
ANSWERS = ("significantly increased", "significantly decreased", "no significant difference")
CANT_TELL = "can't tell"
CASES = ("three or more groups", "interval only", "ratio", "two groups")


def canon_answer(text):
    """A reader's answer as one of the four: spaces trimmed, case ignored, a curly apostrophe read as a straight one."""
    t = " ".join(str(text).strip().lower().replace("’", "'").split())
    if t in ANSWERS or t == CANT_TELL:
        return t
    raise ValueError(f"not one of the four answers: {text!r}")


class Design:
    """The prompts of the main test with their strata and trials, and which of them were sampled.

    ids: prompt IDs (the full set, after step 5's exclusions); strata: each prompt's stratum; trials: each prompt's
    trial; sampled: the IDs of the sampled prompts (a subset of ids)."""

    def __init__(self, ids, strata, trials, sampled):
        self.ids = list(ids)
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("duplicate prompt IDs")
        self.index = {p: k for k, p in enumerate(self.ids)}
        sampled = set(sampled)
        missing = sampled - set(self.ids)
        if missing:
            raise ValueError(f"sampled prompts not in the full set: {sorted(missing)[:5]}")
        self.sampled = np.array([p in sampled for p in self.ids])
        order = [c for c in CASES if c in set(strata)] + sorted(set(strata) - set(CASES))
        self.strata = order
        self.n = len(self.ids)
        self.rows = {}      # stratum -> row indices
        self.tix = {}       # stratum -> each row's trial index within the stratum
        self.trials = {}    # stratum -> the stratum's trials, in first-seen order
        for h in order:
            rows = np.array([k for k, s in enumerate(strata) if s == h])
            names = list(dict.fromkeys(trials[k] for k in rows))
            pos = {t: j for j, t in enumerate(names)}
            self.rows[h] = rows
            self.trials[h] = names
            self.tix[h] = np.array([pos[trials[k]] for k in rows])
        self.weights = {h: len(self.rows[h]) / self.n for h in order}
        for h in order:
            if not self.sampled[self.rows[h]].any():
                raise ValueError(f"stratum {h!r} has no sampled prompt")

    def counts(self, resamples=RESAMPLES, seed=SEED):
        """One array of trial counts per stratum (resamples by trials), drawn once and reused by every statistic: row
        0 is the observed data (every trial once)."""
        rng = np.random.default_rng(seed)
        out = {}
        for h in self.strata:
            t = len(self.trials[h])
            draws = rng.integers(0, t, size=(resamples, t))
            flat = (draws + np.arange(resamples)[:, None] * t).ravel()
            c = np.ones((resamples + 1, t))
            c[1:] = np.bincount(flat, minlength=resamples * t).reshape(resamples, t)
            out[h] = c
        return out


def ppi_mean(design, f, y, counts):
    """The stratified PPI mean for each row of counts (row 0, the estimate; the rest, the resamples).

    f: the proxy value of every prompt (length design.n); y: the value from the settled answer, read only where the
    prompt was sampled. Returns (values, empty) where empty counts, per stratum, the resamples whose drawn trials hold
    no sampled prompt (their correction term is 0)."""
    f, y = np.asarray(f, dtype=float), np.asarray(y, dtype=float)
    total = np.zeros(next(iter(counts.values())).shape[0])
    empty = {}
    for h in design.strata:
        rows, tix, c = design.rows[h], design.tix[h], counts[h]
        t = len(design.trials[h])
        s_all = np.bincount(tix, f[rows], t)
        n_all = np.bincount(tix, None, t).astype(float)
        smp = design.sampled[rows]
        d = np.where(smp, y[rows] - f[rows], 0.0)
        s_cor = np.bincount(tix, d, t)
        n_cor = np.bincount(tix, smp.astype(float), t)
        mean_all = (c @ s_all) / (c @ n_all)
        den = c @ n_cor
        cor = np.divide(c @ s_cor, den, out=np.zeros_like(den), where=den > 0)
        empty[h] = int((den[1:] == 0).sum())
        total += design.weights[h] * (mean_all + cor)
    return total, empty


def ppi_ratio(design, f, y, reported, counts):
    """The domain as a ratio: PPI mean of (value times reported) over PPI mean of reported (proxy 1 everywhere).

    f: the proxy value; y: the value from the settled answer (any number where not reported); reported: 1 where the
    settled answer is one of the three answers, 0 where it is "can't tell" (read only where sampled)."""
    reported = np.asarray(reported, dtype=float)
    num, e1 = ppi_mean(design, f, np.asarray(y, dtype=float) * reported, counts)
    den, _ = ppi_mean(design, np.ones(design.n), reported, counts)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(den > 0, num / den, np.nan)
    return ratio, {"empty_sample_resamples": e1, "nonpositive_share_resamples": int((den[1:] <= 0).sum())}


def answer_values(probs, labels, kind):
    """Per prompt: -log p(label) (kind "loss") or 1 when the system's answer is not the label (kind "error")."""
    probs, labels = np.asarray(probs, dtype=float), np.asarray(labels)
    out = np.zeros(len(labels))
    ok = labels >= 0
    if kind == "loss":
        out[ok] = -np.log(np.clip(probs[np.flatnonzero(ok), labels[ok]], EPS, None))
    elif kind == "error":
        out[ok] = (probs[ok].argmax(1) != labels[ok]).astype(float)
    else:
        raise ValueError(kind)
    return out


def macro_f1_from_cells(cells):
    """Macro-F1 from estimated cell shares, array (..., 3, 3) indexed [true answer, system's answer]."""
    cells = np.clip(np.asarray(cells, dtype=float), 0.0, None)
    tp = np.diagonal(cells, axis1=-2, axis2=-1)
    row = cells.sum(-1)
    col = cells.sum(-2)
    fp, fn = col - tp, row - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(tp > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    present = (row > 0) | (col > 0)
    k = present.sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(k > 0, (f1 * present).sum(-1) / k, np.nan)


def system_estimates(design, probs, rule_labels, settled_labels, counts):
    """Every PPI figure of one system on one input: log loss, error (and accuracy), macro-F1, each as estimate and
    resampled values, against the article's answer over the domain.

    probs: (n, 3); rule_labels: (n,) indices; settled_labels: (n,) indices, -1 where "can't tell" (read only where
    sampled)."""
    rule_labels, settled_labels = np.asarray(rule_labels), np.asarray(settled_labels)
    reported = (settled_labels >= 0).astype(float)
    out, notes = {}, {}
    for kind in ("loss", "error"):
        f = answer_values(probs, rule_labels, kind)
        y = answer_values(probs, settled_labels, kind)
        out[kind], notes[kind] = ppi_ratio(design, f, y, reported, counts)
    out["accuracy"] = 1.0 - out["error"]
    pred = np.asarray(probs).argmax(1)
    cells = np.zeros((out["loss"].shape[0], 3, 3))
    for a in range(3):
        for b in range(3):
            f = ((rule_labels == a) & (pred == b)).astype(float)
            y = ((settled_labels == a) & (pred == b)).astype(float)
            cells[:, a, b], _ = ppi_ratio(design, f, y, reported, counts)
    out["macro_f1"] = macro_f1_from_cells(cells)
    out["cells"] = cells
    return out, notes


def interval(values):
    """Estimate (row 0) and the 2.5th and 97.5th percentiles of the resamples (rows 1 on), resamples that gave no
    value left out and counted."""
    v = np.asarray(values, dtype=float)
    rest = v[1:][np.isfinite(v[1:])]
    lo, hi = (np.percentile(rest, [2.5, 97.5]) if len(rest) else (np.nan, np.nan))
    return {"estimate": float(v[0]), "low": float(lo), "high": float(hi), "resamples_used": int(len(rest)),
            "resamples_without_value": int(len(v) - 1 - len(rest))}


def wholly_below_zero(iv):
    return bool(np.isfinite(iv["high"]) and iv["high"] < 0)


# ---------------------------------------------------------------- the simulation of step 2

def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_predictions(path):
    rows = read_csv(path)
    return {r["id"]: (int(r["label"]), np.array([float(r["p0"]), float(r["p1"]), float(r["p2"])])) for r in rows}


def temperature_calibrate(raw, param):
    """The release's temperature family as calibration_family_cv.apply_family applies it (its calibrated()): T is
    exp(param) clipped to [0.1, 10], and the calibrated probabilities are softmax(log(p) / T), the probabilities floored
    at 1e-300 as the release floors them."""
    t = float(np.clip(np.exp(param), 0.1, 10.0))
    z = np.log(np.maximum(raw, 1e-300)) / t
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def simulate(prompts_csv, sample_csv, full_pred, title_pred_raw, calibration_json, prior_shares, test_records=None,
             error_rates=(0.05, 0.10, 0.20), cant_tell_rate=0.10, replications=200, resamples=RESAMPLES, seed=SEED):
    """The expected half-width of H1's interval (v0.5's log loss minus the prior's) and of H2's (with the article minus
    with the title alone) at the pool's size, for each rule error rate.

    Each replication keeps the real design: the main test's prompts, strata and trials (prompts.csv) and the sample's
    200 prompts (sample.csv), which carry no result. Each trial is given one of EI's test articles, drawn with
    random.Random(seed), and each of its prompts one of that article's test prompts, drawn with replacement, which
    brings the prompt's true answer and v0.5's answers to it with the article (its evaluated test predictions) and with
    the title alone (session 9's title check, calibrated by the release's temperature); this keeps answers within a
    trial correlated as answers within an article are. The rule's label equals the true answer except, with the error
    rate, one of the other two answers chosen at random; the settled answer equals the true answer except "can't tell"
    with cant_tell_rate, independently. Assumptions, stated in the output: these error and can't-tell models, and EI's
    test split standing in for the new trials."""
    rng = random.Random(seed)
    prompts = read_csv(prompts_csv)
    sample_ids = [r["id"] for r in read_csv(sample_csv)]
    ids = [r["id"] for r in prompts]
    design = Design(ids, [r["case"] for r in prompts], [r["nct"] for r in prompts], sample_ids)
    full = read_predictions(full_pred)
    title_raw = read_predictions(title_pred_raw)
    spec = json.loads(Path(calibration_json).read_text(encoding="utf-8"))
    if spec.get("family") != "temperature":
        raise SystemExit(f"the simulation applies the temperature family only; calibration.json has {spec.get('family')}")
    t_param = float(spec["params"][0])
    pmcid_of = {}
    if test_records:
        with open(test_records, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pmcid_of[r["id"]] = str(r.get("group", {}).get("pmcid", ""))
    both = sorted(set(full) & set(title_raw))
    by_article = collections.defaultdict(list)
    for p in both:
        by_article[pmcid_of.get(p, p)].append(p)
    articles = sorted(by_article)
    prior = np.asarray(prior_shares, dtype=float)
    trial_names = list(dict.fromkeys(r["nct"] for r in prompts))
    result = {"assumptions": {
        "design": f"{len(ids)} prompts in {len(trial_names)} trials, {len(sample_ids)} sampled, strata "
                  f"{ {h: len(design.rows[h]) for h in design.strata} }",
        "stand_in": "EI's test prompts, each trial of the new trials given one test article and each of its prompts one of "
                    "that article's prompts, drawn with replacement",
        "rule_error": "with the error rate, the rule's label is one of the other two answers, chosen at random",
        "cant_tell_rate": cant_tell_rate, "replications": replications, "resamples": resamples, "seed": seed,
        "release_temperature": t_param}, "by_error_rate": {}}
    for e in error_rates:
        h1, h2 = [], []
        for rep in range(replications):
            art_of_trial = {t: rng.choice(articles) for t in trial_names}
            src = [rng.choice(by_article[art_of_trial[r["nct"]]]) for r in prompts]
            true = np.array([full[p][0] for p in src])
            pf = np.array([full[p][1] for p in src])
            pt = temperature_calibrate(np.array([title_raw[p][1] for p in src]), t_param)
            rule = true.copy()
            for k in range(len(rule)):
                if rng.random() < e:
                    rule[k] = rng.choice([a for a in range(3) if a != true[k]])
            settled = np.array([-1 if rng.random() < cant_tell_rate else int(a) for a in true])
            counts = design.counts(resamples, seed + 1 + rep)
            reported = (settled >= 0).astype(float)
            pp = np.tile(prior, (len(ids), 1))
            lf, _ = ppi_ratio(design, answer_values(pf, rule, "loss"), answer_values(pf, settled, "loss"), reported, counts)
            lp, _ = ppi_ratio(design, answer_values(pp, rule, "loss"), answer_values(pp, settled, "loss"), reported, counts)
            lt, _ = ppi_ratio(design, answer_values(pt, rule, "loss"), answer_values(pt, settled, "loss"), reported, counts)
            i1, i2 = interval(lf - lp), interval(lf - lt)
            h1.append((i1["high"] - i1["low"]) / 2)
            h2.append((i2["high"] - i2["low"]) / 2)
        result["by_error_rate"][f"{e:.2f}"] = {
            "h1_half_width": {"mean": float(np.mean(h1)), "p10": float(np.percentile(h1, 10)),
                              "p90": float(np.percentile(h1, 90))},
            "h2_half_width": {"mean": float(np.mean(h2)), "p10": float(np.percentile(h2, 10)),
                              "p90": float(np.percentile(h2, 90))}}
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--prompts", default=str(ROOT / "results/session11/new_trials/prompts.csv"))
    s.add_argument("--sample", default=str(ROOT / "results/session11/blinded_sample/sample.csv"))
    s.add_argument("--full", default=str(ROOT / "results/fiorillo_v0_5/predictions/s9_ei_wavg_evidence_effect_test.csv"))
    s.add_argument("--title", default=str(ROOT / "results/fiorillo_v0_5/checks_v05/s9_ei_wavg_title-raw_evidence_effect_test.csv"))
    s.add_argument("--calibration", default=str(ROOT / "models/fiorillo_v0_5/release/evidence_effect/calibration.json"))
    s.add_argument("--records", default=str(ROOT / "data/processed/session8/evidence_effect_test.jsonl"))
    s.add_argument("--prior", default="0.30400159267370097,0.24427632888711925,0.4517220784391798",
                   help="EI's training-split answer shares (results/fiorillo_v0_5/comparison.json, ei_prior)")
    s.add_argument("--cant-tell-rate", type=float, default=0.10)
    s.add_argument("--replications", type=int, default=200)
    s.add_argument("--resamples", type=int, default=RESAMPLES)
    a = ap.parse_args(argv)
    if a.command == "simulate":
        out = simulate(a.prompts, a.sample, a.full, a.title, a.calibration, [float(x) for x in a.prior.split(",")],
                       a.records, cant_tell_rate=a.cant_tell_rate, replications=a.replications, resamples=a.resamples)
        print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
