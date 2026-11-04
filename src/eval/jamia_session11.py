"""Session 11's JAMIA version (docs/prompt_session11.md, THE JAMIA VERSION and correction 12): the calibration analyses it
adds (I-54, I-116, I-124), from prediction files that already exist.

Subcommands (from the project folder, or with --root):
  python3 src/eval/jamia_session11.py analyses
writes results/session11/jamia_calibration.json and, in docs/preprint/jamia/figures/, corp_reliability_ei.pdf,
corp_reliability_newtrials.pdf and corp_reliability_pubmedqa.pdf (one panel for each answer against the rest) and
newtrials_logloss.pdf (the new trials' log loss by input, from results/session11/new_trials.json).
  python3 src/eval/jamia_session11.py build
writes, in docs/preprint/jamia/, fiorillo_jamia.tex and supplement.tex from src/eval/jamia_text_session11.py and the
preprint's source (docs/preprint/v2/source/), the table fragments in tables/, the LaTeX of tripod_llm_checklist.md and
data_rights_ledger.md, and figure_sources.json, which src/eval/check_preprint_session10.py reads. Every number that
comes from a results file is read from it here; a number the preprint printed takes the preprint's entry in
docs/preprint/figure_sources.json (see CARRY), and the build prints what it carried and what it could not place.

How the plan's open points are read here:
- The systems and files. Evidence Inference 2.0 (EI): v0.5's evaluated test predictions
  (results/fiorillo_v0_5/predictions/s9_ei_wavg_evidence_effect_test.csv, calibrated, as evaluated). PubMedQA: s7_b3's
  test predictions as evaluated (results/fiorillo_v0_3/predictions/s7_b3_pubmedqa_answer_test.csv). The new trials:
  v0.5 with the full article (results/session11/predictions/s9_ei_wavg_full_evidence_effect_newtrials.csv) against THE
  RULE's labels on the main test's labeled prompts (results/session11/new_trials/rule_labels.csv, arm "main"). The new
  trials' article-based labels exist only on the sample, so these figures use the rule's labels, as the session's other
  figures on every prompt do.
- CORP (Dimitriadis, Gneiting and Jordan, PNAS 2021), for each answer against the rest: the forecast is that answer's
  probability and the outcome whether it is the label. The recalibrated forecast is the isotonic fit of the outcome on
  the forecast by pool-adjacent-violators, equal forecasts pooled first. The consistency band: 1,000 sets of outcomes
  drawn as Bernoulli(forecast) (numpy's default_rng(20261004), one generator for every fit in the order the file runs
  them), each refitted; the band is the 5th and 95th percentiles of the refits at each distinct forecast (a 90 percent
  band). The decomposition of the mean binary log loss S (probabilities clipped at 1e-12, as src/eval/metrics.py clips):
  miscalibration MCB = S(forecast) - S(recalibrated); discrimination DSC = S(base rate) - S(recalibrated); uncertainty
  UNC = S(base rate); so S = MCB - DSC + UNC.
- The top-label ECE is src/eval/metrics.py's (15 equal-width bins). The class-wise ECE (Kull et al., NeurIPS 2019) is
  the mean over the answers of the binned ECE of that answer's probability against whether it is the label, with the
  same 15 bins and edges.
- I-116's debiased calibration error is Kumar, Liang and Ma's (NeurIPS 2019), as their code computes it for continuous
  probabilities (get_top_calibration_error, which calls lower_bound_scaling_ce with 15 bins of equal mass and
  unbiased_l2_ce; github.com/p-lambda/verified_calibration, calibration/utils.py, read on 4 November 2026): the
  top-label confidence binned into 15 bins of equal mass (their get_equal_bins: the sorted confidences split into 15
  parts by numpy's array_split, each boundary halfway between neighboring parts, the last at 1, repeated boundaries
  dropped; a confidence goes to the first bin whose boundary is at least it); in each bin with at least 2 prompts, the
  squared difference of the mean confidence and the accuracy, minus accuracy (1 - accuracy) / (n - 1); the root of the
  bins' size-weighted sum, taken as 0 when the sum is below 0. It is an l2 error, so it is reported beside the binned
  (l1) ECE, with the plug-in l2 error on the same bins. The share of log loss from answers whose true label gets a
  probability under 0.01 is the sum of -log p(label) over those prompts divided by the sum over all prompts.
- I-124: the prior the PubMedQA comparison used is the answer shares of the whole training split (PQA-A's artificial
  labels included), the prior src/eval/compare_session9.py gives; the other is the answer shares of the expert-labeled
  items (group source pqa_labeled) of the training and validation splits, each item counted once (the training split
  writes each of its 350 expert-labeled items three times). Each is given with its log loss on the 500 test items.
  Labels 0, 1 and 2 are yes, no and maybe.
- Correction 13 (b), after the review of the JAMIA version (exploratory): the top-label ECE of v0.5 with the full
  article on the sample against the readers' settled answers (results/session11/blinded_sample/settled.csv; the sampled
  prompts with a rule label whose settled answer is one of the three answers, each counted once, as new_trials.json
  gives the figure, which it must equal), and the ECE that a perfectly calibrated model shows by chance on the same
  forecasts: 5,000 sets of outcomes drawn from the forecasts themselves (a generator of its own, numpy's
  default_rng(20261004), so that the CORP bands above are unchanged), each scored with the same ECE; their mean and 95th
  percentile, as the limit of v0.4's first criterion was set (docs/osf_prereg_fiorillo_v0_4.md).
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261004
RESAMPLES = 1000
EPS = 1e-12
BINS = 15
EI_ANSWERS = ("significantly increased", "significantly decreased", "no significant difference")
PQA_ANSWERS = ("yes", "no", "maybe")
OUT = "results/session11/jamia_calibration.json"
FIGS = "docs/preprint/jamia/figures"
EI_TEST = "results/fiorillo_v0_5/predictions/s9_ei_wavg_evidence_effect_test.csv"
PQA_TEST = "results/fiorillo_v0_3/predictions/s7_b3_pubmedqa_answer_test.csv"
NT_FULL = "results/session11/predictions/s9_ei_wavg_full_evidence_effect_newtrials.csv"
NT_RULE = "results/session11/new_trials/rule_labels.csv"
NT_SETTLED = "results/session11/blinded_sample/settled.csv"
CHANCE_SETS = 5000
PQA_SPLITS = "data/processed/public/pubmedqa_answer_{}.jsonl"
COMPARISON = "results/fiorillo_v0_5/comparison.json"
NT_JSON = "results/session11/new_trials.json"
KUMAR = {"repository": "https://github.com/p-lambda/verified_calibration", "file": "calibration/utils.py",
         "branch": "master", "read_utc": "2026-11-04T10:40:21Z",
         "sha256": "91e774b147f3c8d00c4ad8585fa267739b6e555ab27b0bbf11446ceac9961a75"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_predictions(path):
    rows = read_csv(path)
    ids = [r["id"] for r in rows]
    labels = np.array([int(r["label"]) for r in rows])
    probs = np.array([[float(r["p0"]), float(r["p1"]), float(r["p2"])] for r in rows])
    return ids, labels, probs


# ---------------------------------------------------------------- the measures

def ece_top(labels, probs, bins=BINS):
    """src/eval/metrics.py's ece: 15 equal-width bins on the top-label confidence."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    which = np.searchsorted(edges[1:-1], conf, side="left")
    gap = np.bincount(which, conf, bins) - np.bincount(which, correct, bins)
    return float(np.abs(gap).sum() / len(conf))


def chance_ece(probs, rng, sets=CHANCE_SETS):
    """The top-label ECE of these forecasts on outcomes drawn from the forecasts themselves, once per set."""
    cum = probs.cumsum(1)
    out = np.empty(sets)
    for k in range(sets):
        u = rng.random(len(probs))
        labels = np.minimum((u[:, None] > cum).sum(1), probs.shape[1] - 1)
        out[k] = ece_top(labels, probs)
    return out


def ece_binary(p, y, bins=BINS):
    """The same bins and edges for one answer's probability against whether it is the label."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.searchsorted(edges[1:-1], p, side="left")
    gap = np.bincount(which, p, bins) - np.bincount(which, y, bins)
    return float(np.abs(gap).sum() / len(p))


def equal_mass_bins(conf, num_bins=BINS):
    """Kumar et al.'s get_equal_bins."""
    s = np.sort(np.asarray(conf, dtype=float))
    num_bins = min(num_bins, len(s))
    parts = np.array_split(s, num_bins)
    bounds = [(parts[i][-1] + parts[i + 1][0]) / 2.0 for i in range(len(parts) - 1)] + [1.0]
    return sorted(set(bounds))


def kumar_l2(conf, correct, num_bins=BINS):
    """(debiased l2 error, plug-in l2 error, the bins): Kumar et al.'s unbiased_l2_ce and plugin_ce (power 2) on
    get_equal_bins, a confidence going to the first bin whose boundary is at least it (numpy searchsorted, left)."""
    conf, correct = np.asarray(conf, dtype=float), np.asarray(correct, dtype=float)
    bounds = equal_mass_bins(conf, num_bins)
    which = np.searchsorted(bounds, conf)
    n = len(conf)
    deb, plug = 0.0, 0.0
    for b in range(len(bounds)):
        m = which == b
        k = int(m.sum())
        if k == 0:
            continue
        diff2 = (conf[m].mean() - correct[m].mean()) ** 2
        plug += k / n * diff2
        if k >= 2:
            acc = correct[m].mean()
            deb += k / n * (diff2 - acc * (1.0 - acc) / (k - 1.0))
    return max(deb, 0.0) ** 0.5, plug ** 0.5, bounds


def low_probability(labels, probs, threshold=0.01):
    p = probs[np.arange(len(labels)), labels]
    loss = -np.log(np.clip(p, EPS, None))
    low = p < threshold
    return {"threshold": threshold, "prompts": int(low.sum()), "share_of_prompts": float(low.mean()),
            "share_of_log_loss": float(loss[low].sum() / loss.sum()), "log_loss": float(loss.mean())}


def isotonic(x, y):
    """(distinct forecasts, the fit at each, the fit at every point): pool-adjacent-violators, equal x pooled first."""
    ux, inv = np.unique(x, return_inverse=True)
    sums = np.bincount(inv, y, len(ux))
    cnts = np.bincount(inv, None, len(ux))
    vals, wts, runs = [], [], []
    for v, w in zip(sums / cnts, cnts):
        vals.append(v)
        wts.append(w)
        runs.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, r2 = vals.pop(), wts.pop(), runs.pop()
            v1, w1, r1 = vals.pop(), wts.pop(), runs.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            wts.append(w1 + w2)
            runs.append(r1 + r2)
    fit_u = np.repeat(np.array(vals), runs)
    return ux, fit_u, fit_u[inv]


def binary_log_loss(p, y):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return float(np.mean(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))


def corp(x, y, rng, resamples=RESAMPLES):
    """CORP for one answer against the rest: the fit, the 90 percent consistency band and the decomposition."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ux, fit_u, fit = isotonic(x, y)
    draws = np.empty((resamples, len(ux)))
    for b in range(resamples):
        yb = (rng.random(len(x)) < x).astype(float)
        draws[b] = isotonic(x, yb)[1]
    lo, hi = np.percentile(draws, [5, 95], axis=0)
    r = float(y.mean())
    s_x, s_fit, s_r = binary_log_loss(x, y), binary_log_loss(fit, y), binary_log_loss(np.full(len(y), r), y)
    dec = {"base_rate": r, "S": s_x, "MCB": s_x - s_fit, "DSC": s_r - s_fit, "UNC": s_r, "distinct_forecasts": len(ux)}
    return dec, {"x": ux, "fit": fit_u, "low": lo, "high": hi}


def system(name, path, labels, probs, answers, rng, figure, title):
    """Every measure for one system, and its figure."""
    out = {"file": path, "n": int(len(labels)), "answers": list(answers),
           "top_label_ece_15": ece_top(labels, probs)}
    by = {a: ece_binary(probs[:, k], (labels == k).astype(float)) for k, a in enumerate(answers)}
    out["classwise_ece_15"] = float(np.mean(list(by.values())))
    out["classwise_ece_15_by_answer"] = by
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    deb, plug, bounds = kumar_l2(conf, correct)
    out["kumar_debiased_l2_ce_15_equal_mass"] = deb
    out["plugin_l2_ce_15_equal_mass"] = plug
    out["equal_mass_bin_boundaries"] = bounds
    out["low_probability"] = low_probability(labels, probs)
    out["corp"] = {}
    curves = {}
    for k, a in enumerate(answers):
        dec, curve = corp(probs[:, k], (labels == k).astype(float), rng)
        out["corp"][a] = dec
        curves[a] = curve
    out["corp_mcb_sum_over_answers"] = float(sum(out["corp"][a]["MCB"] for a in answers))
    draw(curves, probs, labels, answers, figure, title)
    return out


def draw(curves, probs, labels, answers, figure, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig, axes = plt.subplots(1, len(answers), figsize=(7.0, 2.6), sharey=True)
    for k, (ax, a) in enumerate(zip(axes, answers)):
        c = curves[a]
        ax.fill_between(c["x"], c["low"], c["high"], step="post", color="#9ecae1", alpha=0.6, linewidth=0,
                        label="90% consistency band")
        ax.plot([0, 1], [0, 1], color="#888888", linewidth=0.8, linestyle="--", label="perfect calibration")
        ax.step(c["x"], c["fit"], where="post", color="#08519c", linewidth=1.4, label="CORP fit (isotonic)")
        p = probs[:, k]
        ax.plot(p, np.full(len(p), -0.035), "|", color="#555555", markersize=4, alpha=0.25)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.06, 1.02)
        ax.set_title(a, fontsize=8)
        ax.set_xlabel("Forecast probability")
        if k == 0:
            ax.set_ylabel("Observed frequency (CORP fit)")
    axes[0].legend(loc="upper left", fontsize=6, frameon=False)
    fig.suptitle(title, fontsize=8.5)
    fig.tight_layout()
    Path(figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def forest(root, figure):
    """The new trials' log loss by input, against the articles (PPI) and against the rule's labels, from
    results/session11/new_trials.json, each with its 95 percent interval."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nt = json.loads((Path(root) / NT_JSON).read_text(encoding="utf-8"))
    rows = [("full", "The full article"), ("abstract", "Title and abstract"), ("title", "Title alone"),
            ("none", "No article"), ("prior", "Class prior")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    for i, (key, label) in enumerate(rows):
        y = len(rows) - 1 - i
        for part, dy, style in (("against_the_article", 0.13, dict(marker="s", color="#08519c")),
                                ("against_the_rule", -0.13, dict(marker="o", mfc="white", color="#6baed6"))):
            m = nt[part][key]["loss"]
            ax.errorbar(m["estimate"], y + dy, xerr=[[m["estimate"] - m["low"]], [m["high"] - m["estimate"]]],
                        fmt=style["marker"], color=style["color"], mfc=style.get("mfc", style["color"]),
                        ecolor=style["color"], elinewidth=1.1, capsize=2, markersize=4.5)
    ax.axvline(0, color="#bbbbbb", linewidth=0.6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for _, label in reversed(rows)])
    ax.set_xlabel("Log loss (lower is better), with 95 percent intervals")
    ax.plot([], [], "s", color="#08519c", label="against the articles' answers (PPI estimate)")
    ax.plot([], [], "o", color="#6baed6", mfc="white", label="against the rule's labels, every prompt")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.5, frameon=False)
    fig.tight_layout()
    Path(figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def pubmedqa_priors(root):
    def rows(split):
        with open(root / PQA_SPLITS.format(split), encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    train, val, test = rows("train"), rows("validation"), rows("test")

    def shares(rs):
        c = np.bincount([r["label"] for r in rs], minlength=3).astype(float)
        return c, c / c.sum()

    def test_loss(sh):
        return float(np.mean([-np.log(max(sh[r["label"]], EPS)) for r in test]))

    c_all, s_all = shares(train)
    # the training split writes each of its expert-labeled items three times (session 7's recipe); the prior counts
    # each item once
    rows_ex = [r for r in train + val if (r.get("group") or {}).get("source") == "pqa_labeled"]
    seen, expert = set(), []
    for r in rows_ex:
        if r["id"] not in seen:
            seen.add(r["id"])
            expert.append(r)
    c_ex, s_ex = shares(expert)
    return {"labels": list(PQA_ANSWERS), "test_items": len(test),
            "comparison_prior": {"source": "the whole training split's answer shares (" + PQA_SPLITS.format("train") +
                                 ", PQA-A's artificial labels included), as src/eval/compare_session9.py computes it",
                                 "items": int(c_all.sum()), "counts": c_all.astype(int).tolist(),
                                 "shares": s_all.tolist(), "test_log_loss": test_loss(s_all)},
            "expert_labeled_prior": {"source": "the expert-labeled items (group source pqa_labeled) of the training and "
                                     "validation splits, each item once (the training split writes each three times)",
                                     "items": int(c_ex.sum()), "rows_as_written": len(rows_ex),
                                     "counts": c_ex.astype(int).tolist(),
                                     "shares": s_ex.tolist(), "test_log_loss": test_loss(s_ex)}}


def analyses(root=ROOT):
    root = Path(root)
    rng = np.random.default_rng(SEED)
    figs = root / FIGS
    out = {"plan": "docs/prompt_session11.md, THE JAMIA VERSION (I-54, I-116, I-124) and correction 12",
           "written_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "seed": SEED, "consistency_resamples": RESAMPLES, "bins": BINS, "kumar_reference": KUMAR, "systems": {}}
    ids, labels, probs = read_predictions(root / EI_TEST)
    out["systems"]["ei_test"] = system("ei_test", EI_TEST, labels, probs, EI_ANSWERS, rng,
                                        figs / "corp_reliability_ei.pdf",
                                        "The released model on EI's test split (1,218 prompts)")
    ids, labels, probs = read_predictions(root / PQA_TEST)
    out["systems"]["pubmedqa_test"] = system("pubmedqa_test", PQA_TEST, labels, probs, PQA_ANSWERS, rng,
                                              figs / "corp_reliability_pubmedqa.pdf",
                                              "The PubMedQA model on PubMedQA's test split (500 items)")
    rule = {r["id"]: r["label"] for r in read_csv(root / NT_RULE) if r["arm"] == "main" and r["label"]}
    rows = [r for r in read_csv(root / NT_FULL) if r["id"] in rule]
    labels = np.array([EI_ANSWERS.index(rule[r["id"]]) for r in rows])
    probs = np.array([[float(r["p0"]), float(r["p1"]), float(r["p2"])] for r in rows])
    out["systems"]["new_trials_against_the_rule"] = system(
        "new_trials", NT_FULL, labels, probs, EI_ANSWERS, rng, figs / "corp_reliability_newtrials.pdf",
        f"The released model on the new trials, against the rule's labels ({len(rows)} prompts)")
    out["systems"]["new_trials_against_the_rule"]["labels_file"] = NT_RULE
    out["pubmedqa_priors"] = pubmedqa_priors(root)
    forest(root, figs / "newtrials_logloss.pdf")
    # correction 13 (b): the ECE on the sample against the settled answers, and the ECE a calibrated model shows by chance
    canon = lambda a: " ".join(a.strip().lower().replace("\u2019", "'").split())
    settled = {}
    for r in read_csv(root / NT_SETTLED):
        settled[r.get("prompt_id") or r.get("id")] = canon(r["settled_answer"])
    sample = [r for r in read_csv(root / NT_FULL) if r["id"] in rule and settled.get(r["id"]) in EI_ANSWERS]
    s_y = np.array([EI_ANSWERS.index(settled[r["id"]]) for r in sample])
    s_p = np.array([[float(r["p0"]), float(r["p1"]), float(r["p2"])] for r in sample])
    sims = chance_ece(s_p, np.random.default_rng(SEED))
    observed = ece_top(s_y, s_p)
    nt_json = json.loads((root / NT_JSON).read_text(encoding="utf-8"))
    reported_ece = nt_json["ece"]["full_on_the_sample_against_the_settled_answers"]
    if abs(reported_ece - observed) > 1e-9:
        raise SystemExit(f"the sample's ECE {observed} differs from new_trials.json's {reported_ece}")
    out["new_trials_sample_against_the_settled_answers"] = {
        "prompts": len(sample), "top_label_ece_15": observed,
        "weights": "none: each sampled prompt counts once, as new_trials.json gives the figure",
        "chance": {"sets": CHANCE_SETS, "seed": SEED, "mean": float(sims.mean()),
                   "p95": float(np.percentile(sims, 95)),
                   "method": "outcomes drawn from the forecasts themselves, each set scored with the same ECE"},
        "settled_file": NT_SETTLED}
    comp = json.loads((root / COMPARISON).read_text(encoding="utf-8"))
    reported = comp["metrics"]["evidence_effect"]["s9_ei_wavg"]["ece"]["estimate"]
    mine = out["systems"]["ei_test"]["top_label_ece_15"]
    if abs(reported - mine) > 1e-9:
        raise SystemExit(f"the top-label ECE {mine} differs from comparison.json's {reported}")
    out["checks"] = {"ei_test_top_label_ece_equals_comparison_json": True,
                     "pubmedqa_comparison_prior_test_log_loss_reported": comp["metrics"]["pubmedqa_answer"]["prior"]
                     ["log_loss"]["estimate"]}
    out["inputs"] = {p: sha256(root / p) for p in (EI_TEST, PQA_TEST, NT_FULL, NT_RULE, COMPARISON,
                                                   PQA_SPLITS.format("train"), PQA_SPLITS.format("validation"),
                                                   PQA_SPLITS.format("test"))}
    out["inputs"][NT_JSON] = sha256(root / NT_JSON)
    out["inputs"][NT_SETTLED] = sha256(root / NT_SETTLED)
    out["figures"] = {f"{FIGS}/{f}": sha256(figs / f) for f in ("corp_reliability_ei.pdf",
                                                                 "corp_reliability_pubmedqa.pdf",
                                                                 "corp_reliability_newtrials.pdf",
                                                                 "newtrials_logloss.pdf")}
    (root / OUT).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------- build: the JAMIA version's sources

JAMIA = "docs/preprint/jamia"
V2 = "docs/preprint/v2/source"
V1_SOURCES = "docs/preprint/figure_sources.json"
SRC = {"nt": "results/session11/new_trials.json", "cl": "results/session11/claims.json",
       "ag": "results/session11/agreement.json", "ac": "results/session11/acceptance.json",
       "ch": "results/session11/checks_ei.json", "pq": "results/session11/pubmedqa_title.json",
       "ex": "results/session11/extractor.json", "co": "results/session11/contamination.json",
       "us": "results/session11/usage_check_whole/usage_check.json", "pc": "results/session11/pod/pod_console.json",
       "jc": OUT, "cm": COMPARISON, "mf": "results/session11/new_trials/manifest.json",
       "rl": "results/session11/new_trials/rule_label_counts.json", "jv": "results/jev_head_to_head/comparison.json"}
# The places of the preprint's figure_sources.json (v1, docs/preprint/figure_sources.json) whose entries a number
# written plainly in a section may take: the number printed as it stands there takes the preprint's entry, or origin,
# for it. A section reused from the preprint (v_<name>) takes its own place first.
CARRY = {"abstract": ["text:abstract"], "background": ["text:intro", "text:related", "text:reading"],
         "objective": [], "m_data": ["text:data"], "m_model": ["text:model", "text:data"],
         "m_ei": ["text:tests", "text:results"], "m_newtrials": [], "m_checks": [], "m_calibration": [], "m_ai": [],
         "r_ei": ["text:results", "text:tests", "table:main_ei", "table:bar"], "r_calibration": [],
         "r_newtrials": [], "r_checks": [], "discussion": [], "conclusion": [], "statements": [],
         "s0": [], "s6x": [], "s7": [], "s8": [], "s9": [], "s10": [], "s11": [],
         # the preprint's sections as the supplement reuses them: their own place first, then the places the
         # preprint's earlier version (v1) printed the same paragraphs in
         "v_data": ["text:data"], "v_model": ["text:model"], "v_tests": ["text:tests"],
         "v_appB": ["text:appB", "text:tests", "text:results"],
         "v_results": ["text:results", "text:abstract", "table:main_ei", "table:bar"],
         "v_appA": ["text:appA", "table:runs"], "v_appC": ["text:appC", "table:answers"],
         "v_reading": ["text:reading", "table:reading"], "v_license": ["text:license", "table:k2"],
         "v_handoff": ["text:handoff", "table:handoff"], "v_appD": ["text:appD", "table:cost"],
         "v_intro": ["text:intro"], "v_related": ["text:related"], "v_limits": ["text:limits"],
         "v_discussion": ["text:discussion", "text:abstract", "text:results"],
         "v_appE": ["text:results", "text:appD", "text:appC", "text:appA", "text:data", "text:tests", "text:handoff",
                    "table:pubmedqa", "table:readmission", "table:pqa_answers"]}
GLOBAL_TEXT = True  # a number not found in a section's own places may take an entry from any text place of the
#                     preprint when every candidate gives the same file and key, derivation or origin
MAIN_TABLES_V2 = ["main_ei"]
FIGURES_V2 = ["reliability.pdf", "reading.pdf"]
MARK = re.compile(r"\[\[(.+?)\]\]", re.S)


def load_checker(root):
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_preprint", Path(root) / "src/eval/check_preprint_session10.py")
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    return cp


class Registry:
    """Every number the version prints, with its file and key or its origin, for figure_sources.json."""

    def __init__(self, root, cp):
        self.root, self.cp = Path(root), cp
        self.cache = {}
        self.entries, self.origins, self.dates, self.carried = [], [], [], []
        self.files = set()
        self.place = None

    def data(self, rel):
        if rel not in self.cache:
            self.cache[rel] = json.loads((self.root / rel).read_text(encoding="utf-8"))
        return self.cache[rel]

    def value(self, src, key, digits, scale=1.0, thousands=False):
        rel = SRC.get(src, src)
        v = self.cp.resolve(self.data(rel), key)
        printed = self.cp.fmt(v, digits, scale, thousands)
        self.entries.append({"printed": printed, "file": rel, "key": key, "value": v, "digits": digits,
                             "scale": scale, "thousands": thousands, "where": self.place, "label": "marker"})
        self.files.add(rel)
        return tex_number(printed)

    def origin(self, printed, origin):
        self.origins.append({"printed": printed, "where": [self.place], "origin": origin})
        return tex_number(printed)

    def date(self, src, key, form):
        rel = SRC.get(src, src)
        v = self.cp.resolve(self.data(rel), key)
        printed = self.cp.date_text(dt.datetime.strptime(v, "%Y-%m-%dT%H:%M:%SZ"), form)
        self.dates.append({"printed": printed, "file": rel, "key": key, "value": v, "format": form,
                           "where": self.place})
        self.files.add(rel)
        return printed

    def render(self, text, place):
        """The text with its markers replaced (the markers are described in src/eval/jamia_text_session11.py)."""
        self.place = place

        def one(m):
            f = m.group(1).split("|")
            kind = f[0]
            if kind == "v":
                scale = float(f[4]) if len(f) > 4 else 1.0
                return self.value(f[1], f[2], int(f[3]), scale, len(f) > 5 and f[5] == "th")
            if kind == "n":
                return self.value(f[1], f[2], 0, 1.0, True)
            if kind == "p":
                return self.value(f[1], f[2], int(f[3]), 100.0)
            if kind == "ci":
                d = int(f[3])
                return (f"{self.value(f[1], f[2] + '.estimate', d)} ({self.value(f[1], f[2] + '.low', d)} to "
                        f"{self.value(f[1], f[2] + '.high', d)})")
            if kind == "o":
                return self.origin(f[1], "|".join(f[2:]))
            if kind == "d":
                return self.date(f[1], f[2], f[3])
            raise ValueError(f"unknown marker {m.group(0)}")
        out = MARK.sub(one, text)
        if "[[" in out:
            raise SystemExit(f"an unclosed marker in {place}: {out[out.index('[['):out.index('[[') + 80]!r}")
        return out


def tex_number(printed):
    return "$-$" + printed[1:] if printed.startswith("-") else printed


def numeric_cites(text, authors):
    """The preprint's author-year citations (natbib) as the numbered style writes them."""
    def citet(m):
        keys = [k.strip() for k in m.group(1).split(",")]
        names = " and ".join(authors[k] for k in keys)
        return f"{names}~\\cite{{{','.join(keys)}}}"
    text = re.sub(r"\\citet\{([^}]+)\}", citet, text)
    text = re.sub(r"\\citep\[([^;\]]+);\]\[\]\{([^}]+)\}", lambda m: f"({m.group(1)})~\\cite{{{m.group(2)}}}", text)
    text = re.sub(r"\\citep\{([^}]+)\}", lambda m: f"\\cite{{{m.group(1)}}}", text)
    if re.search(r"\\cite[pt]", text):
        raise SystemExit("a citation the numbered style does not handle: " + re.search(r"\\cite[pt]\S*", text).group(0))
    return text


CARRIED_APPLIED = {}


def adapt(body, T):
    """A section of the preprint, as the supplement reuses it."""
    body = body.replace("\\end{document}", "")  # the preprint's last section runs to the end of its file
    body = re.sub(r"\A\s*\\section\{([^}]*)\}\s*\\label\{([^}]*)\}", r"\\subsection{\1}\\label{\2}", body)
    for a, b in T.FIRST_PERSON:
        body = body.replace(a, b)
    for a, b in T.CARRIED_FIXES:  # the review's fixes to the reused text (correction 13 (c)); each must apply once
        if a in body:
            CARRIED_APPLIED[a] = CARRIED_APPLIED.get(a, 0) + body.count(a)
            body = body.replace(a, b)
    body = numeric_cites(body, T.AUTHORS)
    # the main text's Table 1 is the preprint's Table tab:main; the supplement does not repeat it
    body = re.sub(r"\\begin\{table\}\[t\]((?:(?!\\end\{table\}).)*?)\\label\{tab:main\}.*?\\end\{table\}\s*", "", body,
                  flags=re.S)
    body = body.replace("Table~\\ref{tab:main}", "Table~\\idn{1} of the main text")
    body = body.replace("\\ref{tab:main}", "\\idn{1} of the main text")
    body = body.replace("Appendix~\\ref{", "Section~\\ref{").replace("Appendices~\\ref{", "Sections~\\ref{")
    body = body.replace("\\begin{table}[t]", "\\begin{table}[H]").replace("\\begin{figure}[t]", "\\begin{figure}[H]")
    return body


def md_table(md, widths, size=r"\scriptsize"):
    """The first Markdown table of a file as a LaTeX longtable, every cell's text escaped and URLs kept whole."""
    rows = [ln for ln in md.splitlines() if ln.startswith("|")]
    head, body = rows[0], rows[2:]

    def cells(line):
        return [c.strip() for c in line.strip().strip("|").split(" | ")]

    def esc(s):
        parts = re.split(r"(https?://[^\s)]+)", s)
        out = []
        for i, p in enumerate(parts):
            if i % 2:
                out.append("\\url{" + p.rstrip(".,;") + "}" + p[len(p.rstrip(".,;")):])
                continue
            # a long token with no space (a path or a hash) may break: a path at its slashes and dots, a hash anywhere
            longs = []

            def keep(m):
                tok, tail = m.group(1), m.group(2)
                if "/" in tok:
                    longs.append("\\url{" + tok + "}" + tail)
                elif re.fullmatch(r"[0-9a-f]{16,}", tok):
                    longs.append("\\allowbreak{}".join(tok[k:k + 8] for k in range(0, len(tok), 8)) + tail)
                else:
                    return m.group(0)
                return f"@@LONG{len(longs) - 1}@@"
            p = re.sub(r"([A-Za-z0-9_./:-]{16,}?)([.,;:)]*)(?=\s|$)", keep, p)
            p = p.replace("\\", "\\textbackslash{}")
            for a, b in (("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"),
                         ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")):
                p = p.replace(a, b)
            p = p.replace("\\textbackslash\\{\\}", "\\textbackslash{}")
            p = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", p)
            p = re.sub(r"`([^`]+)`", r"\\texttt{\1}", p)
            q, k = [], 0
            for ch in p:
                if ch == '"':
                    q.append("``" if k % 2 == 0 else "''")
                    k += 1
                else:
                    q.append(ch)
            joined = "".join(q)
            for k, v in enumerate(longs):
                joined = joined.replace(f"@@LONG{k}@@", v)
            out.append(joined)
        return "".join(out)
    spec = "".join(f">{{\\raggedright\\arraybackslash}}p{{{w}}}" for w in widths)
    h = " & ".join("\\textbf{" + esc(c) + "}" for c in cells(head)) + " \\\\"
    lines = [size, "\\setlength{\\tabcolsep}{3pt}", f"\\begin{{longtable}}{{@{{}}{spec}@{{}}}}", "\\toprule", h,
             "\\midrule", "\\endfirsthead", "\\toprule", h, "\\midrule", "\\endhead", "\\bottomrule", "\\endlastfoot"]
    for r in body:
        c = cells(r)
        if len(c) != len(widths):
            raise SystemExit(f"a row with {len(c)} cells, not {len(widths)}: {r[:80]}")
        lines.append(" & ".join(esc(x) for x in c) + " \\\\[1pt]")
    lines.append("\\end{longtable}")
    return "\n".join(lines) + "\n"


def md_after_table(md):
    """The Markdown after the first table, as paragraphs (headings in bold)."""
    lines = md.splitlines()
    last = max(i for i, ln in enumerate(lines) if ln.startswith("|"))
    out = []
    for ln in lines[last + 1:]:
        if ln.startswith("## "):
            out.append("\\paragraph{" + ln[3:].strip() + ".}")
        elif ln.strip():
            out.append(ln.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#"))
        else:
            out.append("")
    return "\n".join(out) + "\n"


def build(root=ROOT):
    """Writes docs/preprint/jamia/fiorillo_jamia.tex, supplement.tex, tables/<name>.tex, the checklist's and the
    ledger's LaTeX and figure_sources.json, and returns what the build log needs."""
    import shutil
    import jamia_text_session11 as T
    root = Path(root)
    cp = load_checker(root)
    reg = Registry(root, cp)
    jam = root / JAMIA
    (jam / "tables").mkdir(parents=True, exist_ok=True)
    (jam / "figures").mkdir(parents=True, exist_ok=True)
    v1 = json.loads((root / V1_SOURCES).read_text(encoding="utf-8"))
    v2_tex = (root / V2 / "fiorillo_preprint.tex").read_text(encoding="utf-8")
    v2 = cp.sections(v2_tex)

    # the supplement's sections: the preprint's, adapted, then the new ones
    supp = [("s0", T.SUPP_INTRO)]
    for heading, label, names, extra in T.SUPP_PLAN:
        for i, n in enumerate(names):
            body = adapt(v2[n], T)
            if i == 0:
                body = f"\\section{{{heading}}}\\label{{{label}}}\n\n" + body
            supp.append((f"v_{n}", body))
            CARRY.setdefault(f"v_{n}", [f"text:{n}"])
        if extra:
            supp.append((extra, T.SUPP_S6_ADD))
    supp += [("s7", T.SUPP_S7), ("s8", T.SUPP_S8), ("s9", T.SUPP_S9), ("s10", T.SUPP_S10), ("s11", T.SUPP_S11)]
    for heading, label, names, extra in T.SUPP_TAIL:
        for i, n in enumerate(names):
            body = adapt(v2[n], T)
            if i == 0:
                body = f"\\section{{{heading}}}\\label{{{label}}}\n\n" + body
            supp.append((f"v_{n}", body))
    unapplied = [a[:70] for a, _ in T.CARRIED_FIXES if CARRIED_APPLIED.get(a, 0) != 1]
    if unapplied:
        raise SystemExit(f"carried fixes that did not apply exactly once: {unapplied}")

    # the preprint's tables that either document inputs: copied (citations in the numbered style), each with the
    # preprint's entries and origins for the numbers it prints
    wanted = list(MAIN_TABLES_V2)
    for _, body in supp:
        wanted += [t for t in re.findall(r"\\input\{tables/([a-z_0-9]+)\.tex\}", body) if t not in wanted]
    report = {"table_numbers_without_entry": [], "carried": [], "several": [], "unplaced": [], "none": []}
    for t in wanted:
        frag = numeric_cites((root / V2 / "tables" / f"{t}.tex").read_text(encoding="utf-8"), T.AUTHORS)
        (jam / "tables" / f"{t}.tex").write_text(frag, encoding="utf-8")
        toks = {tok for _, tok, _ in cp.tokens(cp.clean(frag))}
        for tok in sorted(toks):
            es = [e for e in v1["entries"] + v1.get("dates", []) if e["where"] == f"table:{t}" and e["printed"] == tok]
            os_ = [o for o in v1["origins"] if f"table:{t}" in o["where"] and o["printed"] == tok]
            for e in es:
                (reg.dates if "format" in e else reg.entries).append(dict(e))
                if "file" in e:
                    reg.files.add(e["file"])
            for o in os_:
                reg.origins.append({"printed": tok, "where": [f"table:{t}"], "origin": o["origin"]})
            if not es and not os_:
                report["table_numbers_without_entry"].append((f"table:{t}", tok))
    for f in FIGURES_V2:
        shutil.copyfile(root / V2 / "figures" / f, jam / "figures" / f)

    # the new tables
    for name, body in T.TABLES.items():
        (jam / "tables" / f"{name}.tex").write_text(reg.render(body, f"table:{name}"), encoding="utf-8")

    # the checklist and the ledger, from their Markdown
    tri = (jam / "tripod_llm_checklist.md").read_text(encoding="utf-8")
    (jam / "tripod_llm_checklist.tex").write_text(md_table(tri, ["0.7cm", "4.1cm", "1.3cm", "2.8cm", "6.4cm"]),
                                                   encoding="utf-8")
    led = (jam / "data_rights_ledger.md").read_text(encoding="utf-8")
    (jam / "data_rights_ledger.tex").write_text(
        md_table(led, ["0.4cm", "2.3cm", "2.9cm", "5.2cm", "2.2cm", "2.2cm"], r"\tiny") + "\n\\footnotesize\n" +
        md_after_table(led), encoding="utf-8")

    def expand(body):
        """The body with each table fragment it inputs in place, for the order of citations."""
        return re.sub(r"\\input\{tables/([a-z_0-9]+)\.tex\}",
                      lambda m: (jam / "tables" / f"{m.group(1)}.tex").read_text(encoding="utf-8"), body)

    def document(front, sections, refs):
        rendered = [(name, reg.render(body, f"text:{name}")) for name, body in sections]
        cited = []
        for _, body in rendered:
            for keys in re.findall(r"\\cite\{([^}]+)\}", expand(body)):
                for k in keys.split(","):
                    if k.strip() not in cited:
                        cited.append(k.strip())
        missing = [k for k in cited if k not in refs]
        if missing:
            raise SystemExit(f"no reference for: {missing}")
        bib = ["\\begin{thebibliography}{99}", "\\setlength{\\itemsep}{1pt}"] + \
              [f"\\bibitem{{{k}}} {refs[k]}" for k in cited] + ["\\end{thebibliography}", "", "\\end{document}", ""]
        parts = [front] + [f"% SECTION: {name}\n{body}" for name, body in rendered]
        return "\n\n".join(parts) + "\n\n" + "\n".join(bib), cited, rendered

    main_tex, main_cited, main_r = document(T.FRONT, T.MAIN, T.REFERENCES)
    supp_tex, supp_cited, supp_r = document(T.SUPP_FRONT, supp, T.SUPP_REFERENCES)

    # the numbers of the preprint's reused sections that v1 does not give for them (src/eval/jamia_text_session11.py,
    # EXTRA), each registered as its entry says
    for place, items in T.EXTRA.items():
        reg.place = f"text:{place}"
        for printed, spec in items:
            if spec[0] == "o":
                reg.origin(printed, spec[1])
            elif spec[0] == "v":
                got = reg.value(spec[1], spec[2], spec[3], 1.0, spec[3] == 0)
                if got.replace("$-$", "-") != printed:
                    raise SystemExit(f"EXTRA {place} {printed}: the file gives {got}")
            elif spec[0] == "d":
                got = reg.date(spec[1], spec[2], spec[3])
                if got != printed:
                    raise SystemExit(f"EXTRA {place} {printed}: the file gives {got}")
            elif spec[0] == "from":
                es = [e for e in v1["entries"] if e["where"] == spec[1] and e["printed"] == printed]
                os_ = [o for o in v1["origins"] if spec[1] in o["where"] and o["printed"] == printed]
                if not es and not os_:
                    raise SystemExit(f"EXTRA {place} {printed}: nothing at {spec[1]} in the preprint's sources")
                for e in es[:1]:
                    e = dict(e)
                    e["where"] = reg.place
                    reg.entries.append(e)
                    if "file" in e:
                        reg.files.add(e["file"])
                for o in os_[:1]:
                    reg.origins.append({"printed": printed, "where": [reg.place], "origin": o["origin"]})

    # a number written plainly takes the preprint's entry, or origin, for that number in the section's own places,
    # else (GLOBAL_TEXT) in any text place of the preprint when every candidate agrees; anything else is reported
    text_places = sorted({e["where"] for e in v1["entries"] if e["where"].startswith("text:")} |
                         {w for o in v1["origins"] for w in o["where"] if w.startswith("text:")})
    for tex in (main_tex, supp_tex):
        for name, body in cp.sections(tex).items():
            where = f"text:{name}"
            have = {e["printed"] for e in reg.entries if e["where"] == where} | \
                   {o["printed"] for o in reg.origins if where in o["where"]} | \
                   {d["printed"] for d in reg.dates if d["where"] == where}
            for kind, tok, ctx in cp.tokens(cp.clean(body)):
                if tok in have:
                    continue
                found = False
                for places, scope in ((CARRY.get(name, []), "own"), (text_places if GLOBAL_TEXT else [], "any")):
                    es = [e for e in v1["entries"] + v1.get("dates", []) if e["where"] in places and e["printed"] == tok]
                    os_ = [o for o in v1["origins"] if o["printed"] == tok and set(o["where"]) & set(places)]
                    if not es and not os_:
                        continue
                    sources = {(e.get("file"), e.get("key"), e.get("derived"), e.get("format")) for e in es} | \
                              {("origin", o["origin"]) for o in os_}
                    small = re.fullmatch(r"-?\d{1,2}", tok) is not None
                    if scope == "any" and (len(sources) > 1 or small):
                        report["unplaced"].append((where, tok, sorted(map(str, sources))[:3], ctx))
                        found = True
                        break
                    if es:
                        e = dict(es[0])
                        e["where"] = where
                        (reg.dates if "format" in e else reg.entries).append(e)
                        if "file" in e:
                            reg.files.add(e["file"])
                        src_desc = e.get("file", "") + " " + str(e.get("key", e.get("derived", "")))
                    else:
                        reg.origins.append({"printed": tok, "where": [where], "origin": os_[0]["origin"]})
                        src_desc = "origin: " + os_[0]["origin"][:80]
                    report["carried"].append((where, tok, scope, (es[0]["where"] if es else os_[0]["where"][0]),
                                              src_desc))
                    if len(sources) > 1:
                        report["several"].append((where, tok, sorted(map(str, sources))[:3], ctx))
                    found = True
                    break
                if not found:
                    report["none"].append((where, tok, ctx))
                have.add(tok)

    # word counts (the main text: Background and Significance to Conclusion, floats left out)
    secs = cp.sections(main_tex)
    names = ["background", "objective", "m_data", "m_model", "m_ei", "m_newtrials", "m_checks", "m_calibration",
             "m_ai", "r_ei", "r_calibration", "r_newtrials", "r_checks", "discussion", "conclusion"]
    count = lambda s: len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'.,%-]*", latex_words(s)))
    words = {"main": sum(count(strip_floats(secs[n])) for n in names),
             "captions": sum(count(" ".join(re.findall(r"\\caption\{(.*?)\}\s*\\label", secs[n], re.S)))
                             for n in names),
             "abstract": count(secs["abstract"].replace("\\section*{Abstract}", "").replace("\\newpage", "")),
             # the statements after the acknowledgments, which JAMIA's limit leaves out
             "statements": count(secs["statements"].split("\\section*{Author contributions}", 1)[-1])}
    words["total"] = words["main"] + words["captions"] + words["statements"]
    n_tables = sum(len(re.findall(r"\\begin\{table\}", secs[n])) for n in names)
    n_figures = sum(len(re.findall(r"\\begin\{figure\}", secs[n])) for n in names)
    for k, v in (("@@WORDS_MAIN@@", f"{words['main']:,}"), ("@@WORDS_CAPTIONS@@", f"{words['captions']:,}"),
                 ("@@WORDS_STATEMENTS@@", f"{words['statements']:,}"), ("@@WORDS_TOTAL@@", f"{words['total']:,}"),
                 ("@@WORDS_TEXTSTAT@@", f"{words['main'] + words['statements']:,}"),
                 ("@@WORDS_ABSTRACT@@", str(words["abstract"])), ("@@N_TABLES@@", str(n_tables)),
                 ("@@N_FIGURES@@", str(n_figures))):
        main_tex = main_tex.replace(k, v)
    (jam / "fiorillo_jamia.tex").write_text(main_tex, encoding="utf-8")
    (jam / "supplement.tex").write_text(supp_tex, encoding="utf-8")
    src = {"plan": "docs/prompt_session11.md, THE JAMIA VERSION and correction 12",
           "source": f"{JAMIA}/fiorillo_jamia.tex and {JAMIA}/supplement.tex, with the tables in {JAMIA}/tables/",
           "writer": "src/eval/jamia_session11.py build",
           "time_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "rules": v1.get("rules"),
           "files": {rel: sha256(root / rel) for rel in sorted(reg.files) if (root / rel).exists()},
           "files_missing": sorted(rel for rel in reg.files if not (root / rel).exists()),
           "entries": reg.entries, "origins": reg.origins, "dates": reg.dates,
           "carried_from_the_preprint": [{"where": w, "printed": t, "scope": s, "from": f, "source": d}
                                         for w, t, s, f, d in report["carried"]]}
    (jam / "figure_sources.json").write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"main_cited": len(main_cited), "supplement_cited": len(supp_cited), "entries": len(reg.entries),
            "origins": len(reg.origins), "dates": len(reg.dates), "carried": len(report["carried"]),
            "words": words, "tables": n_tables, "figures": n_figures, "files_missing": src["files_missing"],
            "table_numbers_without_entry": report["table_numbers_without_entry"],
            "several": report["several"], "unplaced": report["unplaced"], "none": report["none"]}


def strip_floats(text):
    return re.sub(r"\\begin\{(table|figure)\}.*?\\end\{\1\}", " ", text, flags=re.S)


def latex_words(text):
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(r"\\(cite[pt]?|ref|label|input|includegraphics|url|doi)\*?(\[[^\]]*\])?\{[^}]*\}", " ", text)
    text = text.replace("$-$", "-")
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    return re.sub(r"[{}$~\\]", " ", text)



def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["analyses", "build"])
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    if a.command == "build":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        out = build(a.root)
        print(json.dumps(out, indent=1, default=str))
        return 0
    out = analyses(a.root)
    brief = {k: {m: v[m] for m in ("n", "top_label_ece_15", "classwise_ece_15", "kumar_debiased_l2_ce_15_equal_mass",
                                   "plugin_l2_ce_15_equal_mass", "corp_mcb_sum_over_answers")}
             for k, v in out["systems"].items()}
    print(json.dumps({"written": OUT, "systems": brief,
                      "pubmedqa_priors": {k: out["pubmedqa_priors"][k]["test_log_loss"]
                                          for k in ("comparison_prior", "expert_labeled_prior")}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
