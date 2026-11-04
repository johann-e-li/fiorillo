"""THE ESTIMATES AND THE REPORT (docs/prompt_session11.md; step 9): every figure THE REGISTRATION names for v0.5 on the
new trials, and its claims, H1 then H2.

Subcommands (the linked shell, from the project folder; both refuse to run until settled.csv exists, since nothing on
the new trials is read before the readers' settled answers are committed):
  score    reads the main test's prompts (results/session11/new_trials/prompts.csv), the abstract arm's
           (abstract_arm.csv), the rule's labels (rule_labels.csv), the sample (results/session11/blinded_sample/
           sample.csv), the settled answers (settled.csv) and the release's predictions on the new trials
           (results/session11/predictions/s9_ei_wavg_<input>_evidence_effect_newtrials.csv, <input> in full, title,
           none, abstract and abstractarm); writes results/session11/agreement.json (the readers' agreement and the
           rule's) and results/session11/new_trials.json (every figure, with its interval).
  claims   reads new_trials.json and, when present, acceptance.json's new-trial part; tests H1, then H2 only if H1
           passes, each at the full level (95 percent intervals) in that fixed order (I-68), and writes
           results/session11/claims.json with each claim's estimate, interval and verdict and the reading of every
           descriptive analysis that has one.

The estimators are src/eval/ppi_session11.py's (its docstring gives the PPI mean, the domain as a ratio, macro-F1 from
the cells and the trial bootstrap within strata). Figures against the rule's labels on every prompt use the same
resamples with no correction term (the proxy alone).

How the plan's open points are read here:
- settled.csv holds one row per sampled prompt with the columns prompt_id, johann_answer, stanley_answer and
  settled_answer, each one of the four answers (a curly apostrophe read as a straight one).
- The prior is EI's training-split answer shares, the prior of v0.5's criterion 2 (results/fiorillo_v0_5/
  comparison.json, ei_prior), given to every prompt.
- The title's gain in macro-F1 over no article is read on the PPI estimates against the article (the estimand of THE
  REGISTRATION), with its interval from the same resamples: wholly above zero, "titles give away results"; including
  zero and lying wholly below 0.05, "titles give away little"; otherwise "not settled". The same gain against the rule's
  labels on every prompt is reported beside it, without a reading.
- ECE: 15 equal-width bins (src/eval/metrics.py's ece), against the rule's labels on every prompt, and on the sample
  against the settled answers over the prompts whose settled answer is not "can't tell".
- The abstract arm (I-106) has no strata and no sample: its figures are against the rule's labels on all of its prompts,
  with intervals from 10,000 resamples of its trials (numpy's default_rng(20261004)).
- Agreement: Cohen's kappa between the two readers' first answers over the four answers; the share of prompts whose
  settled answer is "can't tell", and each reader's own share; the rule's agreement with the settled answers, over the
  sampled prompts with a rule label and a settled answer other than "can't tell", by stratum with exact (Clopper-Pearson)
  95 percent intervals and overall as the strata-weighted mean (weights as in ppi_session11.py).
- A verdict of "passes" needs the estimate below zero and the interval's upper end below zero.
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppi_session11 as ppi  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "session11"
NEW = RES / "new_trials"
SAMPLE_DIR = RES / "blinded_sample"
PRED = RES / "predictions"
INPUTS = ("full", "title", "none", "abstract")
PRIOR = (0.30400159267370097, 0.24427632888711925, 0.4517220784391798)
SEED = 20261004
LINE = 1e-12


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def now_utc():
    import datetime as dt
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def answer_index(text):
    a = ppi.canon_answer(text)
    return -1 if a == ppi.CANT_TELL else ppi.ANSWERS.index(a)


def read_probs(path, ids):
    rows = {r["id"]: r for r in read_csv(path)}
    missing = [p for p in ids if p not in rows]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} prompts have no prediction, for example {missing[:3]}")
    return np.array([[float(rows[p]["p0"]), float(rows[p]["p1"]), float(rows[p]["p2"])] for p in ids])


def require_settled(sample_dir):
    path = Path(sample_dir) / "settled.csv"
    if not path.exists():
        raise SystemExit(f"{path} does not exist: nothing on the new trials is read before the settled answers are "
                         "committed (THE BLINDED SAMPLE)")
    return path


# ---------------------------------------------------------------- agreement

def cohen_kappa(a, b, k=4):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    m = np.zeros((k, k))
    for x, y in zip(a, b):
        m[x, y] += 1
    po = np.trace(m) / n
    pe = (m.sum(1) @ m.sum(0)) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def clopper_pearson(k, n, level=0.95):
    from scipy.stats import beta
    if n == 0:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def agreement(sample, settled, rule, weights):
    """agreement.json's figures. sample: [{id, stratum}]; settled: {id: row of settled.csv}; rule: {id: index}."""
    four = list(ppi.ANSWERS) + [ppi.CANT_TELL]
    ja = [four.index(ppi.canon_answer(settled[r["id"]]["johann_answer"])) for r in sample]
    sa = [four.index(ppi.canon_answer(settled[r["id"]]["stanley_answer"])) for r in sample]
    st = [answer_index(settled[r["id"]]["settled_answer"]) for r in sample]
    by = collections.defaultdict(lambda: [0, 0])
    for r, s in zip(sample, st):
        if s < 0 or r["id"] not in rule:
            continue
        by[r["stratum"]][1] += 1
        by[r["stratum"]][0] += int(rule[r["id"]] == s)
    strata = {}
    for h, (k, n) in by.items():
        lo, hi = clopper_pearson(k, n)
        strata[h] = {"agree": k, "n": n, "share": k / n if n else float("nan"), "low": lo, "high": hi}
    w = {h: weights[h] for h in strata}
    overall = sum(w[h] * strata[h]["share"] for h in strata) / sum(w.values()) if strata else float("nan")
    n = len(sample)
    return {"n": n, "kappa_first_answers": cohen_kappa(ja, sa),
            "first_answers_equal": int(sum(x == y for x, y in zip(ja, sa))),
            "cant_tell_share": {"settled": sum(s < 0 for s in st) / n, "johann": sum(x == 3 for x in ja) / n,
                                "stanley": sum(x == 3 for x in sa) / n},
            "rule_agreement": {"by_stratum": strata, "overall_weighted": overall,
                               "weights": {h: weights[h] for h in strata}}}


# ---------------------------------------------------------------- score

def proxy_only(design, f, counts):
    """The strata-weighted mean of f over every prompt (the proxy with no correction), for each row of counts."""
    v, _ = ppi.ppi_mean(design, f, f, counts)
    return v


def rule_figures(design, probs, rule, counts):
    """Figures against the rule's labels on every prompt: log loss, accuracy and macro-F1, each with its resamples."""
    loss = proxy_only(design, ppi.answer_values(probs, rule, "loss"), counts)
    err = proxy_only(design, ppi.answer_values(probs, rule, "error"), counts)
    pred = probs.argmax(1)
    cells = np.zeros((loss.shape[0], 3, 3))
    for a in range(3):
        for b in range(3):
            cells[:, a, b] = proxy_only(design, ((rule == a) & (pred == b)).astype(float), counts)
    return {"loss": loss, "accuracy": 1 - err, "macro_f1": ppi.macro_f1_from_cells(cells)}


def ece15(labels, probs):
    labels, probs = np.asarray(labels), np.asarray(probs)
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0, 1, 16)
    which = np.searchsorted(edges[1:-1], conf, side="left")
    gap = np.bincount(which, conf, 15) - np.bincount(which, correct, 15)
    return float(np.abs(gap).sum() / len(conf)) if len(conf) else float("nan")


def trial_bootstrap(trials, values_fn, resamples=ppi.RESAMPLES, seed=SEED):
    """values_fn(index array) -> float, on the data and on resamples of whole trials (no strata)."""
    names = list(dict.fromkeys(trials))
    pos = collections.defaultdict(list)
    for k, t in enumerate(trials):
        pos[t].append(k)
    rng = np.random.default_rng(seed)
    out = [values_fn(np.arange(len(trials)))]
    for _ in range(resamples):
        pick = rng.integers(0, len(names), len(names))
        out.append(values_fn(np.concatenate([pos[names[j]] for j in pick])))
    return np.array(out)


def score(res=RES, sample_dir=SAMPLE_DIR, pred_dir=PRED, resamples=ppi.RESAMPLES, seed=SEED, comparison=None):
    settled_path = require_settled(sample_dir)
    res, new, pred_dir = Path(res), Path(res) / "new_trials", Path(pred_dir)
    prompts = read_csv(new / "prompts.csv")
    labels = {r["id"]: r for r in read_csv(new / "rule_labels.csv")}
    left_out = [r["id"] for r in prompts if not labels.get(r["id"], {}).get("label")]
    kept = [r for r in prompts if r["id"] not in set(left_out)]
    sample = [r for r in read_csv(Path(sample_dir) / "sample.csv")]
    settled = {r["prompt_id"]: r for r in read_csv(settled_path)}
    missing = [r["id"] for r in sample if r["id"] not in settled]
    if missing:
        raise SystemExit(f"settled.csv lacks {len(missing)} sampled prompts, for example {missing[:3]}")
    ids = [r["id"] for r in kept]
    sampled_kept = [r["id"] for r in sample if r["id"] in set(ids)]
    design = ppi.Design(ids, [r["case"] for r in kept], [r["nct"] for r in kept], sampled_kept)
    counts = design.counts(resamples, seed)
    rule = np.array([ppi.ANSWERS.index(labels[p]["label"]) for p in ids])
    settled_idx = np.array([answer_index(settled[p]["settled_answer"]) if p in settled else -1 for p in ids])
    rule_map = {p: int(rule[k]) for k, p in enumerate(ids)}
    stratum_of = {r["id"]: r["case"] for r in kept}
    agree = agreement([dict(id=r["id"], stratum=stratum_of.get(r["id"], r.get("stratum"))) for r in sample],
                      settled, rule_map, design.weights)
    agree.update({"written_utc": now_utc(), "settled_csv": str(settled_path.relative_to(ROOT))
                  if settled_path.is_relative_to(ROOT) else str(settled_path)})
    write_json(res / "agreement.json", agree)

    probs = {x: read_probs(pred_dir / f"s9_ei_wavg_{x}_evidence_effect_newtrials.csv", ids) for x in INPUTS}
    probs["prior"] = np.tile(np.array(PRIOR), (len(ids), 1))
    article, rulef, notes = {}, {}, {}
    for name, p in probs.items():
        article[name], notes[name] = ppi.system_estimates(design, p, rule, settled_idx, counts)
        rulef[name] = rule_figures(design, p, rule, counts)
    out = {"plan": "docs/prompt_session11.md, THE REGISTRATION and THE ESTIMATES AND THE REPORT",
           "written_utc": now_utc(), "resamples": resamples, "seed": seed,
           "design": {"prompts": len(ids), "trials": len(set(r["nct"] for r in kept)),
                      "left_out_at_step_5": len(left_out), "sampled_with_rule_label": len(sampled_kept),
                      "sampled_reported": int(sum(settled_idx[design.sampled] >= 0)),
                      "strata": {h: {"prompts": int(len(design.rows[h])), "trials": len(design.trials[h]),
                                     "sampled": int(design.sampled[design.rows[h]].sum()), "weight": design.weights[h]}
                                 for h in design.strata}},
           "against_the_article": {}, "against_the_rule": {}, "differences": {}, "ece": {}, "notes": {}}
    for name in probs:
        out["against_the_article"][name] = {m: ppi.interval(article[name][m]) for m in ("loss", "accuracy", "macro_f1")}
        out["against_the_rule"][name] = {m: ppi.interval(rulef[name][m]) for m in ("loss", "accuracy", "macro_f1")}
        out["notes"][name] = notes[name]
    d = out["differences"]
    d["h1_loss_full_minus_prior"] = ppi.interval(article["full"]["loss"] - article["prior"]["loss"])
    d["h2_loss_full_minus_title"] = ppi.interval(article["full"]["loss"] - article["title"]["loss"])
    d["title_gain_macro_f1_over_none"] = ppi.interval(article["title"]["macro_f1"] - article["none"]["macro_f1"])
    d["title_gain_macro_f1_over_none_against_the_rule"] = ppi.interval(rulef["title"]["macro_f1"]
                                                                       - rulef["none"]["macro_f1"])
    full = probs["full"]
    smp = design.sampled & (settled_idx >= 0)
    out["ece"] = {"full_against_the_rule": ece15(rule, full),
                  "full_on_the_sample_against_the_settled_answers": ece15(settled_idx[smp], full[smp]),
                  "bins": 15}
    arm = read_csv(new / "abstract_arm.csv")
    arm_ids = [r["id"] for r in arm if labels.get(r["id"], {}).get("label")]
    if arm_ids:
        pa = read_probs(pred_dir / "s9_ei_wavg_abstractarm_evidence_effect_newtrials.csv", arm_ids)
        la = np.array([ppi.ANSWERS.index(labels[p]["label"]) for p in arm_ids])
        trials = [next(r["nct"] for r in arm if r["id"] == p) for p in arm_ids]
        figs = {}
        for m, fn in (("loss", lambda ix: float(np.mean(ppi.answer_values(pa[ix], la[ix], "loss")))),
                      ("accuracy", lambda ix: float(np.mean(pa[ix].argmax(1) == la[ix]))),
                      ("macro_f1", lambda ix: float(_macro_f1(la[ix], pa[ix].argmax(1))))):
            figs[m] = ppi.interval(trial_bootstrap(trials, fn, resamples, seed))
        out["abstract_arm_against_the_rule"] = dict(figs, prompts=len(arm_ids), trials=len(set(trials)),
                                                    left_out_at_step_5=len(arm) - len(arm_ids))
    if comparison and Path(comparison).exists():
        m = json.loads(Path(comparison).read_text(encoding="utf-8"))["metrics"]["evidence_effect"]["s9_ei_wavg"]
        out["ei_test_split"] = {k: m[k] for k in ("n", "log_loss", "accuracy", "macro_f1", "ece") if k in m}
    lic_p = collections.Counter(r["license"] or "none" for r in kept)
    lic_t = collections.Counter({})
    seen = {}
    for r in kept:
        seen.setdefault(r["nct"], r["license"] or "none")
    lic_t.update(seen.values())
    out["licenses"] = {"prompts": {k: v / len(kept) for k, v in lic_p.items()},
                       "trials": {k: v / len(seen) for k, v in lic_t.items()}}
    write_json(res / "new_trials.json", out)
    return out


def _macro_f1(labels, preds):
    scores = []
    for c in sorted(set(np.asarray(labels).tolist()) | set(np.asarray(preds).tolist())):
        tp = np.sum((preds == c) & (labels == c))
        fp = np.sum((preds == c) & (labels != c))
        fn = np.sum((preds != c) & (labels == c))
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores)) if scores else float("nan")


# ---------------------------------------------------------------- claims

def title_reading(iv):
    lo, hi = iv["low"], iv["high"]
    if lo > LINE:
        return "titles give away results"
    if lo <= LINE and hi >= -LINE and hi < 0.05 - LINE:
        return "titles give away little"
    return "not settled"


def claims(new_trials_json, acceptance_json=None):
    n = json.loads(Path(new_trials_json).read_text(encoding="utf-8"))
    d = n["differences"]
    h1 = d["h1_loss_full_minus_prior"]
    h1_pass = h1["estimate"] < 0 and ppi.wholly_below_zero(h1)
    out = {"plan": "docs/prompt_session11.md, THE REGISTRATION", "written_utc": now_utc(),
           "H1": dict(h1, claim="v0.5's log loss on the new trials, against the article, is below the prior's",
                      verdict="passes" if h1_pass else "fails")}
    if h1_pass:
        h2 = d["h2_loss_full_minus_title"]
        h2_pass = h2["estimate"] < 0 and ppi.wholly_below_zero(h2)
        out["H2"] = dict(h2, claim="v0.5's log loss with the article is below its log loss with the title alone",
                         verdict="passes" if h2_pass else "fails")
    else:
        out["H2"] = {"verdict": "not tested: H1 failed, and the claims are tested in order, stopping at the first failure"}
    out["readings"] = {"title_gain_macro_f1_over_none": dict(d["title_gain_macro_f1_over_none"],
                                                             reading=title_reading(d["title_gain_macro_f1_over_none"]))}
    if acceptance_json and Path(acceptance_json).exists():
        acc = json.loads(Path(acceptance_json).read_text(encoding="utf-8"))
        part = acc.get("new_trials") or acc.get("newtrials")
        if part is not None:
            out["readings"]["i111_on_the_new_trials"] = part.get("i111", part)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["score", "claims"])
    ap.add_argument("--results", default=str(RES))
    ap.add_argument("--sample-dir", default=str(SAMPLE_DIR))
    ap.add_argument("--predictions", default=str(PRED))
    ap.add_argument("--resamples", type=int, default=ppi.RESAMPLES)
    ap.add_argument("--comparison", default=str(ROOT / "results/fiorillo_v0_5/comparison.json"))
    a = ap.parse_args(argv)
    if a.command == "score":
        score(a.results, a.sample_dir, a.predictions, a.resamples, SEED, a.comparison)
        print(f"written {Path(a.results) / 'agreement.json'} and {Path(a.results) / 'new_trials.json'}")
    else:
        require_settled(a.sample_dir)
        out = claims(Path(a.results) / "new_trials.json", Path(a.results) / "acceptance.json")
        write_json(Path(a.results) / "claims.json", out)
        print(f"written {Path(a.results) / 'claims.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
