"""Session 6's comparisons (docs/prompt_session6.md, COMPARISONS): Jev against v0.1, the v0.2 candidate, the prior,
LightGBM and Laya zero-shot on session 4's test split, with session 4's metrics (src/eval/metrics.py), resamples and
seed, and the reading functions of src/eval/compare.py, which is not changed. Every number has a 95 percent interval
from 1,000 bootstrap resamples of test rows (seed 20260927, percentile method); a difference "system minus reference"
uses the same resamples for both (paired). Decision weights for macro_f1_tuned are fitted on each system's validation
predictions, as in session 4's correction 3.

- J1: v0.1 (arm_laya) minus jev, every metric on every evaluation; sensitivity: minus jev-raw and minus jev_base.
- J2: the v0.2 candidate (named in results/fiorillo_v0_2/release_candidate.json) minus jev, every metric on every
  evaluation; the same sensitivity; NOT BUILT if there is no candidate.
- J3: jev minus the prior on log loss (every evaluation); jev minus lightgbm on readmit_window (AUROC within 30 days,
  log loss, ECE); jev minus laya_zeroshot, every metric on every evaluation.
- J4 (descriptive): Jev's requests, billed input tokens, dollars and latency per request (median and 95th percentile)
  per question, from the calls files and cost.json; v0.1's seconds per record on a CPU from timing_fiorillo.json.
- Subgroups: session 4's readmission subgroup calibration for jev.
Writes results/jev_head_to_head/comparison.csv and comparison.json.

Usage: python src/eval/compare_jev.py [--records-dir DIR] [--v0-predictions DIR] [--s5-predictions DIR]
       [--release-candidate FILE] [--jev-dir DIR] [--out-dir DIR]
"""
import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as C  # noqa: E402
import metrics as M  # noqa: E402

ROOT = C.ROOT
S4_SYSTEMS = ("arm_laya", "arm_laya-raw", "laya_zeroshot", "laya_zeroshot-raw", "prior", "lightgbm")
JEV_SYSTEMS = ("jev", "jev-raw", "jev_base", "jev_base-raw")
CONTAMINATION = ("Known contamination: Jev's training data are not published; PubMedQA (2019) and the UCI data (2014) are public "
                 "and may be in them, which would favor Jev; Laya's and ModernBERT's pretraining text may include PubMed pages; "
                 "the notes of sessions 4 and 5 stand.")


def percentile(values, q):
    return float(np.percentile(np.array(values, dtype=float), q)) if values else None


def j4(jev_dir):
    """Jev's cost and latency per question from the calls files and cost.json, and v0.1's CPU timing if it was measured."""
    out = {"note": "descriptive: Jev timed on the Mac with the network included, v0.1 on the linked shell's CPU; different "
                   "machines, not compared statistically", "jev": {}, "fiorillo_v0_1": None}
    calls = Path(jev_dir) / "calls"
    for qid in ("pubmedqa_answer", "readmit_window"):
        latency, requests, tokens = [], 0, 0
        for path in sorted(calls.glob(f"*_{qid}*.csv")):
            for row in csv.DictReader(path.open(encoding="utf-8")):
                requests += 1
                tokens += int(row["input_tokens"] or 0)
                if row["latency_ms"]:
                    latency.append(float(row["latency_ms"]))
        out["jev"][qid] = {"requests": requests, "input_tokens": tokens,
                           "dollars": round(tokens * 0.042 / 1_000_000, 6),
                           "latency_ms_median": percentile(latency, 50), "latency_ms_p95": percentile(latency, 95)}
    cost = Path(jev_dir) / "cost.json"
    if cost.exists():
        out["jev_total"] = json.loads(cost.read_text(encoding="utf-8")).get("total")
    timing = Path(jev_dir) / "timing_fiorillo.json"
    out["fiorillo_v0_1"] = json.loads(timing.read_text(encoding="utf-8")) if timing.exists() else "NOT BUILT (no timing_fiorillo.json)"
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--records-dir", type=Path, default=ROOT / "data" / "processed" / "public")
    parser.add_argument("--v0-predictions", type=Path, default=ROOT / "results" / "public_v0" / "predictions")
    parser.add_argument("--s5-predictions", type=Path, default=ROOT / "results" / "fiorillo_v0_2" / "predictions")
    parser.add_argument("--release-candidate", type=Path, default=ROOT / "results" / "fiorillo_v0_2" / "release_candidate.json")
    parser.add_argument("--jev-dir", type=Path, default=ROOT / "results" / "jev_head_to_head")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "jev_head_to_head")
    args = parser.parse_args(argv)

    where = {s: args.v0_predictions for s in S4_SYSTEMS}
    where.update({s: args.jev_dir / "predictions" for s in JEV_SYSTEMS})
    candidate = None
    if args.release_candidate.exists():
        candidate = json.loads(args.release_candidate.read_text(encoding="utf-8"))["system"]
        where[candidate] = where[candidate + "-raw"] = args.s5_predictions

    data, missing = {}, []
    for ev in C.EVALUATIONS:
        rows = C.reference_rows(args.records_dir, ev)
        entry = {"ids": [r["id"] for r in rows], "labels": np.array([r["label"] for r in rows]),
                 "groups": [r.get("group", {}) for r in rows], "probs": {}, "weights": {}}
        for system, directory in where.items():
            if not C.applies(system, ev):
                continue
            path = C.prediction_path(directory, system, ev)
            if path.exists():
                entry["probs"][system] = C.load(path, system, ev, entry["ids"], entry["labels"])
            else:
                missing.append(f"{system} on {ev} ({path})")
        data[ev] = entry

    ev = "readmit_window"
    val_rows = C.reference_rows(args.records_dir, ev, "validation")
    val_ids, val_labels = [r["id"] for r in val_rows], np.array([r["label"] for r in val_rows])
    fitted = {}
    for system in data[ev]["probs"]:
        path = C.prediction_path(where[system], system, ev, "validation")
        if not path.exists():
            missing.append(f"{system} validation on {ev} ({path}); macro_f1_tuned not computed")
            continue
        weights, val_f1 = M.decision_weights(val_labels, C.load(path, system, ev, val_ids, val_labels))
        data[ev]["weights"][system] = weights
        fitted[system] = {"weights": [C.num(w) for w in weights], "validation_macro_f1": C.num(val_f1)}

    out = {"created": date.today().isoformat(), "source": "src/eval/compare_jev.py (docs/prompt_session6.md, COMPARISONS)",
           "settings": {"split": "test", "resamples": C.RESAMPLES, "seed": C.SEED, "interval": "95 percent, percentile, paired",
                        "ece_bins": 15, "subgroup_min_rows": C.MIN_GROUP_ROWS,
                        "framing": "a difference whose interval includes zero is reported as no difference detected, never as equivalence"},
           "contamination": CONTAMINATION, "candidate_v0_2": candidate,
           "systems": {e: list(data[e]["probs"]) for e in C.EVALUATIONS}, "missing_predictions": missing,
           "decision_weights_readmit_window": fitted, "metrics": {}, "comparisons": [], "subgroups": [], "not_built": []}
    table = []
    for ev in C.EVALUATIONS:
        names, labels = C.metric_names(ev), data[ev]["labels"]
        out["metrics"][ev] = {}
        for system, probs in data[ev]["probs"].items():
            w = data[ev]["weights"].get(system)
            est, low, high = M.bootstrap(lambda idx: C.scores(names, labels[idx], probs[idx], w), len(labels), C.RESAMPLES, C.SEED)
            out["metrics"][ev][system] = {"n": len(labels), **{m: C.interval(est[j], low[j], high[j]) for j, m in enumerate(names)}}
            for j, m in enumerate(names):
                table.append({"section": "metrics", "evaluation": ev, "system": system, "metric": m, "estimate": est[j],
                              "low": low[j], "high": high[j], "n": len(labels)})
        print(f"metrics done: {ev} ({len(data[ev]['probs'])} systems)", flush=True)

    def point(ev, system, metric):
        return out["metrics"][ev][system][metric]["estimate"]

    def compare(section, ev, system, reference, names, note=""):
        entry = data[ev]
        if system not in entry["probs"] or reference not in entry["probs"]:
            out["not_built"].append(f"{section}: {system} minus {reference} on {ev} (predictions missing)")
            return
        labels, a, b = entry["labels"], entry["probs"][system], entry["probs"][reference]
        wa, wb = entry["weights"].get(system), entry["weights"].get(reference)
        est, low, high = M.bootstrap(lambda idx: C.scores(names, labels[idx], a[idx], wa) - C.scores(names, labels[idx], b[idx], wb),
                                     len(labels), C.RESAMPLES, C.SEED)
        for j, m in enumerate(names):
            record = {"section": section, "evaluation": ev, "system": system, "reference": reference, "metric": m,
                      "difference": C.interval(est[j], low[j], high[j]), "n": len(labels),
                      "system_estimate": point(ev, system, m), "reference_estimate": point(ev, reference, m), "note": note}
            out["comparisons"].append(record)
            table.append({"section": section, "evaluation": ev, "system": system, "reference": reference, "metric": m,
                          "estimate": est[j], "low": low[j], "high": high[j], "n": len(labels),
                          "system_estimate": record["system_estimate"], "reference_estimate": record["reference_estimate"], "note": note})

    references = (("jev", "primary"), ("jev-raw", "sensitivity: Jev without its temperature"),
                  ("jev_base", "sensitivity: Jev on the question bank's wording"))
    for ev in C.EVALUATIONS:
        for ref, note in references:
            if ref != "jev" and ref not in data[ev]["probs"]:
                continue
            compare("J1", ev, "arm_laya", ref, C.metric_names(ev), note)
            if candidate:
                compare("J2", ev, candidate, ref, C.metric_names(ev), note)
    if not candidate:
        out["not_built"].append("J2: session 5 produced no release candidate (results/fiorillo_v0_2/release_candidate.json)")
    for ev in C.EVALUATIONS:
        compare("J3", ev, "jev", "prior", ("log_loss",), "prior renormalized over yes and no" if ev == "pubmedqa_yes_no" else "")
        compare("J3", ev, "jev", "laya_zeroshot", C.metric_names(ev), "the two typed-decision models not trained on these questions")
    compare("J3", "readmit_window", "jev", "lightgbm", C.C4_METRICS)
    print("comparisons done", flush=True)

    ev = "readmit_window"
    labels, groups = data[ev]["labels"], data[ev]["groups"]
    if "jev" in data[ev]["probs"]:
        for field in C.SUBGROUP_FIELDS:
            values = [g.get(field, "not recorded") for g in groups]
            for value in sorted(set(values)):
                rows = np.array([i for i, v in enumerate(values) if v == value])
                if len(rows) < C.MIN_GROUP_ROWS:
                    continue
                y, p = labels[rows], data[ev]["probs"]["jev"][rows]
                est, low, high = M.bootstrap(lambda idx: C.scores(C.SUBGROUP_METRICS, y[idx], p[idx]), len(rows), C.RESAMPLES, C.SEED)
                out["subgroups"].append({"field": field, "group": value, "system": "jev", "n": len(rows),
                                         **{m: C.interval(est[j], low[j], high[j]) for j, m in enumerate(C.SUBGROUP_METRICS)}})
                for j, m in enumerate(C.SUBGROUP_METRICS):
                    table.append({"section": "subgroup", "evaluation": ev, "system": "jev", "group": f"{field}={value}",
                                  "metric": m, "estimate": est[j], "low": low[j], "high": high[j], "n": len(rows)})

    out["j4"] = j4(args.jev_dir)
    table.append({"section": "J4", "metric": "descriptive", "note": json.dumps(out["j4"])})
    table.append({"section": "note", "metric": "contamination", "note": CONTAMINATION})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "comparison.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    with open(args.out_dir / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=C.CSV_COLUMNS)
        w.writeheader()
        for r in table:
            w.writerow({c: C.fmt(r.get(c)) for c in C.CSV_COLUMNS})
    print(f"wrote {args.out_dir / 'comparison.json'} and comparison.csv; not built: {out['not_built'] or 'none'}")
    return out


if __name__ == "__main__":
    main()
