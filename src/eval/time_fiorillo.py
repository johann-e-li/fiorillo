"""Fiorillo v0.1's speed on a CPU for session 6's J4 (docs/prompt_session6.md, step 10): seconds per record for the
first 100 test records of each question, one record at a time (batch 1), 4 threads, with v0.1's own temperatures
(models/public_v0/release/calibration.json), on the linked shell's CPU. The model is loaded as
src/eval/run_laya_model.py loads it (the same functions, except that the weights are not first copied to float32 in a
second dictionary, which would not fit in the shell's memory; the loaded values are the same), outside the timing; one
untimed warm-up record comes first.
The calibrated probabilities are checked against v0.1's evaluation predictions (results/public_v0/predictions/
arm_laya_<qid>_test.csv) for the same records. Writes or updates results/jev_head_to_head/timing_fiorillo.json.

Usage (one question per call, because the linked shell ends a command after about three minutes):
    python3 src/eval/time_fiorillo.py --qid pubmedqa_answer
    python3 src/eval/time_fiorillo.py --qid readmit_window
"""
import argparse
import csv
import datetime as dt
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
from laya.agent import _fix_tokenizer_config, _load_tokenizer
from laya.common import build_model
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "train"))
from build_items import build_items, load_questions, read_records  # noqa: E402
from train_laya import probabilities, run  # noqa: E402

MODEL_DIR = ROOT / "models" / "public_v0" / "release"
OUT = ROOT / "results" / "jev_head_to_head" / "timing_fiorillo.json"
N, THREADS = 100, 4


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--qid", required=True, choices=("pubmedqa_answer", "readmit_window"))
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    device = torch.device("cpu")
    config = json.loads((MODEL_DIR / "rl_agent_config.json").read_text(encoding="utf-8"))
    max_len, head_max_len = config["max_len"], config["head_max_len"]
    t_load = time.perf_counter()
    _fix_tokenizer_config(str(MODEL_DIR))
    tokenizer = _load_tokenizer(str(MODEL_DIR / "tokenizer"), config)
    model = build_model(config, encoder_dir=str(MODEL_DIR / "encoder"), pretrained=False)
    # run_laya_model.py converts every tensor to float32 in a new dictionary before loading, which holds a second full copy
    # of the weights and does not fit in the linked shell's 3.9 GB; load_state_dict copies each tensor into the float32
    # parameters itself (the same values), so the file's tensors are passed as they are
    model.load_state_dict(load_file(str(MODEL_DIR / "model.safetensors")), strict=True)
    model.encoder.config.reference_compile = False
    model.to(device).eval()
    load_seconds = time.perf_counter() - t_load
    temperature = {k: float(v) for k, v in json.loads((MODEL_DIR / "calibration.json").read_text(encoding="utf-8"))["temperature"].items()}
    questions = load_questions(ROOT / "src" / "questions" / "public_v0.yaml")
    records = read_records([ROOT / "data" / "processed" / "public" / f"{args.qid}_test.jsonl"])[:N]
    items, _ = build_items(records, questions, tokenizer, max_len, head_max_len)
    if len(items) != N:
        sys.exit(f"{len(items)} items built from {N} records; expected one per record")
    run(model, items[:1], tokenizer.pad_token_id, device, 1, None)  # warm-up, not timed
    seconds, rows = [], []
    for item in items:
        t0 = time.perf_counter()
        rows.extend(run(model, [item], tokenizer.pad_token_id, device, 1, None))
        seconds.append(time.perf_counter() - t0)
    probs = probabilities(rows, temperature)
    ref = {r["id"]: [float(v) for k, v in r.items() if k.startswith("p")]
           for r in csv.DictReader(open(ROOT / "results" / "public_v0" / "predictions" / f"arm_laya_{args.qid}_test.csv", encoding="utf-8"))}
    ids = [row["id"] for row in rows]
    diffs = [abs(float(a) - b) for i, p in zip(ids, probs) for a, b in zip(p, ref[i])]
    q = sorted(seconds)
    entry = {"n_records": N, "batch": 1, "threads": THREADS, "warm_up_records": 1, "load_seconds_not_counted": round(load_seconds, 2),
             "seconds_per_record_median": round(statistics.median(seconds), 4),
             "seconds_per_record_p95": round(q[int(0.95 * (N - 1))], 4), "seconds_per_record_mean": round(statistics.fmean(seconds), 4),
             "seconds_total": round(sum(seconds), 2), "max_abs_difference_from_evaluation_probabilities": round(max(diffs), 6),
             "max_len": max_len, "head_max_len": head_max_len, "time_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    out = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    out.update({"model": "Fiorillo v0.1 (models/public_v0/release, the released files)", "device": "CPU of the linked shell",
                "cpu_count_visible": os.cpu_count(), "platform": platform.platform(), "python": platform.python_version(),
                "torch": torch.__version__, "rule": "docs/prompt_session6.md, J4: the first 100 test records of each question, "
                "batch 1, 4 threads, v0.1's calibration.json; load time and one warm-up record not counted"})
    out.setdefault("questions", {})[args.qid] = entry
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(entry, indent=1))


if __name__ == "__main__":
    main()
