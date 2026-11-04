"""Tests for session 6's comparison script (src/eval/compare_jev.py; docs/prompt_session6.md, step 4): on made-up
predictions, the paired log-loss difference equals the value computed by hand, its sign follows "system minus
reference", and J2 is recorded as not built when session 5 has no candidate."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "eval"))
import compare  # noqa: E402
import compare_jev  # noqa: E402


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def write_preds(path, ids, labels, on_true):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "p0", "p1", "p2"])
        for i, y in zip(ids, labels):
            p = [(1 - on_true) / 2] * 3
            p[y] = on_true
            w.writerow([i, y] + [f"{v:.6f}" for v in p])


def test_j1_difference_by_hand_and_direction(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "RESAMPLES", 100)
    rec, v0, jev = tmp_path / "records", tmp_path / "v0", tmp_path / "jev"
    labels = [0, 1, 2, 0, 1, 0, 0, 1, 2, 0]
    for qid in ("pubmedqa_answer", "readmit_window"):
        ids = [f"{qid}-{i}" for i in range(10)]
        write_jsonl(rec / f"{qid}_test.jsonl", [{"id": i, "label": y} for i, y in zip(ids, labels)])
        write_preds(jev / "predictions" / f"jev_{qid}_test.csv", ids, labels, 0.6)
        write_preds(v0 / f"arm_laya_{qid}_test.csv", ids, labels, 0.8)
    vids = [f"v-{i}" for i in range(10)]
    write_jsonl(rec / "readmit_window_validation.jsonl", [{"id": i, "label": y} for i, y in zip(vids, labels)])
    out = compare_jev.main(["--records-dir", str(rec), "--v0-predictions", str(v0), "--s5-predictions", str(tmp_path / "none"),
                            "--release-candidate", str(tmp_path / "none.json"), "--jev-dir", str(jev),
                            "--out-dir", str(tmp_path / "out")])
    c = next(c for c in out["comparisons"] if (c["section"], c["evaluation"], c["reference"], c["metric"])
             == ("J1", "pubmedqa_answer", "jev", "log_loss"))
    by_hand = -math.log(0.8) - (-math.log(0.6))  # arm_laya minus jev
    assert c["system"] == "arm_laya" and abs(c["difference"]["estimate"] - by_hand) < 1e-6
    assert c["difference"]["estimate"] < 0  # v0.1's lower log loss gives a negative difference
    assert any(n.startswith("J2") for n in out["not_built"])
    assert (tmp_path / "out" / "comparison.json").exists() and (tmp_path / "out" / "comparison.csv").exists()
