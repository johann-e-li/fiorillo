"""Session 11's contamination checks on Evidence Inference 2.0 (docs/prompt_session11.md: THE CHECKS ON EI AND PUBMEDQA,
I-45, I-108 and I-70; THE REGISTRATION registers I-45's test-split part and I-70's readings; rows I-45, I-70 and I-108 of
docs/ideas_register.md). Descriptive; they change nothing in v0.5.

Subcommands (from the project folder; "--help" on each part lists its paths):
  link fetch         (cloud workspace, network) PubMed's metadata for every article of EI's three splits: NCBI's
                     E-utilities, esummary on PMC for each PMCID's PMID, then esummary on PubMed for its authors and
                     dates; data/processed/session11/contamination/ei_meta.json, saved after every batch and resumed.
                     A split file missing from data/raw/ is read from EI's repository at session 8's fixed commit.
  link score         (the linked shell, offline) I-45: the articles linked across the training, validation and test
                     splits by registration number, then by first author, sample size and year together; v0.5's test
                     macro-F1 and log loss with and without the prompts whose trial also appears in training, with
                     intervals from article resamples. Reads EI's texts (progress in link_progress.json, resumed under
                     --max-seconds) and ei_meta.json; writes results/session11/contamination.json, key "link".
  sets download      (cloud workspace, network) I-108: for each public set (SETS), Hugging Face's API: the repository's
                     creation time and commits, its file list, and its data files, downloaded into
                     data/processed/session11/contamination/sets/<name>/ with manifest.json (parquet converted to JSON
                     Lines); resumed when run again.
  sets match         (offline) I-108: whether each set holds EI's test prompts with their labels, matched by PMCID and the
                     prompt's three texts; the test prompts found in none, and v0.5's test figures on them apart;
                     contamination.json, key "sets" (progress in sets_match_progress.json, resumed under --max-seconds).
  order shards       (the linked shell) I-70: data/processed/session11/order/shards.json from EI's test annotations.
  order likelihoods  (the pod, GPU) I-70: each shard's log likelihood under Qwen3-4B-Base at its pinned revision, in
                     bfloat16, in the released order and in each permutation: results/session11/pod/order_likelihoods.json,
                     written after every shard and resumed when run again. torch and transformers are imported only here.
  order test         (the linked shell) I-70: the one-sided t-test of the shards' differences at 0.05 and the registered
                     reading; contamination.json, key "order".
results/session11/contamination.json holds the three checks under the keys link, sets and order; each part that writes
there replaces only its own key and keeps the others.

How the plan's open points are read here (I-45, link):
- The articles are every PMCID listed in EI's three split files (data/raw/evidence_inference/annotations/splits/), each in
  the split its file names; an article's text is EI's own (txt_files/PMC<id>.txt). "Training" is EI's training split as
  its file lists it, whether or not v0.5's clean training records kept the article.
- Registration numbers are matched anywhere in the article's text, case ignored (NTR in capitals only, since the three
  letters also begin ordinary abbreviations), by the patterns in REGISTRIES:
  ClinicalTrials.gov (NCT and 8 digits), ISRCTN (8 digits), and the other registries' numbers: ANZCTR (ACTRN and 14
  digits), ChiCTR, EudraCT (yyyy-nnnnnn-nn), CTRI (CTRI/yyyy/nnn/nnnnnn), DRKS (8 digits), the Netherlands' NTR (1 to 4
  digits), UMIN (9 digits), JapicCTI (6 digits), jRCT, Iran's IRCT, Korea's KCT (7 digits), PACTR (15 digits), SLCTR
  (SLCTR/yyyy/nnn), Thailand's TCTR (11 digits), Brazil's ReBEC (RBR-xxxxxx), the WHO's universal trial number
  (U1111-nnnn-nnnn) and HKCTR or HKUCTR. A number between a prefix and its digits may be separated by one space or hyphen.
  Each number is kept in a canonical form (upper case, separators removed); two articles share a registration when their
  canonical forms meet. Where each was found (the title and abstract, or the body) is recorded, not used.
- First author: the first author of type Author in PubMed's summary (esummary on PubMed, for the PMID that PMC's summary
  gives for the PMCID), else PubMed's sortfirstauthor; compared as the surname: accents removed, PubMed's trailing
  initials dropped, lower case, letters and spaces only.
- Year: the earlier of the years of PubMed's electronic and print dates (as DECISIONS 3 dates an article).
- Sample size (open point the brief names): read from the abstract, which is EI's text before its first line that begins
  with "BODY.", less the title block (the "TITLE:" line, or the line after it when the label stands alone, up to the first
  blank line or the first line that begins with ABSTRACT or BODY). The size is the largest whole number written in digits
  (thousands commas allowed; not part of a decimal) that is directly followed, with at most two other words between, by a
  word for people (PEOPLE: patients, participants, subjects, individuals, persons, people, adults, children, adolescents,
  infants, neonates, newborns, babies, women, men, mothers, volunteers, smokers, students, workers, employees, athletes,
  couples, families, households, residents, in the singular or plural), or that follows "n =" (case ignored); the words
  between may not be per, percent, of, in, and, or, to or with; a number directly after "per" is a rate ("per 100,000
  people") and is skipped; four-digit numbers from 1900 to 2099 written without a comma are read as years and skipped.
  An article without such a number has no size and cannot be linked by the second criterion.
- The second criterion links two articles when their first author, size and year are all present and equal.
- "The prompts whose trial also appears in training": a test prompt whose article is linked directly, by either criterion,
  to a training article. Links are not chained through other articles, so that one trial whose number several articles
  cite does not join unrelated reports. The output lists the links between articles of different splits.
- The figures: v0.5's evaluated test predictions (results/fiorillo_v0_5/predictions/s9_ei_wavg_evidence_effect_test.csv)
  on all 1,218 test prompts and on those whose article is not linked to a training article; macro-F1 and log loss as
  src/eval/metrics.py defines them; 95 percent percentile intervals from 1,000 resamples of the set's own articles drawn as
  compare_session8.cluster_bootstrap draws them, with numpy's default_rng(20261004).

How the plan's open points are read here (I-108, sets):
- The sets' Hugging Face repositories (SETS): allenai/SciRIFF (SciRIFF's EI task), bigbio/evidence_inference (the BigBio
  loader), aialt/MedINST (the repository the MedINST paper, arXiv 2410.13458, names, as recalled here; the download
  records whether the API knows it) and araag2/Evidence_Inference_v2.
- "First posted": the earlier of the repository's createdAt in Hugging Face's API and the date of its earliest commit;
  compared with 28 April 2025 as a date: before it, or on or after it.
- Files: the repository's data files at its current revision (parquet, json, jsonl, ndjson, csv and tsv, each possibly
  gzip-compressed, and zip archives); when some have the set's filter in their path (case ignored: "evidence" for
  SciRIFF and MedINST), only those; when the repository holds none, the parquet files Hugging Face converted for it
  (/api/datasets/<repo>/parquet). A loading script's URLs are recorded. Gated, private or missing repositories are
  recorded as such and not read (no token is used). The download stops at MAX_BYTES and records what it left. A set
  from which no data file could be read (a loading script alone, for instance) is reported as not determined, with the
  addresses its script names, and is not among the sets that decide "found in none".
- Matching: a record's text is every string and number in it (nested values included), normalized as session 8's
  contamination check normalized text (lower case; every run of characters other than a to z and 0 to 9 one space). A
  test prompt is held by a record when its three texts, normalized the same way, each appear in the record's text as
  whole words, and the record carries either no PMCID of an EI article or the prompt's own; it is held "with its label"
  when the same record's text also holds the prompt's answer phrase ("significantly increased", "significantly
  decreased" or "no significant difference"). A record's PMCIDs: "PMC<digits>" anywhere in it, and runs of 5 to 8 digits
  in fields named id or ending in _id, or whose name contains pmc or docid, kept when they are PMCIDs of EI's articles. A
  set that writes its labels in another form counts as holding the prompts without their labels.
- "Found in none": held with its label by none of the sets that were read; the figures on them are those of link.

How the plan's open points are read here (I-70, order). Oren et al. 2023 ("Proving test set contamination in black box
language models", the sharded likelihood comparison test), as relied on here: a dataset whose examples are exchangeable
gives, under a model that never saw it, the same expected log likelihood to its released order and to any permutation;
a model that saw the file can prefer the released order. The test splits the released order into contiguous shards,
scores each shard's examples joined in the released order and in random permutations of them, takes each shard's
released-order log likelihood minus the mean over its permutations, and tests across shards, with a one-sided
one-sample t-test, whether the mean difference exceeds 0. The plan fixes the shards (30, of whole articles) and the
permutations (50 a shard, of whole articles).
- The rows: the test split's rows are those whose PMCID test_article_ids.txt lists; a prompt's row is its first row in
  the file's order (the records found as Python's csv module finds them, so a line break inside quotes stays inside its
  record). A row's text is the file's own record with two fields left out, by correction 9 of the plan: the file's
  running row number (its first column, which has no name) and the PromptID. Both number the rows and increase in the
  released order, so any model would find that order likelier whether or not it saw the file, which breaks the
  exchangeability the test rests on. The other fields are kept as released, written back with the csv module's minimal
  quoting (a field is quoted only when it holds a comma, a quote or a line break, as the file quotes them) and the
  record's own line ending; a last record without a line break gets one, and shards.json says so. The header is in no
  shard.
- Articles in the order of their first row; an article's rows in the file's order (rows of one article that are not
  adjacent in the file are brought together). An article's text is its rows' texts joined; a shard's text, its articles'
  texts joined in the order being scored.
- 30 shards: numpy's array_split of the articles, in order, into 30 contiguous groups (the first ones one article larger
  when the count does not divide).
- Permutations: one random.Random(20261004) for all shards, in shard order; each is rng.shuffle of the shard's article
  positions; a draw equal to the released order or to an earlier draw of the same shard is drawn again.
- The likelihood of a text: the sum of the log probabilities of all its tokens (Qwen3-4B-Base's tokenizer, no special
  tokens), each given the tokens before it, after one start token (the tokenizer's BOS token when it has one, else its
  EOS token, "<|endoftext|>", which separates documents in Qwen's pretraining), so that the first token is scored too;
  bfloat16 weights, the log softmax in float32. A text longer than the model's maximum length stops the stage with NOT
  BUILT and the reason.
- The test: scipy's ttest_1samp of the 30 differences against 0 with alternative "greater"; significant when p < 0.05.

Usage: python3 src/eval/contamination_session11.py link fetch | link score [--max-seconds 150]
       python3 src/eval/contamination_session11.py sets download | sets match [--max-seconds 150]
       python3 src/eval/contamination_session11.py order shards | order test
       python3 src/eval/contamination_session11.py order likelihoods --base Qwen/Qwen3-4B-Base (on the pod)
"""
import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import random
import re
import shutil
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]

SEED = 20261004
RESAMPLES = 1000
EPS = 1e-12
SPLITS = ("train", "validation", "test")
ANSWERS = ("significantly increased", "significantly decreased", "no significant difference")
PLAN = "docs/prompt_session11.md, THE CHECKS ON EI AND PUBMEDQA (I-45, I-108, I-70)"
RAW = ROOT / "data" / "raw" / "evidence_inference"
CONT = ROOT / "data" / "processed" / "session11" / "contamination"
META = CONT / "ei_meta.json"
LINK_PROGRESS = CONT / "link_progress.json"
SETS_DIR = CONT / "sets"
SETS_PROGRESS = CONT / "sets_match_progress.json"
SHARDS = ROOT / "data" / "processed" / "session11" / "order" / "shards.json"
LIKELIHOODS = ROOT / "results" / "session11" / "pod" / "order_likelihoods.json"
OUT = ROOT / "results" / "session11" / "contamination.json"
TEST_RECORDS = ROOT / "data" / "processed" / "session8" / "evidence_effect_test.jsonl"
TEST_PRED = ROOT / "results" / "fiorillo_v0_5" / "predictions" / "s9_ei_wavg_evidence_effect_test.csv"
EI_COMMIT = "a661e8c14f973398380c8865cf2f27a535aaaf6d"  # session 8's fixed commit (src/tasks/evidence_inference.py)
EI_RAW_URL = f"https://raw.githubusercontent.com/jayded/evidence-inference/{EI_COMMIT}/"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
HF = "https://huggingface.co"
BASE_RELEASE = dt.date(2025, 4, 28)
QWEN_BASE = "Qwen/Qwen3-4B-Base"
QWEN_BASE_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
N_SHARDS, N_PERMUTATIONS = 30, 50
ALPHA = 0.05
SLEEP = 0.4  # seconds between NCBI requests (three a second without a key)
MAX_BYTES = 5 * 1024 ** 3
UA = {"User-Agent": "fiorillo-session11/1.0 (ed-decision-model)"}
ORDER_SIGNIFICANT = ("the base model's likelihood prefers the released order of EI's test annotations, a sign it saw "
                     "that file")
ORDER_NOT = "no sign of the file; exposure in other forms is not ruled out"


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


def write_json(path, data, indent=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=indent, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def update_out(out, key, value):
    """contamination.json with `key` replaced and every other key kept."""
    data = load_json(out, {}) or {}
    data["plan"] = PLAN
    data[key] = value
    return write_json(out, data)


def need(path, what=""):
    if not Path(path).exists():
        raise SystemExit(f"{rel(path)} does not exist{': ' + what if what else ''}")
    return Path(path)


def file_entry(path):
    return {"file": rel(path), "sha256": sha256_file(path)}


# ---------------------------------------------------------------- network (the cloud workspace only; mocked in tests)

def http_get(url, data=None, tries=5, passthrough=(401, 403, 404)):
    """(status, headers, body bytes) of a GET, or of a POST when data is given. Network errors and other HTTP errors are
    retried; the statuses in passthrough are returned at once."""
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.status, dict(r.headers.items()), r.read()
        except urllib.error.HTTPError as e:
            if e.code in passthrough:
                return e.code, dict((e.headers or {}).items()), b""
            last = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = repr(e)
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed after {tries} tries ({last}): {url[:200]}")


def http_download(url, dest, tries=5):
    """Stream url into dest (through dest.part): (status, bytes, SHA-256); 401, 403 and 404 give (status, 0, None)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            h, n = hashlib.sha256(), 0
            with urllib.request.urlopen(req, timeout=600) as r, open(part, "wb") as f:
                for block in iter(lambda: r.read(1 << 20), b""):
                    f.write(block)
                    h.update(block)
                    n += len(block)
            part.replace(dest)
            return 200, n, h.hexdigest()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                return e.code, 0, None
            last = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = repr(e)
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed after {tries} tries ({last}): {url[:200]}")


# ---------------------------------------------------------------- metrics (src/eval/metrics.py's definitions)

def log_loss(labels, probs):
    probs = np.asarray(probs, dtype=float)
    return float(np.mean(-np.log(np.clip(probs[np.arange(len(labels)), labels], EPS, None))))


def macro_f1(labels, probs):
    labels, preds = np.asarray(labels), np.asarray(probs).argmax(1)
    scores = []
    for c in sorted(set(labels.tolist()) | set(preds.tolist())):
        tp = np.sum((preds == c) & (labels == c))
        fp = np.sum((preds == c) & (labels != c))
        fn = np.sum((preds != c) & (labels == c))
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def article_rows(clusters):
    articles = sorted(set(clusters))
    rows = {a: [] for a in articles}
    for i, c in enumerate(clusters):
        rows[c].append(i)
    return [np.array(rows[a], dtype=np.int64) for a in articles]


def cluster_bootstrap(stat, clusters, resamples=RESAMPLES, seed=SEED):
    """compare_session8.cluster_bootstrap's draws (articles sorted by PMCID as text, integers(0, m, m), every row of a
    drawn article kept) with this session's seed: (estimate, low, high) of 95 percent percentile intervals."""
    rows_of = article_rows(clusters)
    first = np.atleast_1d(np.asarray(stat(np.arange(len(clusters))), dtype=float))
    rng = np.random.default_rng(seed)
    m = len(rows_of)
    values = np.array([np.atleast_1d(np.asarray(stat(np.concatenate([rows_of[j] for j in rng.integers(0, m, m)])), dtype=float))
                       for _ in range(resamples)]).reshape(resamples, len(first))
    low, high = np.full(len(first), np.nan), np.full(len(first), np.nan)
    for j in range(len(first)):
        v = values[:, j][np.isfinite(values[:, j])]
        if len(v):
            low[j], high[j] = np.percentile(v, [2.5, 97.5])
    return first, low, high


def figures(labels, probs, clusters, resamples=RESAMPLES, seed=SEED):
    """v0.5's macro-F1 and log loss on these prompts, each with its interval from resamples of their articles."""
    labels, probs = np.asarray(labels), np.asarray(probs, dtype=float)
    if len(labels) == 0:
        return {"prompts": 0, "articles": 0, "macro_f1": None, "log_loss": None}
    est, low, high = cluster_bootstrap(lambda r: [macro_f1(labels[r], probs[r]), log_loss(labels[r], probs[r])],
                                       clusters, resamples, seed)
    return {"prompts": int(len(labels)), "articles": len(set(clusters)),
            "macro_f1": {"estimate": num(est[0]), "low": num(low[0]), "high": num(high[0])},
            "log_loss": {"estimate": num(est[1]), "low": num(low[1]), "high": num(high[1])},
            "resamples": resamples, "seed": seed}


def read_test(records=TEST_RECORDS, predictions=TEST_PRED):
    """EI's test prompts (session 8's records) with v0.5's evaluated test probabilities in the records' order."""
    rows = [json.loads(line) for line in open(need(records), encoding="utf-8") if line.strip()]
    ids = [r["id"] for r in rows]
    labels = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    with open(need(predictions), encoding="utf-8", newline="") as f:
        pred = list(csv.DictReader(f))
    pos = {r["id"]: r for r in pred}
    missing = [i for i in ids if i not in pos]
    if missing or len(pos) != len(ids):
        raise SystemExit(f"{Path(predictions).name}: {len(pos)} rows for {len(ids)} prompts, {len(missing)} missing")
    if any(int(pos[i]["label"]) != int(y) for i, y in zip(ids, labels)):
        raise SystemExit(f"{Path(predictions).name}: its labels differ from the records'")
    probs = np.array([[float(pos[i][f"p{j}"]) for j in range(3)] for i in ids], dtype=np.float64)
    return {"rows": rows, "ids": ids, "labels": labels, "probs": probs,
            "clusters": [str(r["group"]["pmcid"]) for r in rows]}


# ---------------------------------------------------------------- EI's splits

def split_ids(raw=RAW, fetch_missing=False):
    """{split: [PMCID digits as text, in the file's order]} from annotations/splits/; with fetch_missing (the cloud
    workspace), a split file absent from raw is read from EI's repository at session 8's fixed commit."""
    out, sources = {}, {}
    for s in SPLITS:
        path = Path(raw) / "annotations" / "splits" / f"{s}_article_ids.txt"
        if path.exists():
            text = path.read_text(encoding="utf-8")
            sources[s] = rel(path)
        elif fetch_missing:
            url = EI_RAW_URL + f"annotations/splits/{s}_article_ids.txt"
            status, _, body = http_get(url)
            if status != 200:
                raise SystemExit(f"{url} answered {status}")
            text = body.decode("utf-8")
            sources[s] = url
        else:
            raise SystemExit(f"{rel(path)} does not exist")
        out[s] = [line.strip() for line in text.splitlines() if line.strip()]
    return out, sources


# ---------------------------------------------------------------- I-45: text facts

SEP = r"[ \t]?-?[ \t]?"
# (registry, canonical prefix, pattern, separator between the pattern's groups in the canonical form); a canonical form is
# the prefix, then the groups in upper case with spaces, hyphens and slashes removed, joined by the separator.
REGISTRIES = (
    ("ClinicalTrials.gov", "NCT", re.compile(r"\bNCT" + SEP + r"(\d{8})\b", re.I), ""),
    ("ISRCTN", "ISRCTN", re.compile(r"\bISRCTN" + SEP + r"(\d{8})\b", re.I), ""),
    ("ANZCTR", "ACTRN", re.compile(r"\bACTRN" + SEP + r"(\d{14})\b", re.I), ""),
    ("ChiCTR", "CHICTR", re.compile(r"\bChiCTR" + SEP + r"((?:[A-Z]{2,4}" + SEP + r")?\d{6,12})\b", re.I), ""),
    ("EudraCT", "EUDRACT", re.compile(r"(?<!\d)((?:19|20)\d{2})-(\d{6})-(\d{2})(?!\d)"), "-"),
    ("CTRI", "CTRI/", re.compile(r"\bCTRI[ \t]?/[ \t]?(\d{4})[ \t]?/[ \t]?(\d{2,3})[ \t]?/[ \t]?(\d{6})\b", re.I), "/"),
    ("DRKS", "DRKS", re.compile(r"\bDRKS" + SEP + r"(\d{8})\b", re.I), ""),
    ("NTR", "NTR", re.compile(r"\bNTR" + SEP + r"(\d{1,4})\b"), ""),
    ("UMIN", "UMIN", re.compile(r"\bUMIN" + SEP + r"(?:CTR" + SEP + r")?(\d{9})\b", re.I), ""),
    ("JapicCTI", "JAPICCTI", re.compile(r"\bJapicCTI" + SEP + r"(\d{6})\b", re.I), ""),
    ("jRCT", "JRCT", re.compile(r"\bjRCT" + SEP + r"([a-z]?\d{9,10})\b", re.I), ""),
    ("IRCT", "IRCT", re.compile(r"\bIRCT" + SEP + r"(\d{6,14}N\d{1,3})\b", re.I), ""),
    ("KCT", "KCT", re.compile(r"\bKCT" + SEP + r"(\d{7})\b", re.I), ""),
    ("PACTR", "PACTR", re.compile(r"\bPACTR" + SEP + r"(\d{15})\b", re.I), ""),
    ("SLCTR", "SLCTR/", re.compile(r"\bSLCTR[ \t]?/[ \t]?(\d{4})[ \t]?/[ \t]?(\d{3})\b", re.I), "/"),
    ("TCTR", "TCTR", re.compile(r"\bTCTR" + SEP + r"(\d{11})\b", re.I), ""),
    ("ReBEC", "RBR-", re.compile(r"\bRBR[ \t]?-[ \t]?([0-9a-z]{6,8})\b", re.I), ""),
    ("WHO UTN", "U1111-", re.compile(r"\bU[ \t]?1111[ \t]?-[ \t]?(\d{4})[ \t]?-[ \t]?(\d{4})\b", re.I), "-"),
    ("HKCTR", "HK", re.compile(r"\bHK(U?CTR)[ \t]?-[ \t]?(\d{1,5})\b", re.I), "-"),
)


def canonical(prefix, sep, m):
    return prefix + sep.join(re.sub(r"[\s\-/]", "", g).upper() for g in m.groups())


def registry_of(canon):
    """The registry of a canonical number (the first whose prefix it begins with, in REGISTRIES' order)."""
    return next((name for name, prefix, _, _ in REGISTRIES if canon.startswith(prefix)), "other")


PEOPLE = ("patients?", "participants?", "subjects?", "individuals?", "persons?", "people", "adults?", "children", "child",
          "adolescents?", "infants?", "neonates?", "newborns?", "babies", "baby", "women", "woman", "men", "man",
          "mothers?", "volunteers?", "smokers?", "students?", "workers?", "employees?", "athletes?", "couples?",
          "families", "family", "households?", "residents?")
NUMBER = r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+)(?!\d)(?![.,]\d)"
NOT_BETWEEN = r"(?!(?:per|percent|of|in|and|or|to|with)\b)"
SIZE_RE = re.compile(NUMBER + r"\s+(?:" + NOT_BETWEEN + r"[A-Za-z][A-Za-z\-]*\s+){0,2}(?:" + "|".join(PEOPLE) + r")\b",
                     re.I)
N_RE = re.compile(r"\bn\s*=\s*" + NUMBER, re.I)
PER_RE = re.compile(r"\bper\s+$", re.I)  # a number directly after "per" is a rate ("per 100,000 people"), not a size
RULE_TEXT = "|".join([p.pattern for _, _, p, _ in REGISTRIES] + [SIZE_RE.pattern, N_RE.pattern, PER_RE.pattern])
RULE_DIGEST = hashlib.sha256(RULE_TEXT.encode("utf-8")).hexdigest()


def body_start(text):
    """The offset of the first line that begins with "BODY." (the end of the title and abstract), or the text's length."""
    m = re.search(r"(^|\n)BODY\.", text)
    return (m.start() + len(m.group(1))) if m else len(text)


def abstract_of(text):
    """The abstract: the text before the first "BODY." line, less the title block."""
    lines = text[:body_start(text)].split("\n")
    t = next((k for k, line in enumerate(lines) if line.lstrip().startswith("TITLE:")), None)
    if t is None:
        return "\n".join(lines)
    k = t + 1 if not lines[t].lstrip()[len("TITLE:"):].strip() else t
    k += 1
    while k < len(lines) and lines[k].strip() and not lines[k].lstrip().startswith(("ABSTRACT", "BODY")):
        k += 1
    return "\n".join(lines[k:])


def registration_numbers(text):
    """{canonical number: sorted places ("title or abstract", "body")} found in an article's text."""
    cut = body_start(text)
    found = collections.defaultdict(set)
    for _, prefix, pattern, sep in REGISTRIES:
        for m in pattern.finditer(text):
            found[canonical(prefix, sep, m)].add("title or abstract" if m.start() < cut else "body")
    return {k: sorted(v) for k, v in sorted(found.items())}


def sample_size(abstract):
    """The largest number of people the abstract states (see the docstring's rule); None when it states none."""
    sizes = []
    for pattern in (SIZE_RE, N_RE):
        for m in pattern.finditer(abstract):
            raw = m.group(1)
            if "," not in raw and len(raw) == 4 and 1900 <= int(raw) <= 2099:
                continue
            if PER_RE.search(abstract[max(0, m.start(1) - 12):m.start(1)]):
                continue
            sizes.append(int(raw.replace(",", "")))
    return max(sizes) if sizes else None


def author_key(name):
    """A PubMed author name as its surname: accents removed, trailing initials dropped, lower case, letters only."""
    if not name:
        return None
    s = "".join(c for c in unicodedata.normalize("NFKD", str(name)) if not unicodedata.combining(c))
    toks = s.split()
    if len(toks) > 1 and re.fullmatch(r"[A-Z]{1,4}", toks[-1]):
        toks = toks[:-1]
    key = " ".join(re.sub(r"[^a-z ]", "", " ".join(toks).lower()).split())
    return key or None


def year_of(*dates):
    years = [int(m.group(0)) for d in dates if d for m in [re.search(r"\b(19|20)\d{2}\b", str(d))] if m]
    return min(years) if years else None


def text_facts(text):
    return {"empty": not text.strip(), "identifiers": registration_numbers(text), "size": sample_size(abstract_of(text))}


# ---------------------------------------------------------------- I-45: PubMed's metadata (cloud workspace)

def esummary(db, ids):
    data = urllib.parse.urlencode({"db": db, "id": ",".join(ids), "retmode": "json",
                                   "tool": "fiorillo-session11"}).encode()
    status, _, body = http_get(EUTILS + "/esummary.fcgi", data=data)
    if status != 200:
        raise RuntimeError(f"esummary on {db} answered {status}")
    return json.loads(body.decode("utf-8")).get("result", {})


def first_author_of(summary):
    for a in summary.get("authors") or []:
        if (a.get("authtype") or "Author") == "Author" and a.get("name"):
            return a["name"]
    return summary.get("sortfirstauthor") or None


def link_fetch(raw=RAW, meta_path=META, batch=200, max_seconds=None):
    """ei_meta.json: for every EI article (all three splits), its PMID (PMC's summary) and its first author and dates
    (PubMed's summary). Saved after every batch; PMCIDs already in the file are not fetched again."""
    t0 = time.time()
    ids, sources = split_ids(raw, fetch_missing=True)
    every = sorted({p for s in SPLITS for p in ids[s]}, key=int)
    meta = load_json(meta_path, None) or {"plan": PLAN + ", I-45", "source": {"pmc": EUTILS + "/esummary.fcgi?db=pmc",
                                                                             "pubmed": EUTILS + "/esummary.fcgi?db=pubmed"},
                                          "started_utc": now(), "articles": {}}
    meta["split_sources"] = sources
    arts = meta["articles"]
    todo = [p for p in every if p not in arts]
    for i in range(0, len(todo), batch):
        if max_seconds is not None and i and time.time() - t0 > max_seconds:
            break
        chunk = todo[i:i + batch]
        pmc = esummary("pmc", chunk)
        time.sleep(SLEEP)
        pmid_of = {}
        for p in chunk:
            x = pmc.get(p) or {}
            pmid = next((str(a.get("value")) for a in x.get("articleids") or []
                         if a.get("idtype") == "pmid" and str(a.get("value") or "").isdigit() and str(a.get("value")) != "0"),
                        None)
            pmid_of[p] = (pmid, x.get("error"))
        pmids = sorted({v for v, _ in pmid_of.values() if v}, key=int)
        pub = esummary("pubmed", pmids) if pmids else {}
        if pmids:
            time.sleep(SLEEP)
        for p in chunk:
            pmid, err = pmid_of[p]
            x = (pub.get(pmid) or {}) if pmid else {}
            arts[p] = {"pmid": pmid, "pmc_error": err, "pubmed_error": x.get("error") if pmid else "no PMID",
                       "first_author": first_author_of(x) if x else None,
                       "epubdate": x.get("epubdate") or None, "pubdate": x.get("pubdate") or None,
                       "title": x.get("title") or None}
        meta["updated_utc"] = now()
        write_json(meta_path, meta)
    done = all(p in arts for p in every)
    if done:
        meta["finished_utc"] = meta.get("finished_utc") or now()
    meta["articles_listed"] = len(every)
    write_json(meta_path, meta)
    return {"articles": len(every), "fetched": sum(p in arts for p in every), "finished": done}


# ---------------------------------------------------------------- I-45: the links (the linked shell)

def text_facts_all(raw, split_of, progress_path, max_seconds=150.0):
    """{pmcid: text facts} for every article, resumed from progress_path; (facts, finished)."""
    t0 = time.time()
    prog = load_json(progress_path, None)
    if not prog or prog.get("rule_digest") != RULE_DIGEST:
        prog = {"rule_digest": RULE_DIGEST, "facts": {}}
    facts = prog["facts"]
    todo = [p for p in sorted(split_of, key=int) if p not in facts]
    for k, p in enumerate(todo):
        if k and time.time() - t0 > max_seconds:
            write_json(progress_path, prog, indent=None)
            return facts, False
        path = Path(raw) / "annotations" / "txt_files" / f"PMC{p}.txt"
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        facts[p] = dict(text_facts(text), missing=not path.exists())
        if k % 200 == 199:
            write_json(progress_path, prog, indent=None)
    write_json(progress_path, prog, indent=None)
    return facts, True


def find_links(facts, keys, split_of):
    """Every pair of articles that report one trial by either criterion. facts: {pmcid: text facts}; keys: {pmcid:
    (first author's key, year)}. Returns [link] sorted by PMCID, each {"articles", "splits", "by", ...}."""
    pairs = {}

    def pair(a, b):
        a, b = sorted((a, b), key=int)
        return pairs.setdefault((a, b), {"registration_numbers": [], "author_size_year": None})

    by_number = collections.defaultdict(set)
    for p, f in facts.items():
        for canon in f.get("identifiers") or {}:
            by_number[canon].add(p)
    for canon, ps in sorted(by_number.items()):
        ps = sorted(ps, key=int)
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                pair(ps[i], ps[j])["registration_numbers"].append(canon)
    by_key = collections.defaultdict(set)
    for p, f in facts.items():
        author, year = keys.get(p, (None, None))
        if f.get("size") and author and year:
            by_key[(author, int(f["size"]), int(year))].add(p)
    for key, ps in sorted(by_key.items()):
        ps = sorted(ps, key=int)
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                pair(ps[i], ps[j])["author_size_year"] = list(key)
    out = []
    for (a, b), e in sorted(pairs.items(), key=lambda kv: (int(kv[0][0]), int(kv[0][1]))):
        by = (["registration number"] if e["registration_numbers"] else []) + \
             (["first author, sample size and year"] if e["author_size_year"] else [])
        out.append({"articles": [a, b], "splits": [split_of.get(a), split_of.get(b)], "by": by,
                    "registration_numbers": e["registration_numbers"],
                    "where": {a: {c: facts[a]["identifiers"][c] for c in e["registration_numbers"]},
                              b: {c: facts[b]["identifiers"][c] for c in e["registration_numbers"]}},
                    "author_size_year": e["author_size_year"]})
    return out


def link_score(raw=RAW, meta_path=META, progress_path=LINK_PROGRESS, records=TEST_RECORDS, predictions=TEST_PRED,
               out=OUT, max_seconds=150.0, resamples=RESAMPLES, seed=SEED):
    ids, sources = split_ids(raw)
    meta = load_json(need(meta_path, "run link fetch first (cloud workspace)"))
    split_of = {}
    for s in SPLITS:
        for p in ids[s]:
            split_of.setdefault(p, s)
    facts, finished = text_facts_all(raw, split_of, progress_path, max_seconds)
    if not finished:
        return {"finished": False, "articles_read": len(facts), "articles": len(split_of)}
    arts = meta.get("articles") or {}
    keys = {p: (author_key((arts.get(p) or {}).get("first_author")),
                year_of((arts.get(p) or {}).get("epubdate"), (arts.get(p) or {}).get("pubdate"))) for p in split_of}
    links = find_links(facts, keys, split_of)
    across = [x for x in links if x["splits"][0] != x["splits"][1]]
    to_train = collections.defaultdict(list)
    for x in links:
        for k in (0, 1):
            if x["splits"][k] == "test" and x["splits"][1 - k] == "train":
                to_train[x["articles"][k]].append(x["articles"][1 - k])
    test = read_test(records, predictions)
    shared = np.array([c in to_train for c in test["clusters"]], dtype=bool)
    keep = ~shared
    pairs_by = collections.Counter(tuple(sorted(x["splits"], key=SPLITS.index)) for x in across)
    registries = collections.Counter(registry_of(canon) for f in facts.values() for canon in f.get("identifiers") or {})
    result = {
        "plan": PLAN + ", I-45 (its test-split part registered)", "written_utc": now(),
        "inputs": {"splits": sources, "meta": file_entry(meta_path), "records": file_entry(records),
                   "predictions": file_entry(predictions)},
        "articles": {s: len(ids[s]) for s in SPLITS},
        "articles_with_text": sum(1 for f in facts.values() if not f["empty"]),
        "articles_with_a_registration_number": sum(1 for f in facts.values() if f["identifiers"]),
        "articles_with_a_size": sum(1 for f in facts.values() if f["size"]),
        "articles_with_author_and_year": sum(1 for p in split_of if keys[p][0] and keys[p][1]),
        "registration_numbers_by_registry": dict(sorted(registries.items())),
        "links_across_splits": len(across),
        "links_within_a_split": len(links) - len(across),
        "links_across_splits_by_pair": {f"{a} and {b}": n for (a, b), n in sorted(pairs_by.items())},
        "links_across_splits_by_criterion": dict(collections.Counter(" and ".join(x["by"]) for x in across)),
        "links": across,
        "test": {"prompts": len(test["ids"]), "articles": len(set(test["clusters"])),
                 "prompts_whose_trial_appears_in_training": int(shared.sum()),
                 "articles_linked_to_training": len({c for c, s in zip(test["clusters"], shared) if s}),
                 "test_articles_and_their_training_articles": {a: sorted(set(b), key=int)
                                                               for a, b in sorted(to_train.items(), key=lambda kv: int(kv[0]))},
                 "with": figures(test["labels"], test["probs"], test["clusters"], resamples, seed),
                 "without": figures(test["labels"][keep], test["probs"][keep],
                                    [c for c, k in zip(test["clusters"], keep) if k], resamples, seed),
                 "system": "v0.5's EI specialist (s9_ei_wavg), its evaluated test predictions"},
        "rule_digest": RULE_DIGEST,
    }
    update_out(out, "link", result)
    return {"finished": True, "links_across_splits": len(across), "written": rel(out)}


# ---------------------------------------------------------------- I-108: the public sets (download, cloud workspace)

SETS = (
    {"name": "sciriff", "repo": "allenai/SciRIFF", "label": "SciRIFF's EI task", "path_filter": "evidence"},
    {"name": "bigbio", "repo": "bigbio/evidence_inference", "label": "the BigBio loader", "path_filter": None},
    {"name": "medinst", "repo": "aialt/MedINST", "label": "MedINST", "path_filter": "evidence"},
    {"name": "araag2", "repo": "araag2/Evidence_Inference_v2", "label": "the araag2/Evidence_Inference_v2 copy",
     "path_filter": None},
)
KINDS = {".jsonl": "jsonl", ".ndjson": "jsonl", ".json": "json", ".csv": "csv", ".tsv": "tsv", ".parquet": "parquet"}


def kind_of(name):
    low = name.lower()
    if low.endswith(".gz"):
        low = low[:-3]
    return next((k for ext, k in KINDS.items() if low.endswith(ext)), None)


def is_data_file(path):
    name = PurePosixPath(path).name.lower()
    if name.startswith("dataset_info") or name.startswith("."):
        return False
    return kind_of(name) is not None or name.endswith(".zip")


def safe_relpath(path):
    p = PurePosixPath(path)
    if p.is_absolute() or any(part in ("..", "") for part in p.parts):
        raise ValueError(f"unsafe path in a repository: {path!r}")
    return Path(*p.parts)


def next_link(headers):
    link = (headers or {}).get("Link") or (headers or {}).get("link") or ""
    m = re.search(r'<([^>]+)>\s*;\s*rel="next"', link)
    return m.group(1) if m else None


def hf_json(path_or_url):
    url = path_or_url if path_or_url.startswith("http") else HF + path_or_url
    status, headers, body = http_get(url)
    return status, headers, (json.loads(body.decode("utf-8")) if status == 200 else None)


def hf_paginated(path, max_pages=200):
    url, items, status, pages = HF + path, [], 200, 0
    while url and pages < max_pages:
        status, headers, body = http_get(url)
        if status != 200:
            break
        items.extend(json.loads(body.decode("utf-8")))
        pages += 1
        url = next_link(headers)
    return items, status


def iso_date(text):
    try:
        return dt.date.fromisoformat(str(text)[:10])
    except (TypeError, ValueError):
        return None


def parquet_to_jsonl(src, dest):
    import pyarrow.parquet as pq  # the cloud workspace only
    tmp = Path(str(dest) + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for batch in pq.ParquetFile(src).iter_batches(batch_size=1000):
            for row in batch.to_pylist():
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                n += 1
    tmp.replace(dest)
    return n


def prepare_records(local, set_dir):
    """The files the matcher reads for one downloaded file: [{"path", "kind"}] relative to set_dir, and notes."""
    local = Path(local)
    name = local.name.lower()
    out, notes = [], []
    if name.endswith(".zip"):
        target = local.with_name(local.name + ".d")
        with zipfile.ZipFile(local) as z:
            for member in z.namelist():
                if member.endswith("/") or not is_data_file(member):
                    continue
                dest = target / safe_relpath(member)
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(member) as src, open(dest, "wb") as f:
                        shutil.copyfileobj(src, f)
                sub, sub_notes = prepare_records(dest, set_dir)
                out += sub
                notes += sub_notes
        return out, notes
    if name.endswith(".gz"):
        dest = local.with_name(local.name[:-3])
        if not dest.exists():
            with gzip.open(local, "rb") as src, open(dest, "wb") as f:
                shutil.copyfileobj(src, f)
        return prepare_records(dest, set_dir)
    kind = kind_of(name)
    if kind == "parquet":
        dest = local.with_name(local.name + ".jsonl")
        if not dest.exists():
            try:
                parquet_to_jsonl(local, dest)
            except ImportError:
                return [], [f"{local.name}: pyarrow is not installed; install it (pip) and run sets download again"]
        return [{"path": str(dest.relative_to(set_dir)), "kind": "jsonl"}], notes
    if kind:
        return [{"path": str(local.relative_to(set_dir)), "kind": kind}], notes
    return [], [f"{local.name}: not a data file"]


def download_set(spec, sets_dir=SETS_DIR, max_bytes=MAX_BYTES):
    """One set's manifest.json and files (see the module's docstring); resumes, skipping files already in place."""
    set_dir = Path(sets_dir) / spec["name"]
    set_dir.mkdir(parents=True, exist_ok=True)
    man_path = set_dir / "manifest.json"
    man = load_json(man_path, None) or {}
    man.update({"name": spec["name"], "repo": spec["repo"], "label": spec["label"], "path_filter": spec["path_filter"],
                "checked_utc": now()})
    repo = spec["repo"]
    status, _, info = hf_json(f"/api/datasets/{repo}")
    if status == 200 and not isinstance(info, dict):
        status = "an answer that is not a JSON object"
    if status != 200:
        man["access"] = {401: "gated or private: not read (no token is used)", 403: "gated or private: not read (no "
                         "token is used)", 404: "not found under this name"}.get(status, f"the API answered {status}")
        man["downloaded"] = man.get("downloaded") or []
        write_json(man_path, man)
        return man
    sha = info.get("sha") or "main"
    man["api"] = {k: info.get(k) for k in ("id", "sha", "createdAt", "lastModified", "gated", "private", "disabled")}
    commits, c_status = hf_paginated(f"/api/datasets/{repo}/commits/{sha}")
    dates = sorted(str(c.get("date")) for c in commits if c.get("date"))
    man["commits_listed"], man["first_commit_utc"] = len(commits), (dates[0] if dates else None)
    firsts = [d for d in (iso_date(info.get("createdAt")), iso_date(dates[0] if dates else None)) if d]
    first = min(firsts) if firsts else None
    man["first_posted"] = first.isoformat() if first else None
    man["before_base_release"] = (first < BASE_RELEASE) if first else None
    man["base_release"] = BASE_RELEASE.isoformat()
    tree, t_status = hf_paginated(f"/api/datasets/{repo}/tree/{sha}?recursive=true")
    files = [x for x in tree if x.get("type") == "file"]
    man["files_in_repository"] = len(files)
    data_files = [x for x in files if is_data_file(x["path"])]
    filt = spec["path_filter"]
    chosen = [x for x in data_files if filt and re.search(filt, x["path"], re.I)]
    man["chosen_by"] = "the path filter" if chosen else "every data file"
    chosen = chosen or data_files
    urls = [(x["path"], f"{HF}/datasets/{repo}/resolve/{sha}/{urllib.parse.quote(x['path'])}", x.get("size"),
             (x.get("lfs") or {}).get("oid")) for x in chosen]
    if not urls:
        p_status, _, conv = hf_json(f"/api/datasets/{repo}/parquet")
        if p_status == 200 and isinstance(conv, dict):
            man["chosen_by"] = "Hugging Face's parquet conversion (the repository holds no data file)"
            for config, splits in sorted(conv.items()):
                for split, links in sorted((splits or {}).items()):
                    for k, url in enumerate(links or []):
                        urls.append((f"parquet/{config}/{split}/{k}.parquet", url, None, None))
        else:
            man["chosen_by"] = "none: the repository holds no data file and Hugging Face has no parquet conversion"
    scripts = []
    for x in files:
        if x["path"].endswith(".py"):
            dest = set_dir / "scripts" / safe_relpath(x["path"])
            st, _, _ = http_download(f"{HF}/datasets/{repo}/resolve/{sha}/{urllib.parse.quote(x['path'])}", dest)
            found = sorted(set(re.findall(r"https?://[^\s'\"<>()\[\]{}]+", dest.read_text(encoding="utf-8",
                                                                                     errors="replace")))) \
                if st == 200 and dest.exists() else []
            scripts.append({"path": x["path"], "status": st, "urls": found})
    man["scripts"] = scripts
    done = {d["path"]: d for d in man.get("downloaded") or []}
    downloaded, left, total = [], [], 0
    for path, url, size, lfs in urls:
        local = set_dir / "files" / safe_relpath(path)
        if size is not None and total + int(size) > max_bytes:
            left.append({"path": path, "reason": f"over the download cap of {max_bytes} bytes"})
            continue
        prev = done.get(path)
        if prev and local.exists() and (size is None or local.stat().st_size == int(size)):
            entry = prev
        else:
            st, nbytes, digest = http_download(url, local)
            if st != 200:
                left.append({"path": path, "reason": f"the download answered {st}"})
                continue
            entry = {"path": path, "bytes": nbytes, "sha256": digest, "lfs_sha256": lfs,
                     "lfs_match": (digest == lfs) if lfs else None}
        total += int(entry.get("bytes") or 0)
        entry["records_files"], entry["notes"] = prepare_records(local, set_dir)
        downloaded.append(entry)
        man["downloaded"], man["not_downloaded"] = downloaded, left
        write_json(man_path, man)
    man["downloaded"], man["not_downloaded"] = downloaded, left
    man["access"] = "read"
    man["finished_utc"] = now()
    write_json(man_path, man)
    return man


def sets_download(sets_dir=SETS_DIR, names=None, max_bytes=MAX_BYTES):
    out = {}
    for spec in SETS:
        if names and spec["name"] not in names:
            continue
        man = download_set(spec, sets_dir, max_bytes)
        out[spec["name"]] = {"access": man.get("access"), "first_posted": man.get("first_posted"),
                             "files": len(man.get("downloaded") or [])}
    return out


# ---------------------------------------------------------------- I-108: matching (offline)

NONWORD_RE = re.compile(r"[^a-z0-9]+")
PMC_RE = re.compile(r"\bPMC[ \t]?(\d+)\b", re.I)
DIGITS_RE = re.compile(r"(?<!\d)(\d{5,8})(?!\d)")


def norm(text):
    """Session 8's normalization (src/eval/contamination_checks_session8.py): lower case, every run of characters other
    than a to z and 0 to 9 one space."""
    return NONWORD_RE.sub(" ", str(text).lower()).strip()


def flatten(value, key=""):
    """(field name, text) for every string and number in a record, nested lists and objects included."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from flatten(v, str(k))
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from flatten(v, key)
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, (int, float, str)):
        yield key, str(value)


def is_id_field(name):
    name = name.lower()
    return name == "id" or name.endswith("_id") or "pmc" in name or "docid" in name


def record_view(record, ei_pmcids):
    """(the record's normalized text, the EI PMCIDs it carries)."""
    parts = list(flatten(record))
    text = " | ".join(t for _, t in parts)
    found = {m.group(1) for m in PMC_RE.finditer(text)}
    for key, t in parts:
        if is_id_field(key):
            found.update(DIGITS_RE.findall(t))
    return norm(text), {p.lstrip("0") or "0" for p in found} & ei_pmcids


class PromptIndex:
    """EI's test prompts, normalized, with a lookup from a record's words to the prompts it may hold."""

    def __init__(self, prompts):
        self.prompts = []
        self.anchors = collections.defaultdict(list)
        self.by_pmcid = collections.defaultdict(list)
        self.sizes = set()
        for k, p in enumerate(prompts):
            texts = [t for t in (norm(p["intervention"]), norm(p["comparator"]), norm(p["outcome"])) if t]
            self.prompts.append({"id": p["id"], "pmcid": str(p["pmcid"]), "texts": texts,
                                 "label": " " + norm(ANSWERS[int(p["label"])]) + " "})
            self.by_pmcid[str(p["pmcid"])].append(k)
            if texts:
                words = max(texts, key=len).split()[:3]
                self.anchors[" ".join(words)].append(k)
                self.sizes.add(len(words))

    def candidates(self, words):
        found = set()
        for size in self.sizes:
            for i in range(len(words) - size + 1):
                hit = self.anchors.get(" ".join(words[i:i + size]))
                if hit:
                    found.update(hit)
        return found

    def match(self, ntext, pmcids):
        """{prompt index: held with its label} for one record."""
        padded = " " + ntext + " "
        cands = {k for p in pmcids for k in self.by_pmcid.get(p, ())} if pmcids else self.candidates(ntext.split())
        out = {}
        for k in cands:
            p = self.prompts[k]
            if not p["texts"] or (pmcids and p["pmcid"] not in pmcids):
                continue
            if all(" " + t + " " in padded for t in p["texts"]):
                out[k] = p["label"] in padded
        return out


def iter_records(path, kind):
    """The records of a file the download prepared (each a dict, or a value wrapped as {"value": ...})."""
    if kind == "jsonl":
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    x = json.loads(line)
                    yield x if isinstance(x, dict) else {"value": x}
    elif kind == "json":
        with open(path, encoding="utf-8") as f:
            try:
                obj = json.load(f)
            except ValueError:
                obj = None
        if obj is None:
            yield from iter_records(path, "jsonl")
            return
        if isinstance(obj, dict):
            lists = [v for v in obj.values() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)]
            obj = max(lists, key=len) if lists else [obj]
        for x in obj if isinstance(obj, list) else [obj]:
            yield x if isinstance(x, dict) else {"value": x}
    elif kind in ("csv", "tsv"):
        csv.field_size_limit(1 << 30)
        with open(path, encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f, delimiter="\t" if kind == "tsv" else ",")


def sets_match(raw=RAW, sets_dir=SETS_DIR, progress_path=SETS_PROGRESS, records=TEST_RECORDS, predictions=TEST_PRED,
               out=OUT, max_seconds=150.0, resamples=RESAMPLES, seed=SEED):
    t0 = time.time()
    ids, _ = split_ids(raw, fetch_missing=True)
    ei_pmcids = {p for s in SPLITS for p in ids[s]}
    test = read_test(records, predictions)
    index = PromptIndex([{"id": r["id"], "pmcid": r["group"]["pmcid"], "label": r["label"], **r["state"]}
                         for r in test["rows"]])
    prog = load_json(progress_path, None) or {"sets": {}}
    out_of_time, read_now = False, 0
    for spec in SETS:
        man_path = Path(sets_dir) / spec["name"] / "manifest.json"
        st = prog["sets"].setdefault(spec["name"], {"files": {}, "held": {}, "records": 0, "records_with_ei_pmcid": 0,
                                                    "fields": None})
        if not man_path.exists():
            st["manifest"] = None
            continue
        digest = sha256_file(man_path)
        if st.get("manifest") not in (None, digest):
            raise SystemExit(f"{rel(man_path)} changed after matching began; move {rel(progress_path)} aside and run "
                             "sets match again")
        st["manifest"] = digest
        man = load_json(man_path)
        for d in man.get("downloaded") or []:
            for rf in d.get("records_files") or []:
                fs = st["files"].setdefault(rf["path"], {"records_read": 0, "done": False})
                if fs["done"]:
                    continue
                path = Path(sets_dir) / spec["name"] / rf["path"]
                for k, rec in enumerate(iter_records(path, rf["kind"])):
                    if k < fs["records_read"]:
                        continue
                    if read_now and k % 500 == 0 and time.time() - t0 > max_seconds:
                        out_of_time = True
                        break
                    if st["fields"] is None and isinstance(rec, dict):
                        st["fields"] = sorted(map(str, rec))[:40]
                    ntext, pmcids = record_view(rec, ei_pmcids)
                    read_now += 1
                    st["records"] += 1
                    st["records_with_ei_pmcid"] += bool(pmcids)
                    for j, with_label in index.match(ntext, pmcids).items():
                        h = st["held"].setdefault(index.prompts[j]["id"], [False, False])
                        h[0], h[1] = True, h[1] or with_label
                    fs["records_read"] = k + 1
                if out_of_time:
                    write_json(progress_path, prog, indent=None)
                    return {"finished": False, "seconds": round(time.time() - t0, 1)}
                fs["done"] = True
                write_json(progress_path, prog, indent=None)
    write_json(progress_path, prog, indent=None)
    sets_out, read_names = [], []
    held_any = set()
    for spec in SETS:
        man = load_json(Path(sets_dir) / spec["name"] / "manifest.json", None) or {}
        st = prog["sets"].get(spec["name"]) or {}
        n_files = sum(len(d.get("records_files") or []) for d in man.get("downloaded") or [])
        is_read = man.get("access") == "read" and n_files > 0
        with_labels = sorted(i for i, h in (st.get("held") or {}).items() if h[1])
        if is_read:
            read_names.append(spec["name"])
            held_any.update(with_labels)
            holds = "yes" if with_labels else "no"
        elif man.get("access") == "read":
            holds = ("not determined: no data file was read from the repository" +
                     ("; its loading script fetches the data from the addresses listed under scripts"
                      if man.get("scripts") else ""))
        else:
            holds = "not determined (not read)"
        sets_out.append({
            "name": spec["name"], "label": spec["label"], "repository": spec["repo"],
            "access": man.get("access") or "not downloaded", "first_posted": man.get("first_posted"),
            "created_at": (man.get("api") or {}).get("createdAt"), "first_commit_utc": man.get("first_commit_utc"),
            "before_base_release": man.get("before_base_release"), "base_release": BASE_RELEASE.isoformat(),
            "chosen_by": man.get("chosen_by"), "files": [d["path"] for d in man.get("downloaded") or []],
            "not_downloaded": man.get("not_downloaded") or [], "scripts": man.get("scripts") or [],
            "records": st.get("records", 0), "records_with_ei_pmcid": st.get("records_with_ei_pmcid", 0),
            "fields": st.get("fields"),
            "test_prompts_held": sum(1 for h in (st.get("held") or {}).values() if h[0]),
            "test_prompts_held_with_labels": len(with_labels),
            "holds_test_prompts_with_labels": holds,
            "held_with_labels_ids": with_labels})
    none_mask = np.array([i not in held_any for i in test["ids"]], dtype=bool)
    result = {"plan": PLAN + ", I-108", "written_utc": now(), "base_release": BASE_RELEASE.isoformat(),
              "inputs": {"records": file_entry(records), "predictions": file_entry(predictions)},
              "sets": sets_out, "sets_read": read_names,
              "sets_not_read": [s["name"] for s in SETS if s["name"] not in read_names],
              "found_in_none": {"prompts": int(none_mask.sum()),
                                "articles": len({c for c, k in zip(test["clusters"], none_mask) if k}),
                                "figures": figures(test["labels"][none_mask], test["probs"][none_mask],
                                                   [c for c, k in zip(test["clusters"], none_mask) if k], resamples,
                                                   seed)},
              "all_test_prompts": figures(test["labels"], test["probs"], test["clusters"], resamples, seed),
              "system": "v0.5's EI specialist (s9_ei_wavg), its evaluated test predictions"}
    update_out(out, "sets", result)
    return {"finished": True, "written": rel(out)}


# ---------------------------------------------------------------- I-70: the shards (the linked shell)

class _Lines:
    """Feeds csv.reader one physical line at a time (line breaks kept) and keeps the lines of the record being read."""

    def __init__(self, text):
        self._it = iter(io.StringIO(text, newline=""))
        self.taken = []

    def __iter__(self):
        return self

    def __next__(self):
        line = next(self._it)
        self.taken.append(line)
        return line


def csv_records(text):
    """[(fields, raw text)] for every record of a CSV text, each record's raw text exactly as in the text (its quoting
    and its own line break included), the records as Python's csv module finds them."""
    csv.field_size_limit(1 << 30)
    lines = _Lines(text)
    out = []
    for fields in csv.reader(lines):
        out.append((fields, "".join(lines.taken)))
        lines.taken = []
    return out


def row_text(fields, drop, ending):
    """A row's text (correction 9): its fields without those in drop, written with the csv module's minimal quoting
    and the record's own line ending."""
    buf = io.StringIO()
    csv.writer(buf, quoting=csv.QUOTE_MINIMAL, lineterminator=ending).writerow(
        [f for k, f in enumerate(fields) if k not in drop])
    return buf.getvalue()


def build_shards(annotations, test_ids, n_shards=N_SHARDS, n_permutations=N_PERMUTATIONS, seed=SEED):
    """shards.json's content from the annotation file's text and the test split's PMCIDs."""
    records = csv_records(annotations)
    if not records:
        raise SystemExit("the annotation file is empty")
    header = records[0][0]
    if "PromptID" not in header or "PMCID" not in header:
        raise SystemExit("the annotation file has no PromptID and PMCID columns")
    c_pid, c_pmc = header.index("PromptID"), header.index("PMCID")
    drop = {c_pid} | ({0} if header and header[0].strip() == "" else set())  # correction 9: the row number, PromptID
    test_ids = {str(x).strip() for x in test_ids}
    seen, order, blocks, prompts = set(), [], {}, {}
    added_break, skipped_short = False, 0
    endings = collections.Counter()
    for fields, raw in records[1:]:
        if len(fields) <= max(c_pid, c_pmc):
            skipped_short += 1
            continue
        pmcid, pid = fields[c_pmc].strip(), fields[c_pid].strip()
        if pmcid not in test_ids or pid in seen:
            continue
        seen.add(pid)
        if not raw.endswith(("\n", "\r")):
            raw += "\n"
            added_break = True
        ending = "\r\n" if raw.endswith("\r\n") else raw[-1]
        endings[ending] += 1
        raw = row_text(fields, drop, ending)
        if pmcid not in blocks:
            order.append(pmcid)
            blocks[pmcid], prompts[pmcid] = [], []
        blocks[pmcid].append(raw)
        prompts[pmcid].append(pid)
    if len(order) < n_shards:
        raise SystemExit(f"{len(order)} test articles, fewer than {n_shards} shards")
    rng = random.Random(seed)
    shards = []
    for s, part in enumerate(np.array_split(np.arange(len(order)), n_shards), start=1):
        arts = [order[j] for j in part]
        n = len(arts)
        if math.factorial(n) - 1 < n_permutations:
            raise SystemExit(f"shard {s} has {n} articles: fewer than {n_permutations} orders besides the released one")
        identity, perms = list(range(n)), []
        while len(perms) < n_permutations:
            p = identity[:]
            rng.shuffle(p)
            if p != identity and p not in perms:
                perms.append(p)
        shards.append({"index": s, "pmcids": arts, "prompt_ids": [prompts[a] for a in arts],
                       "rows": sum(len(prompts[a]) for a in arts),
                       "article_texts": ["".join(blocks[a]) for a in arts], "permutations": perms})
    return {"rows": sum(len(v) for v in prompts.values()), "articles": len(order), "n_shards": n_shards,
            "n_permutations": n_permutations, "seed": seed, "added_line_break_to_last_record": added_break,
            "records_too_short_skipped": skipped_short, "row_line_endings": dict(endings), "header": header,
            "fields_left_out": [header[k] or "(the unnamed running row number)" for k in sorted(drop)],
            "header_of_the_row_texts": [h for k, h in enumerate(header) if k not in drop], "shards": shards}


def order_shards(raw=RAW, out_path=SHARDS):
    ann = need(Path(raw) / "annotations" / "annotations_merged.csv")
    split = need(Path(raw) / "annotations" / "splits" / "test_article_ids.txt")
    test_ids = [line.strip() for line in split.read_text(encoding="utf-8").splitlines() if line.strip()]
    built = build_shards(ann.read_text(encoding="utf-8"), test_ids)
    data = {"plan": PLAN + ", I-70 (the shards)", "written_utc": now(),
            "source": {"annotations": file_entry(ann), "test_split": file_entry(split)},
            "row_text": "a prompt's first row in the file's order: the file's own record without its running row number "
                        "and its PromptID (correction 9), the other fields as released, written with minimal quoting "
                        "and the record's own line ending; the header in no shard",
            "shard_text": "the articles' texts joined in the order scored (an article's text: its rows joined in the "
                          "file's order)",
            **built}
    write_json(out_path, data)
    return {"written": rel(out_path), "rows": data["rows"], "articles": data["articles"]}


def order_texts(shard):
    """(the shard's text in the released order, [its text in each permutation])."""
    blocks = shard["article_texts"]
    return "".join(blocks), ["".join(blocks[j] for j in p) for p in shard["permutations"]]


# ---------------------------------------------------------------- I-70: the likelihoods (the pod)

def qwen_scorer(base=QWEN_BASE, revision=QWEN_BASE_REVISION, device="cuda", chunk=1024):
    """(score(text) -> (log likelihood, tokens), information), Qwen3-4B-Base in bfloat16 on the pod's GPU."""
    import torch  # the pod only
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = Path(base).is_dir()
    kw = {} if local else {"revision": revision}
    tok = AutoTokenizer.from_pretrained(base, **kw)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 **kw).to(device).eval()  # as the release loads its base (transformers 5)
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    limit = getattr(model.config, "max_position_embeddings", None)

    def count(text):
        return len(tok(text, add_special_tokens=False)["input_ids"])

    @torch.no_grad()
    def score(text):
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if limit and len(ids) + 1 > limit:
            raise ValueError(f"{len(ids) + 1} tokens, above the model's {limit}")
        x = torch.tensor([[start] + ids], device=device)
        logits = model(input_ids=x, use_cache=False).logits[0, :-1]
        target = x[0, 1:]
        total = 0.0
        for a in range(0, logits.shape[0], chunk):
            lp = torch.log_softmax(logits[a:a + chunk].float(), dim=-1)
            total += float(lp.gather(1, target[a:a + chunk, None]).sum())
        return total, len(ids)

    revision_text = None
    if local and (Path(base) / "REVISION.txt").exists():
        revision_text = (Path(base) / "REVISION.txt").read_text(encoding="utf-8").strip()
    info = {"base": str(base), "revision": revision if not local else revision_text, "dtype": "bfloat16",
            "device": device, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "start_token": {"id": int(start), "text": tok.convert_ids_to_tokens(int(start))},
            "max_position_embeddings": limit}
    score.count = count
    score.limit = limit
    return score, info


def run_likelihoods(shards_path, out_path, scorer, info):
    """order_likelihoods.json, written after every shard; a run again continues where it stopped."""
    shards_path, out_path = Path(shards_path), Path(out_path)
    shards = load_json(need(shards_path))
    digest = sha256_file(shards_path)
    res = load_json(out_path, None)
    if res and res.get("shards_sha256") != digest:
        raise SystemExit(f"{rel(out_path)} was computed from another shards.json; move it aside to start again")
    if not res:
        res = {"plan": PLAN + ", I-70 (the likelihoods)", "started_utc": now(), "shards_file": rel(shards_path),
               "shards_sha256": digest, "model": info, "shards": {}}
    limit = getattr(scorer, "limit", None)
    if limit and hasattr(scorer, "count"):
        too_long = [sh["index"] for sh in shards["shards"] if scorer.count(order_texts(sh)[0]) + 1 > limit]
        if too_long:
            res["not_built"] = (f"NOT BUILT: I-70's likelihoods, shards {too_long} are longer than the model's maximum "
                                f"length ({limit} tokens)")
            write_json(out_path, res)
            raise SystemExit(res["not_built"])
    for sh in shards["shards"]:
        key = str(sh["index"])
        if (res["shards"].get(key) or {}).get("complete"):
            continue
        t0 = time.time()
        released, perms = order_texts(sh)
        r_ll, r_tok = scorer(released)
        scored = [scorer(t) for t in perms]
        res["shards"][key] = {"released": {"log_likelihood": r_ll, "tokens": r_tok},
                              "permutations": [{"log_likelihood": a, "tokens": b} for a, b in scored],
                              "seconds": round(time.time() - t0, 2), "complete": True}
        res["updated_utc"] = now()
        write_json(out_path, res)
    res["finished_utc"] = now()
    write_json(out_path, res)
    return res


# ---------------------------------------------------------------- I-70: the test (the linked shell)

def sharded_test(released, permuted, alpha=ALPHA):
    """Oren et al.'s sharded comparison: each shard's released-order log likelihood minus the mean over its
    permutations; the one-sided one-sample t-test of the mean difference against 0; the registered reading."""
    d = np.array([float(r) - float(np.mean(p)) for r, p in zip(released, permuted)], dtype=float)
    t = stats.ttest_1samp(d, 0.0, alternative="greater")
    p = num(t.pvalue)
    significant = p is not None and p < alpha
    return {"shards": int(len(d)), "differences": [float(x) for x in d], "mean_difference": float(d.mean()),
            "sd_difference": float(d.std(ddof=1)) if len(d) > 1 else None, "t": num(t.statistic),
            "df": int(len(d) - 1), "p_one_sided": p, "alpha": alpha, "significant": bool(significant),
            "reading": ORDER_SIGNIFICANT if significant else ORDER_NOT}


def order_test(shards_path=SHARDS, likelihoods_path=LIKELIHOODS, out=OUT):
    shards = load_json(need(shards_path))
    res = load_json(need(likelihoods_path, "the pod's base_order stage writes it"))
    if res.get("shards_sha256") != sha256_file(shards_path):
        raise SystemExit("order_likelihoods.json was computed from another shards.json")
    released, permuted = [], []
    for sh in shards["shards"]:
        e = (res.get("shards") or {}).get(str(sh["index"])) or {}
        perms = e.get("permutations") or []
        if not e.get("complete") or len(perms) != len(sh["permutations"]):
            raise SystemExit(f"shard {sh['index']}'s likelihoods are incomplete; run the pod's base_order stage again")
        released.append(e["released"]["log_likelihood"])
        permuted.append([x["log_likelihood"] for x in perms])
    result = {"plan": PLAN + ", I-70 (its readings registered)", "written_utc": now(),
              "inputs": {"shards": file_entry(shards_path), "likelihoods": file_entry(likelihoods_path)},
              "model": res.get("model"), "rows": shards.get("rows"), "articles": shards.get("articles"),
              "n_permutations": shards.get("n_permutations"), "seed": shards.get("seed"),
              **sharded_test(released, permuted),
              "readings_registered": {"significant": ORDER_SIGNIFICANT, "not significant": ORDER_NOT}}
    update_out(out, "order", result)
    return {"written": rel(out), "reading": result["reading"]}


# ---------------------------------------------------------------- the command line

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="check", required=True)
    lk = sub.add_parser("link", help="I-45")
    lk.add_argument("part", choices=("fetch", "score"))
    lk.add_argument("--raw", type=Path, default=RAW)
    lk.add_argument("--meta", type=Path, default=META)
    lk.add_argument("--progress", type=Path, default=LINK_PROGRESS)
    lk.add_argument("--records", type=Path, default=TEST_RECORDS)
    lk.add_argument("--predictions", type=Path, default=TEST_PRED)
    lk.add_argument("--out", type=Path, default=OUT)
    lk.add_argument("--max-seconds", type=float, default=150.0)
    st = sub.add_parser("sets", help="I-108")
    st.add_argument("part", choices=("download", "match"))
    st.add_argument("--raw", type=Path, default=RAW)
    st.add_argument("--sets-dir", type=Path, default=SETS_DIR)
    st.add_argument("--names", nargs="*", default=None)
    st.add_argument("--progress", type=Path, default=SETS_PROGRESS)
    st.add_argument("--records", type=Path, default=TEST_RECORDS)
    st.add_argument("--predictions", type=Path, default=TEST_PRED)
    st.add_argument("--out", type=Path, default=OUT)
    st.add_argument("--max-seconds", type=float, default=150.0)
    st.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    od = sub.add_parser("order", help="I-70")
    od.add_argument("part", choices=("shards", "likelihoods", "test"))
    od.add_argument("--raw", type=Path, default=RAW)
    od.add_argument("--shards", type=Path, default=SHARDS)
    od.add_argument("--likelihoods", type=Path, default=LIKELIHOODS)
    od.add_argument("--out", type=Path, default=OUT)
    od.add_argument("--base", default=QWEN_BASE, help="Qwen3-4B-Base: its Hugging Face name or a local folder")
    od.add_argument("--revision", default=QWEN_BASE_REVISION)
    od.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if a.check == "link":
        r = (link_fetch(a.raw, a.meta, max_seconds=a.max_seconds) if a.part == "fetch" else
             link_score(a.raw, a.meta, a.progress, a.records, a.predictions, a.out, a.max_seconds))
    elif a.check == "sets":
        r = (sets_download(a.sets_dir, a.names, a.max_bytes) if a.part == "download" else
             sets_match(a.raw, a.sets_dir, a.progress, a.records, a.predictions, a.out, a.max_seconds))
    elif a.part == "shards":
        r = order_shards(a.raw, a.shards)
    elif a.part == "likelihoods":
        scorer, info = qwen_scorer(a.base, a.revision, a.device)
        res = run_likelihoods(a.shards, a.likelihoods, scorer, info)
        r = {"written": rel(a.likelihoods), "shards": len(res["shards"])}
    else:
        r = order_test(a.shards, a.likelihoods, a.out)
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
