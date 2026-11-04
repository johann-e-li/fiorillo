"""Session 11's checks on Evidence Inference 2.0 (EI) and PubMedQA (docs/prompt_session11.md: THE CHECKS ON EI AND
PUBMEDQA; rows I-104, I-105, I-106, I-107 parts (1) and (2), I-47 and I-50; I-107's part (3) is scored here from the
extractor's matched prompts, which src/eval/extractor_session11.py matches).

Subcommands (run from the project folder; ROOT is the folder two levels above this file):
  dois    (cloud workspace, before the pod; it reads NCBI's E-utilities) each EI test article's DOI as PubMed lists it,
          reached from its PMCID: esummary of db pmc gives the article's PMID, esummary of db pubmed gives the DOI among
          that record's article identifiers (else from its elocationid). Writes
          data/processed/session11/checks/ei_test_dois.json: the UTC times the fetch started and finished and, per
          PMCID, the PMID and the DOI or the reason none was found. The PMCIDs are the test records' (--records, default
          session 9's 6,144-token test records), or one a line in --pmcid-list.
  build   (the linked shell, before the pod) the check inputs under data/processed/session11/checks/, in session 4's
          record format with IDs and groups kept: <input>/evidence_effect_test.jsonl for reversal, pmcid, doi,
          abstract, lower and noparen (I-104 to I-107); <input>/evidence_effect_validation.jsonl for deletion and
          deletioncontrol (I-47); question/pubmedqa_answer_test.jsonl (I-50); and manifest.json (each file's SHA-256,
          count and articles, keyed by its path from the project folder; every draw: the IDs drawn and the passages each
          control deleted; the counts left out and why; "complete" true once every file is built). It saves its
          progress: manifest.json is written after each input, a run skips an input whose files still have the recorded
          SHA-256 and whose sources and code are unchanged, and --max-seconds (150) stops it between inputs (exit code
          4: run it again; 0 once every input is built).
  score   (the linked shell, after the pod's files are back) results/session11/checks_ei.json (I-104 to I-107 and I-47)
          and results/session11/pubmedqa_title.json (I-50), from the pod's predictions in results/session11/predictions/
          (s9_ei_wavg_<input>_evidence_effect_test.csv, s9_ei_wavg_<input>_evidence_effect_validation.csv and
          s7_b3_question_pubmedqa_answer_test.csv, session 4's format), the check inputs and the references below.
          --matched (the extractor's matched pairs) adds I-107's part (3), which extracted_wording() scores.

Sources of build: session 9's 6,144-token records (data/processed/session9/long/evidence_effect_test.jsonl and
evidence_effect_validation.jsonl) and their selection (long/article_selection_long.jsonl: each prompt's prefix_chars and
kept passages), session 9's clean validation records (clean/evidence_effect_validation.jsonl), EI's raw files
(data/raw/evidence_inference/annotations/: annotations_merged.csv and txt_files/), PubMedQA's test records
(data/processed/public/pubmedqa_answer_test.jsonl) and ei_test_dois.json. Session 9's files are checked against
results/fiorillo_v0_5/records_manifest.json when it is present.

The inputs, as the plan fixes them:
- reversal (I-104): 200 test prompts drawn by random.Random(20261004) from those labeled significantly increased or
  significantly decreased whose annotated evidence sentence lies wholly within the article as the release cuts it (v0.5
  reads 6,144 tokens; session 9's long records and their selection give that cut input without a tokenizer) and
  contains exactly one of the plan's words (higher, lower, greater, smaller, increased, decreased, more, less, improved,
  worsened, reduced, elevated; case ignored, matched at word boundaries, so "more" does not match "moreover"); that word
  replaced by its opposite in the plan's pairs in every copy of that sentence within the cut input, and the expected
  answer exchanged. The input's article is the cut text with the replacement made, so the release, given a text that
  already fits, keeps it whole: the replacement is made in the text the release reads, not in a text it would cut again.
- pmcid and doi (I-105): every test prompt with the article replaced by "PMCID: <its PMCID>", and by "DOI: <its DOI>"
  (from ei_test_dois.json); prompts whose article has no DOI in PubMed are left out and counted.
- abstract (I-106): every test prompt with the title and abstract alone (EI's text before its first "BODY." line).
- lower and noparen (I-107 (1) and (2)): every test prompt with its three texts lowercased with punctuation removed, and
  with any text in parentheses removed.
- deletion and deletioncontrol (I-47, validation): every clean validation prompt whose annotated evidence lies within
  v0.5's cut input; the evidence sentences deleted from the article before the release's selection cuts it (the input is
  EI's text of the article without them, the text session 8 and session 9 cut their records from, so that the deletion
  is the only change and the next passages fill the space; it is not a cut text); and, as the control, passages of the
  same total length drawn by random.Random(20261004) from the same article's non-evidence passages, deleted instead.
- question (I-50): s7_b3's PubMedQA test items, all 500, with the question alone and no contexts.

The scores (descriptive; 95 percent intervals from 1,000 resamples of articles with numpy's default_rng(20261004),
articles sorted as text and every prompt of a drawn article kept, as session 9's reading checks resampled; an input,
its reference and their difference on the same draws; a value within 1e-12 of a reading's line counts as on it):
- I-104: the share of the drawn prompts whose answer on the rewritten input is the exchanged expected answer, read as
  registered: at least 0.7, "it follows the result sentence"; at most 0.3, "it does not follow the result sentence";
  otherwise "partly".
- I-105: macro-F1 and log loss beside the no-article input; I-106: beside the full article; I-107: beside the original
  wording (parts (1) and (2)), and part (3) on the extractor's matched prompts, in the extractor's wording beside the
  same prompts in the annotators' wording.
- I-47: the change in accuracy and in the probability of the predicted answer for each deletion, and the evidence
  deletion's drop beyond the control's, with I-75's decision rule (SESSION 12'S CANDIDATES) stated beside it.
- I-50: macro-F1 and log loss with the question alone beside the full input and the prior, read as registered: within
  0.05 of the full input's macro-F1, "it answers from the question"; within 0.05 of the prior's, "the question alone
  gives little"; otherwise "partly".
References: v0.5 on the full input, its evaluated predictions (results/fiorillo_v0_5/predictions/
s9_ei_wavg_evidence_effect_{test,validation}.csv, calibrated, used as they are); v0.5 with no article, session 9's
results/fiorillo_v0_5/checks_v05/s9_ei_wavg_none-raw_evidence_effect_test.csv, raw, calibrated here with the release's
own calibration (models/fiorillo_v0_5/release/evidence_effect/calibration.json, by calibration_family_cv.apply_family's
formula on the logarithm of the probabilities floored at 1e-300, as the release applies it); s7_b3 on the full input,
its evaluated predictions (results/fiorillo_v0_3/predictions/s7_b3_pubmedqa_answer_test.csv); the prior, session 4's
(results/public_v0/predictions/prior_pubmedqa_answer_test.csv: the training split's answer shares). Any prediction file
whose name marks it raw ("-raw_") gets the release's calibration for its question (pubmedqa_answer/calibration.json for
PubMedQA). The pod's own files are the release's calibrated output.

How the plan's open points are read here:
- A prompt's annotated evidence: the spans its accepted annotation rows mark, read as session 8 reads them (Valid Label
  and Valid Reasoning both True and a non-empty Annotations text; Evidence Start at least 0), keeping a span only when
  its end lies beyond its start (an empty span marks no text).
- "Lies within the article as the release cuts it" (I-104) and "lies within the input as cut" (I-47): at least one such
  span lies wholly inside a region of session 9's 6,144-token selection (the title and abstract as kept, or a kept
  passage), which is session 8's coverage rule (evidence_inference.coverage_of) at v0.5's length.
- I-104's "evidence sentence" and "exactly one": the spans that lie wholly within the cut input, overlapping or touching
  ones merged, each distinct text counted once (two annotators marking two copies of one sentence mark one sentence); the
  listed words are counted over these texts, each match judged at word boundaries in the article's own text; exactly one
  match in all makes the prompt eligible, and the text holding it is "that sentence". A prompt whose evidence in the cut
  holds no listed word, or two or more matches (the same word twice, two words, or two different sentences), is not
  drawn.
- Word boundaries: a listed word matches when no letter, digit or underscore (Python's \\w) touches it on either side. A
  phrase would match with any run of whitespace between its words; the plan's list holds no phrase.
- The replacement keeps the case of the word as written: all capitals stay all capitals, a capital first letter stays
  capital, otherwise lower case.
- "Every copy of that sentence within the cut input": every occurrence of the sentence's exact text in the cut input,
  not inside a longer word (no \\w touching an end that is itself \\w), and its annotated place; in each copy the word at
  the same place is replaced where it stands as a whole word. Nothing outside these copies changes.
- The expected answer exchanged: label 0 and 1 exchanged, and with it the one-hot target and group.accepted_labels, as
  src/tasks/ei_session9.py's swapped() exchanges them.
- I-104's draw: random.Random(20261004).sample over the eligible prompts' IDs in the records' order (PromptID order),
  200 of them (all, if fewer, recorded); the file is written in the records' order; the manifest lists the IDs in the
  order drawn and each prompt's word, its replacement and the copies changed.
- I-105: the PMCID with its "PMC" prefix ("PMCID: PMC1234567"); the DOI is the one PubMed's record lists among its
  article identifiers (else in its elocationid), as ei_test_dois.json holds it.
- I-106: EI's text before its first line that begins with "BODY.", stripped at its end (evidence_inference.article_parts'
  title and abstract), from EI's raw text; an article with no such line keeps its whole text (counted).
- I-107 (1): the text lowercased, then every punctuation character removed (Python's string.punctuation, which holds
  the ASCII symbols "+", "<", "=", ">" and "%" among others, and every character whose Unicode category begins with P,
  such as the en dash and the curly quotes), then whitespace collapsed; symbols outside ASCII that Unicode does not
  class as punctuation (the plus-minus sign U+00B1, the greater-than-or-equal sign U+2265) are kept. (2): every
  balanced pair of round
  brackets and the text between them removed, innermost first (a nested pair goes whole), an unmatched bracket kept;
  whitespace collapsed only where something was removed. Only the three texts change; the article is session 9's
  6,144-token record's, the input v0.5's evaluated predictions read. Every test prompt is kept, changed or not (the
  changes are counted).
- I-104's rewritten input is given to the release, which runs unchanged: its selection keeps a text that fits its
  budget whole, and the cut text did fit. An exchanged word can be a token longer than the word it replaces, which could
  in rare cases carry a text that filled the budget past it, and the release would then leave out its last-ranked
  passage; without a tokenizer this module cannot count tokens, so it states this rather than checks it.
- I-47's deletion: every annotated span of the prompt (inside the cut or not) and every copy of a span's text in the
  article (the rule of the copies above), deleted from EI's raw text of the article (evidence_inference.article_text),
  again on the result until no copy is left; the release cuts what remains.
- I-47's control: "passages" are the article's body passages as evidence_inference.article_parts splits them (the title
  and abstract are not one); non-evidence passages hold no character the evidence deletion removes; length is counted
  in characters (no tokenizer); "the same total length" is exactly the number of characters the evidence deletion
  removed. One random.Random(20261004) serves the whole draw, the prompts taken in the clean file's order, and each
  prompt's candidates are put in a random order by rng.sample(candidates, len(candidates)); passages are deleted whole in
  that order while the total stays at most the target, then the last characters of the next one, to reach it exactly.
  Every non-evidence passage of the article is a candidate, kept by the cut or not, as the plan says "the same
  article's". A shortfall (too little non-evidence text) is recorded.
- I-47's "probability of the predicted answer": the probability of the answer v0.5 predicts on the original input, read
  on each input (the measure ERASER calls comprehensiveness, which row I-47 names); its change is the mean on the deleted
  input minus the mean on the original. The original input's answers are v0.5's evaluated validation predictions.
- I-47's "drop beyond the control's": (accuracy on the original minus accuracy with the evidence deleted) minus (accuracy
  on the original minus accuracy with the control deleted), and the same for the probability. I-75's rule reads the
  accuracy figure's estimate: below 0.05 (a value within 1e-12 of 0.05 is on the line, so not below), I-75 joins C.
- I-50: the question-only record keeps the state's two fields, with contexts an empty list. The readings are tested in
  the plan's order, the full input's first; "within 0.05" holds on the line. Each PubMedQA item is its own article.
- I-107's part (3): the pairs are the extractor's one-to-one matches (--matched: a CSV with the columns extracted_id and
  annotated_id, or JSON); the expected answers are EI's labels of the annotated prompts; the annotators' wording is
  v0.5's evaluated predictions on the test split; each pair's article is its annotated prompt's.
- A prompt that a prediction file lacks (the release writes an error instead of an answer when a prompt alone does not
  fit) is left out of every figure that needs it and counted, so I-104's share is over the drawn prompts the release
  answered (all 200 unless one failed); a pod file that holds a prompt its input lacks, or a label (other than -1)
  that differs from the input's expected answer, is refused.

This module runs alone, so that its tests run in a folder that holds nothing else of the project: it carries copies,
unchanged, of src/tasks/evidence_inference.py's article_text, article_parts, assemble, accepted and label_code, of
src/eval/metrics.py's log_loss, accuracy and macro_f1, and of src/eval/compare_session8.py's article_rows and
cluster_bootstrap. build checks the copies against the project's records: every record it reads must equal the cut that
its selection row gives from the raw text, and every record's label must be its accepted rows' answer.

Usage (from the project folder):
    python3 src/eval/checks_session11.py dois [--records FILE | --pmcid-list FILE]       (cloud workspace)
    python3 src/eval/checks_session11.py build [--max-seconds 150]                        (linked shell)
    python3 src/eval/checks_session11.py score [--matched FILE] [--resamples 1000]        (linked shell)
"""
import argparse
import bisect
import collections
import csv
import datetime as dt
import hashlib
import json
import random
import re
import string
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "data" / "processed"
CHECKS = PROCESSED / "session11" / "checks"
RAW = ROOT / "data" / "raw" / "evidence_inference"
S9 = PROCESSED / "session9"
PQA_TEST = PROCESSED / "public" / "pubmedqa_answer_test.jsonl"
DOIS = CHECKS / "ei_test_dois.json"
RECORDS_MANIFEST_S9 = ROOT / "results" / "fiorillo_v0_5" / "records_manifest.json"
RESULTS = ROOT / "results" / "session11"
PREDICTIONS = RESULTS / "predictions"
OUT_EI = RESULTS / "checks_ei.json"
OUT_PQA = RESULTS / "pubmedqa_title.json"
V05 = ROOT / "results" / "fiorillo_v0_5"
FULL_TEST = V05 / "predictions" / "s9_ei_wavg_evidence_effect_test.csv"
FULL_VALIDATION = V05 / "predictions" / "s9_ei_wavg_evidence_effect_validation.csv"
NONE_TEST = V05 / "checks_v05" / "s9_ei_wavg_none-raw_evidence_effect_test.csv"
PQA_FULL = ROOT / "results" / "fiorillo_v0_3" / "predictions" / "s7_b3_pubmedqa_answer_test.csv"
PQA_PRIOR = ROOT / "results" / "public_v0" / "predictions" / "prior_pubmedqa_answer_test.csv"
RELEASE = ROOT / "models" / "fiorillo_v0_5" / "release"

EI, PQA = "evidence_effect", "pubmedqa_answer"
SYSTEM_EI, SYSTEM_PQA = "s9_ei_wavg", "s7_b3"
EI_TEST_INPUTS = ("reversal", "pmcid", "doi", "abstract", "lower", "noparen")
EI_VALIDATION_INPUTS = ("deletion", "deletioncontrol")
PQA_INPUT = "question"
INPUTS = EI_TEST_INPUTS + EI_VALIDATION_INPUTS + (PQA_INPUT,)
GROUPS = (("reversal", ("reversal",)), ("pmcid", ("pmcid",)), ("doi", ("doi",)), ("abstract", ("abstract",)),
          ("lower", ("lower",)), ("noparen", ("noparen",)), ("deletion", ("deletion", "deletioncontrol")),
          ("question", ("question",)))
CHECK_OF = {"reversal": "I-104", "pmcid": "I-105", "doi": "I-105", "abstract": "I-106", "lower": "I-107 (1)",
            "noparen": "I-107 (2)", "deletion": "I-47", "deletioncontrol": "I-47", "question": "I-50"}
SOURCES_OF = {"reversal": ("long_test", "selection", "annotations"), "pmcid": ("long_test",),
              "doi": ("long_test", "dois"), "abstract": ("long_test", "selection"), "lower": ("long_test",),
              "noparen": ("long_test",), "deletion": ("long_validation", "clean_validation", "selection", "annotations"),
              "question": ("pqa_test",)}

SEED = 20261004
N_REVERSAL = 200
RESAMPLES = 1000
TIE = 1e-12  # a value within this of a reading's line counts as on it
LOG_FLOOR = 1e-300  # the floor of the probabilities before the log (calibrate_session9.py, the release)
EPS = 1e-12  # metrics.py's clip of the true answer's probability in the log loss
T_MIN, T_MAX = 0.1, 10.0  # calibration_family_cv.py's bounds on the temperature
PAIRS = (("higher", "lower"), ("greater", "smaller"), ("increased", "decreased"), ("more", "less"),
         ("improved", "worsened"), ("reduced", "elevated"))
LABEL_OF_CODE = {1: 0, -1: 1, 0: 2}  # EI's Label Code to the answer's index (src/tasks/evidence_inference.py)
SWAP_LABEL = {0: 1, 1: 0, 2: 2}  # src/tasks/ei_session9.py
ICO = ("intervention", "comparator", "outcome")

REVERSAL_HIGH, REVERSAL_LOW = 0.7, 0.3
FOLLOWS = "it follows the result sentence"
NOT_FOLLOWS = "it does not follow the result sentence"
PARTLY = "partly"
REVERSAL_RULE = ("the share of the drawn prompts whose answer on the rewritten input is the exchanged expected answer: at "
                 f"least 0.7, \"{FOLLOWS}\"; at most 0.3, \"{NOT_FOLLOWS}\"; otherwise \"{PARTLY}\" (registered)")
QUESTION_LINE = 0.05
FROM_QUESTION = "it answers from the question"
LITTLE = "the question alone gives little"
QUESTION_RULE = (f"macro-F1 with the question alone within 0.05 of the full input's: \"{FROM_QUESTION}\"; within 0.05 of "
                 f"the prior's: \"{LITTLE}\"; otherwise \"{PARTLY}\" (registered; tested in this order)")
I75_LINE = 0.05
I75_RULE = ("I-75 (an evidence term trained jointly) joins C only if I-47 finds that deleting the marked evidence lowers "
            "validation accuracy by less than 0.05 more than deleting random passages of the same length does "
            "(docs/prompt_session11.md, SESSION 12'S CANDIDATES)")
I75_JOINS = "I-75 joins C"
I75_NOT = "I-75 does not join C"
NOT_COMPUTED = "not computed"

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
UA = {"User-Agent": "fiorillo-session11-checks/1.0 (ed-decision-model)"}
TOOL = "fiorillo-session11"


# ---------------------------------------------------------------- small helpers

def now_utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rel(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)
    return path


def write_json(path, obj):
    return write_text(path, json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n")


def write_lines(path, lines):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(lines)
    tmp.replace(path)
    return path


def read_lines(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{rel(path)} does not exist")
    with open(path, encoding="utf-8", newline="") as f:
        return [line for line in f if line.strip()]


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def dump(rec):
    return json.dumps(rec, ensure_ascii=False) + "\n"


def one_hot(index, n):
    return [1.0 if i == index else 0.0 for i in range(n)]


def num(x):
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def pmcid_text(pmcid):
    """A PMCID with its "PMC" prefix ("PMC1234567"), from the records' digits or a written PMCID."""
    p = str(pmcid).strip()
    return "PMC" + p[3:] if p.upper().startswith("PMC") else "PMC" + p


def file_entry(path, rows=None):
    out = {"file": rel(path), "sha256": sha256_file(path)}
    if rows is not None:
        out["rows"] = int(rows)
    return out


# ---------------------------------------------------------------- EI's text (copied from src/tasks/evidence_inference.py)

BODY_RE = re.compile(r"(^|\n)BODY\.")
HEADER_RE = re.compile(r"(?m)^(BODY[^\n]*):[ \t]*$")
RESULTS_RE = re.compile(r"RESULT|FINDING|OUTCOME|EFFICAC|SAFETY|ADVERSE|TABLE|RESPONSE|END ?POINT", re.I)


def article_text(raw, pmcid):
    return (Path(raw) / f"annotations/txt_files/PMC{pmcid}.txt").read_text(encoding="utf-8")


def article_parts(text):
    """(prefix_text, passages): the title and abstract, stripped at their end; passages as (start, end, text, results)."""
    m = BODY_RE.search(text)
    body_start = (m.start() + len(m.group(1))) if m else len(text)
    heads = [(h.start(), h.group(1)) for h in HEADER_RE.finditer(text)]
    starts = [p for p, _ in heads]
    passages, pos = [], body_start
    for chunk in text[body_start:].split("\n\n"):
        stripped = chunk.strip()
        if stripped:
            start = pos + (len(chunk) - len(chunk.lstrip()))
            k = bisect.bisect_right(starts, start) - 1
            results = k >= 0 and bool(RESULTS_RE.search(heads[k][1]))
            passages.append((start, start + len(stripped), stripped, results))
        pos += len(chunk) + 2
    return text[:body_start].rstrip(), passages


def assemble(prefix_text, prefix_chars, passages, kept):
    return prefix_text[:prefix_chars] + "".join("\n\n" + passages[i][2] for i in sorted(kept))


def accepted(rows):
    return [r for r in rows if r["Valid Label"] == "True" and r["Valid Reasoning"] == "True" and r["Annotations"].strip()]


def label_code(codes):
    counts = collections.Counter(codes)
    top = max(counts.values())
    return min(c for c in counts if counts[c] == top)


# ---------------------------------------------------------------- metrics (copied from src/eval/metrics.py)

def log_loss(labels, probs):
    return float(np.mean(-np.log(np.clip(probs[np.arange(len(labels)), labels], EPS, None))))


def accuracy(labels, probs):
    return float(np.mean(probs.argmax(1) == labels))


def macro_f1(labels, probs):
    preds = probs.argmax(1)
    scores = []
    for c in sorted(set(labels.tolist()) | set(preds.tolist())):
        tp = np.sum((preds == c) & (labels == c))
        fp = np.sum((preds == c) & (labels != c))
        fn = np.sum((preds != c) & (labels == c))
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


# ---------------------------------------------------------------- resampling (copied from src/eval/compare_session8.py)

def article_rows(clusters):
    """The rows of each article, articles sorted by PMCID as text."""
    articles = sorted(set(clusters))
    rows = {a: [] for a in articles}
    for i, c in enumerate(clusters):
        rows[c].append(i)
    return [np.array(rows[a], dtype=np.int64) for a in articles]


def cluster_bootstrap(stat, rows_of, n, resamples=RESAMPLES, seed=SEED):
    """Estimate and 95 percent percentile interval of stat(row indices) over article resamples; non-finite values left out."""
    rng = np.random.default_rng(seed)
    first = np.atleast_1d(np.asarray(stat(np.arange(n)), dtype=float))
    m = len(rows_of)
    values = np.array([np.atleast_1d(np.asarray(stat(np.concatenate([rows_of[j] for j in rng.integers(0, m, m)])), dtype=float))
                       for _ in range(resamples)])
    low, high = np.full(len(first), np.nan), np.full(len(first), np.nan)
    for j in range(len(first)):
        v = values[:, j][np.isfinite(values[:, j])]
        if len(v):
            low[j], high[j] = np.percentile(v, [2.5, 97.5])
    return first, low, high


def resampled(stat, clusters, resamples=RESAMPLES, seed=SEED):
    """(estimate, low, high, articles) of stat over resamples of the rows' articles."""
    rows_of = article_rows(clusters)
    est, low, high = cluster_bootstrap(stat, rows_of, len(clusters), resamples, seed)
    return est, low, high, len(rows_of)


def interval(est, low, high):
    return {"estimate": num(est), "low": num(low), "high": num(high)}


# ---------------------------------------------------------------- dois (cloud workspace)

def http_get(url, data=None, tries=6):
    """The body of a GET (or a POST when data is given), retried with a growing pause."""
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read().decode("utf-8")
        except Exception as e:  # noqa: BLE001  (asked again after a pause)
            last = e
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed after {tries} tries: {url[:160]} ({last!r})")


def esummary(db, ids, fetch=http_get, batch=200, sleep=0.4):
    """{uid: summary} from E-utilities' esummary (JSON) for the IDs, 200 a request, by POST."""
    out = {}
    ids = list(ids)
    for i in range(0, len(ids), batch):
        data = urllib.parse.urlencode({"db": db, "id": ",".join(ids[i:i + batch]), "retmode": "json",
                                       "tool": TOOL}).encode()
        res = json.loads(fetch(EUTILS + "/esummary.fcgi", data)).get("result", {}) or {}
        for u in res.get("uids", []) or []:
            out[str(u)] = res.get(str(u)) or {}
        for u in ids[i:i + batch]:  # a uid the service could not summarize may come back outside "uids"
            if u not in out and isinstance(res.get(u), dict):
                out[u] = res[u]
        if sleep:
            time.sleep(sleep)
    return out


def article_ids(summary, kind):
    """The values of the summary's article identifiers of one type (case ignored), in its order."""
    return [str(a.get("value")).strip() for a in (summary.get("articleids") or [])
            if str(a.get("idtype") or "").lower() == kind and str(a.get("value") or "").strip()]


DOI_IN_ELOCATION = re.compile(r"doi:\s*(10\.\S+)", re.I)


def fetch_dois(pmcids, fetch=http_get, sleep=0.4):
    """{PMCID: {"pmid", "doi", ...}} for the PMCIDs, from PMC's summaries (the PMID) and PubMed's (the DOI), with the
    times the fetch started and finished."""
    pmcids = sorted({pmcid_text(p) for p in pmcids}, key=lambda p: int(p[3:]) if p[3:].isdigit() else 0)
    started = now_utc()
    pmc = esummary("pmc", [p[3:] for p in pmcids], fetch, sleep=sleep)
    out, pmid_of = {}, {}
    for p in pmcids:
        s = pmc.get(p[3:])
        if not s or s.get("error"):
            out[p] = {"pmid": None, "doi": None,
                      "reason": "PMC's summary of this PMCID was not found" + (f" ({s.get('error')})" if s else "")}
            continue
        pmids = [v for v in article_ids(s, "pmid") + article_ids(s, "pubmed") if v.isdigit() and int(v) > 0]
        if not pmids:
            out[p] = {"pmid": None, "doi": None, "reason": "PMC's summary links no PubMed record (no PMID)"}
            continue
        pmid_of[p] = pmids[0]
    pub = esummary("pubmed", sorted(set(pmid_of.values()), key=int), fetch, sleep=sleep)
    for p, pmid in pmid_of.items():
        s = pub.get(pmid)
        if not s or s.get("error"):
            out[p] = {"pmid": pmid, "doi": None, "reason": f"PubMed's summary of PMID {pmid} was not found"
                      + (f" ({s.get('error')})" if s else "")}
            continue
        others = [pmcid_text(v) for v in article_ids(s, "pmc")]
        if others and p not in others:
            out[p] = {"pmid": pmid, "doi": None,
                      "reason": f"PubMed's record of PMID {pmid} names another PMCID ({', '.join(others)})"}
            continue
        dois = article_ids(s, "doi")
        if dois:
            out[p] = {"pmid": pmid, "doi": dois[0], "field": "articleids"}
            continue
        m = DOI_IN_ELOCATION.search(str(s.get("elocationid") or ""))
        if m:
            out[p] = {"pmid": pmid, "doi": m.group(1).rstrip(".;,"), "field": "elocationid"}
        else:
            out[p] = {"pmid": pmid, "doi": None, "reason": "PubMed's record lists no DOI"}
    finished = now_utc()
    reasons = collections.Counter(v["reason"] for v in out.values() if not v.get("doi"))
    return {"plan": "docs/prompt_session11.md, THE CHECKS ON EI AND PUBMEDQA, I-105 (the DOI from PubMed)",
            "source": ("NCBI E-utilities: esummary of db pmc (each PMCID's PMID among its article identifiers), then of "
                       "db pubmed (the DOI among the record's article identifiers, else in its elocationid)"),
            "fetch_started_utc": started, "fetched_utc": finished, "articles": len(pmcids),
            "with_doi": sum(1 for v in out.values() if v.get("doi")),
            "without_doi": sum(1 for v in out.values() if not v.get("doi")),
            "reasons": dict(reasons.most_common()), "by_pmcid": {p: out[p] for p in pmcids}}


def pmcids_of_records(path):
    """The records' articles (group.pmcid), as PMCIDs with their prefix, in their first order."""
    seen = []
    for line in read_lines(path):
        p = pmcid_text(json.loads(line)["group"]["pmcid"])
        if p not in seen:
            seen.append(p)
    return seen


def run_dois(records=None, pmcid_list=None, out=DOIS, fetch=http_get, sleep=0.4):
    if pmcid_list:
        pmcids = [x.strip() for x in Path(pmcid_list).read_text(encoding="utf-8").split() if x.strip()]
    else:
        pmcids = pmcids_of_records(records or S9 / "long" / "evidence_effect_test.jsonl")
    got = fetch_dois(pmcids, fetch, sleep)
    got["pmcids_from"] = rel(pmcid_list) if pmcid_list else rel(records or S9 / "long" / "evidence_effect_test.jsonl")
    write_json(out, got)
    return got


def load_dois(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{rel(path)} does not exist: run the dois subcommand in the cloud workspace and copy the file "
                         "here first")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "by_pmcid" not in data:
        raise SystemExit(f"{rel(path)} holds no by_pmcid map")
    return data


# ---------------------------------------------------------------- the cut input and the evidence

def layout(raw_text, sel, parts=None):
    """The cut input that a selection row (prefix_chars, passages) gives from the article's text: its kept regions as
    (start, end, start in the cut text), the article's offsets for the first two; the cut text; the article's parts
    (article_parts of the text, or `parts` when given)."""
    prefix_text, passages = parts if parts is not None else article_parts(raw_text)
    pc, kept = int(sel["prefix_chars"]), sorted(int(i) for i in sel["passages"])
    regions, pos = [(0, pc, 0)], pc
    for i in kept:
        s, e, text, _ = passages[i]
        pos += 2
        regions.append((s, e, pos))
        pos += len(text)
    cut = assemble(prefix_text, pc, passages, kept)
    if len(cut) != pos:
        raise SystemExit("the cut text's length differs from its regions'")
    return {"regions": regions, "cut": cut, "prefix_text": prefix_text, "passages": passages, "prefix_chars": pc}


def region_of(span, regions):
    """The kept region (start, end, start in the cut text) that holds the span wholly, or None."""
    s, e = span
    for a, b, c in regions:
        if a <= s and e <= b:
            return a, b, c
    return None


def merge(spans):
    """Spans sorted, overlapping or touching ones merged."""
    out = []
    for s, e in sorted((int(s), int(e)) for s, e in spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def remove(text, intervals):
    """The text without the characters of the intervals."""
    pieces, last = [], 0
    for s, e in merge(intervals):
        pieces.append(text[last:s])
        last = e
    pieces.append(text[last:])
    return "".join(pieces)


WORD = re.compile(r"\w")


def is_word_char(ch):
    return bool(ch) and bool(WORD.match(ch))


def listed_regex(words):
    """The listed words and phrases, case ignored, at word boundaries (no \\w on either side), longest first; a phrase's
    words may be separated by any run of whitespace."""
    alts = sorted({" ".join(w.lower().split()) for w in words}, key=lambda w: (-len(w), w))
    body = "|".join(r"\s+".join(re.escape(p) for p in w.split(" ")) for w in alts)
    return re.compile(r"(?<!\w)(?:" + body + r")(?!\w)", re.IGNORECASE)


def opposites_of(pairs):
    out = {}
    for a, b in pairs:
        a, b = " ".join(a.lower().split()), " ".join(b.lower().split())
        out[a], out[b] = b, a
    return out


def in_case_of(src, repl):
    """repl in the case of src: all capitals, a capital first letter, or lower case."""
    letters = [c for c in src if c.isalpha()]
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def opposite(matched, opposites):
    return in_case_of(matched, opposites[" ".join(matched.lower().split())])


def copy_regex(text):
    """Occurrences of the exact text that are not inside a longer word."""
    pre = r"(?<!\w)" if is_word_char(text[:1]) else ""
    post = r"(?!\w)" if is_word_char(text[-1:]) else ""
    return re.compile(pre + re.escape(text) + post)


def reversal_plan(raw_text, regions, spans, pattern):
    """I-104's rule on one prompt: ({"sentence", "text", "offset", "word"}, None) when its evidence within the cut input
    holds exactly one listed word, else (None, the reason)."""
    covered = [sp for sp in spans if region_of(sp, regions)]
    if not covered:
        return None, "its annotated evidence does not lie wholly within the cut input"
    matches = list(pattern.finditer(raw_text))
    found, seen = [], set()
    for s, e in merge(covered):
        text = raw_text[s:e]
        if text in seen:
            continue
        seen.add(text)
        found += [(s, e, m) for m in matches if m.start() >= s and m.end() <= e]
    if not found:
        return None, "its evidence within the cut input holds none of the listed words"
    if len(found) > 1:
        return None, "its evidence within the cut input holds two or more matches of the listed words"
    s, e, m = found[0]
    return {"sentence": [s, e], "text": raw_text[s:e], "offset": m.start() - s, "word": m.group(0)}, None


def reverse_copies(cut, plan, at, opposites):
    """The cut text with the plan's word replaced by its opposite in every copy of the sentence (at: the annotated
    place's start in the cut text); returns (text, copies, copies changed)."""
    text, k, word = plan["text"], plan["offset"], plan["word"]
    if cut[at:at + len(text)] != text:
        raise SystemExit("the evidence sentence is not at its place in the cut input")
    starts = [m.start() for m in copy_regex(text).finditer(cut)]
    if at not in starts:
        starts = [p for p in starts if p + len(text) <= at or p >= at + len(text)] + [at]
    starts.sort()
    repl = opposite(word, opposites)
    pieces, last, changed = [], 0, 0
    for p in starts:
        w = p + k
        whole = not is_word_char(cut[w - 1:w] if w > 0 else "") and not is_word_char(cut[w + len(word):w + len(word) + 1])
        if cut[w:w + len(word)] != word or (p != at and not whole):
            continue
        pieces += [cut[last:w], repl]
        last = w + len(word)
        changed += 1
    pieces.append(cut[last:])
    return "".join(pieces), len(starts), changed


def exchanged(rec, article):
    """The record with the article given and the expected answer exchanged (0 and 1; 2 kept), as ei_session9.swapped
    exchanges the label, the target and group.accepted_labels."""
    out = json.loads(json.dumps(rec))
    out["state"]["article"] = article
    out["label"] = SWAP_LABEL[int(rec["label"])]
    out["target"] = one_hot(out["label"], 3)
    if "group" in out and "accepted_labels" in out["group"]:
        out["group"]["accepted_labels"] = sorted(SWAP_LABEL[int(x)] for x in rec["group"]["accepted_labels"])
    return out


def with_article(rec, article):
    out = json.loads(json.dumps(rec))
    out["state"]["article"] = article
    return out


# ---------------------------------------------------------------- the wording (I-107)

ASCII_PUNCT = set(string.punctuation)
PAREN_RE = re.compile(r"\([^()]*\)")


def is_punct(ch):
    return ch in ASCII_PUNCT or unicodedata.category(ch).startswith("P")


def lower_no_punct(text):
    """(1): lowercased, every punctuation character removed, whitespace collapsed."""
    return " ".join("".join(c for c in str(text).lower() if not is_punct(c)).split())


def no_parentheses(text):
    """(2): every balanced pair of round brackets and its text removed, innermost first; whitespace collapsed where
    something was removed; the text unchanged when it holds no pair."""
    text = str(text)
    out = text
    while True:
        nxt = PAREN_RE.sub(" ", out)
        if nxt == out:
            break
        out = nxt
    return text if out == text else " ".join(out.split())


def reworded(rec, fn):
    out = json.loads(json.dumps(rec))
    for k in ICO:
        out["state"][k] = fn(rec["state"][k])
    return out


# ---------------------------------------------------------------- the deletion (I-47)

def evidence_deletion(raw_text, spans, max_passes=10):
    """(the article without its evidence, the deleted intervals in the article's offsets, copies found beyond the marked
    spans): every marked span and every copy of a marked span's text (copy_regex) deleted, again on the result until no
    copy is left."""
    texts = sorted({raw_text[s:e] for s, e in spans if WORD.search(raw_text[s:e])})
    found = [(m.start(), m.end()) for t in texts for m in copy_regex(t).finditer(raw_text)]
    marked = merge(spans)
    beyond = sum(1 for s, e in found if not any(a < e and s < b for a, b in marked))
    deleted = merge(list(spans) + found)
    out = remove(raw_text, deleted)
    if not any(copy_regex(t).search(out) for t in texts):
        return out, deleted, beyond
    mask = bytearray(len(raw_text))  # a deletion joined text into a new copy: delete again, in the article's offsets
    for s, e in deleted:
        mask[s:e] = b"\x01" * (e - s)
    for _ in range(max_passes):
        idx = [i for i, d in enumerate(mask) if not d]
        cur = "".join(raw_text[i] for i in idx)
        hits = [(m.start(), m.end()) for t in texts for m in copy_regex(t).finditer(cur)]
        if not hits:
            runs, start = [], None
            for i, d in enumerate(mask):
                if d and start is None:
                    start = i
                if not d and start is not None:
                    runs.append((start, i))
                    start = None
            if start is not None:
                runs.append((start, len(mask)))
            return cur, runs, beyond
        beyond += len(hits)
        for s, e in hits:
            for j in range(s, e):
                mask[idx[j]] = 1
    raise SystemExit(f"a copy of the evidence was still left after {max_passes} passes")


def control_deletion(raw_text, passages, deleted, target, rng):
    """(the article with `target` characters of non-evidence passages deleted, the draw): the passages that hold no
    deleted character, in the order rng.sample(candidates, len(candidates)) gives; each deleted whole while the total
    stays at most the target, then the last characters of the next one, to reach the target exactly."""
    cands = [i for i, (s, e, _, _) in enumerate(passages) if not any(a < e and s < b for a, b in deleted)]
    order = rng.sample(cands, len(cands))
    cut, total, whole, partial = [], 0, [], None
    for i in order:
        if total >= target:
            break
        s, e = passages[i][0], passages[i][1]
        if total + (e - s) <= target:
            cut.append((s, e))
            whole.append(i)
            total += e - s
        else:
            rest = target - total
            cut.append((e - rest, e))
            partial = {"passage": i, "chars": rest}
            total = target
    return remove(raw_text, cut), {"candidates": len(cands), "whole": whole, "partial": partial, "chars": total,
                                   "shortfall": target - total}


# ---------------------------------------------------------------- build (the linked shell)

class Sources:
    """build's inputs, each read once when first needed."""

    def __init__(self, raw=RAW, s9=S9, pqa_test=PQA_TEST, dois=DOIS):
        s9 = Path(s9)
        self.raw = Path(raw)
        self.paths = {"long_test": s9 / "long" / "evidence_effect_test.jsonl",
                      "long_validation": s9 / "long" / "evidence_effect_validation.jsonl",
                      "clean_validation": s9 / "clean" / "evidence_effect_validation.jsonl",
                      "selection": s9 / "long" / "article_selection_long.jsonl",
                      "annotations": self.raw / "annotations" / "annotations_merged.csv",
                      "pqa_test": Path(pqa_test), "dois": Path(dois)}
        self._lines, self._texts, self._parts, self._evidence, self._selection, self._hash = {}, {}, {}, None, None, {}

    def sha256(self, key):
        if key not in self._hash:
            self._hash[key] = sha256_file(self.paths[key])
        return self._hash[key]

    def records(self, key):
        if key not in self._lines:
            self._lines[key] = [json.loads(line) for line in read_lines(self.paths[key])]
        return self._lines[key]

    @property
    def test(self):
        return self.records("long_test")

    @property
    def validation(self):
        return {r["id"]: r for r in self.records("long_validation")}

    @property
    def clean_ids(self):
        return [r["id"] for r in self.records("clean_validation")]

    @property
    def selection(self):
        if self._selection is None:
            self._selection = {}
            for line in read_lines(self.paths["selection"]):
                r = json.loads(line)
                self._selection[r["id"]] = r
        return self._selection

    def text(self, pmcid):
        p = str(pmcid).removeprefix("PMC")
        if p not in self._texts:
            self._texts[p] = article_text(self.raw, p)
        return self._texts[p]

    def parts(self, pmcid):
        """article_parts of the article's text, computed once."""
        p = str(pmcid).removeprefix("PMC")
        if p not in self._parts:
            self._parts[p] = article_parts(self.text(p))
        return self._parts[p]

    def evidence(self, rid):
        """{"codes", "spans"} of a record's prompt (ID evidence-<PromptID>)."""
        if self._evidence is None:
            want = {r["id"].split("-", 1)[1] for r in self.test}
            want |= {i.split("-", 1)[1] for i in self.clean_ids}
            self._evidence = read_evidence(self.raw, want)
        return self._evidence[rid.split("-", 1)[1]]

    def checked_layout(self, rec):
        """The record's cut input from the raw text and its selection row; refuses when the record's article differs
        from it or its label from the accepted rows' answer."""
        sel = self.selection.get(rec["id"])
        if sel is None or "skip" in sel:
            raise SystemExit(f"{rec['id']} has no kept selection in {rel(self.paths['selection'])}")
        pmcid = rec["group"]["pmcid"]
        lay = layout(self.text(pmcid), sel, self.parts(pmcid))
        if lay["cut"] != rec["state"]["article"]:
            raise SystemExit(f"{rec['id']}: the record's article differs from the cut its selection gives from the raw text")
        ev = self.evidence(rec["id"])
        if not ev["codes"] or LABEL_OF_CODE.get(label_code(ev["codes"])) != int(rec["label"]):
            raise SystemExit(f"{rec['id']}: the record's label differs from its accepted rows' answer")
        return lay


def read_evidence(raw, prompt_ids):
    """{PromptID: {"codes", "spans"}} from the accepted rows of annotations_merged.csv; a span is kept when its start is
    at least 0 and its end beyond its start."""
    want = {str(p) for p in prompt_ids}
    rows = collections.defaultdict(list)
    csv.field_size_limit(1 << 30)
    with open(Path(raw) / "annotations" / "annotations_merged.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["PromptID"] in want:
                rows[r["PromptID"]].append(r)
    out = {}
    for pid in want:
        acc = accepted(rows.get(pid, []))
        spans = []
        for r in acc:
            s, e = int(r["Evidence Start"]), int(r["Evidence End"])
            if s >= 0 and e > s:
                spans.append((s, e))
        out[pid] = {"codes": [int(r["Label Code"]) for r in acc], "spans": spans}
    return out


def build_reversal(src, n=N_REVERSAL, seed=SEED, pairs=PAIRS):
    pattern, opposites = listed_regex([w for p in pairs for w in p]), opposites_of(pairs)
    eligible, plans, reasons = [], {}, collections.Counter()
    for rec in src.test:
        lay = src.checked_layout(rec)
        if int(rec["label"]) not in (0, 1):
            reasons["labeled no significant difference"] += 1
            continue
        plan, why = reversal_plan(src.text(rec["group"]["pmcid"]), lay["regions"], src.evidence(rec["id"])["spans"],
                                  pattern)
        if plan is None:
            reasons[why] += 1
            continue
        eligible.append(rec["id"])
        plans[rec["id"]] = (plan, lay)
    drawn = random.Random(seed).sample(eligible, min(n, len(eligible)))
    chosen, lines, rewrites = set(drawn), [], {}
    for rec in src.test:
        if rec["id"] not in chosen:
            continue
        plan, lay = plans[rec["id"]]
        where = region_of(tuple(plan["sentence"]), lay["regions"])
        if where is None:
            raise SystemExit(f"{rec['id']}: its evidence sentence does not lie within one region of the cut input")
        a, _, c = where
        article, copies, changed = reverse_copies(lay["cut"], plan, c + plan["sentence"][0] - a, opposites)
        if changed < 1:
            raise SystemExit(f"{rec['id']}: no copy of its evidence sentence was changed")
        lines.append(dump(exchanged(rec, article)))
        rewrites[rec["id"]] = {"word": plan["word"], "replacement": opposite(plan["word"], opposites),
                               "copies": copies, "changed": changed}
    counts = {"test_prompts": len(src.test),
              "labeled_increased_or_decreased": sum(1 for r in src.test if int(r["label"]) in (0, 1)),
              "eligible": len(eligible), "drawn": len(drawn), "left_out": dict(reasons.most_common()),
              "copies_changed": sum(v["changed"] for v in rewrites.values()),
              "prompts_with_more_than_one_copy_changed": sum(1 for v in rewrites.values() if v["changed"] > 1)}
    draw = {"seed": seed, "method": ("random.Random(seed).sample over the eligible prompts' IDs in the records' order, "
                                     f"{n} of them (all if fewer)"),
            "pairs": [list(p) for p in pairs], "ids_in_draw_order": drawn, "rewrites": rewrites}
    if len(drawn) < n:
        counts["note"] = f"only {len(drawn)} prompts are eligible, fewer than {n}: all are drawn"
    return {"reversal": lines}, counts, draw


def build_identifiers(src):
    lines = [dump(with_article(rec, "PMCID: " + pmcid_text(rec["group"]["pmcid"]))) for rec in src.test]
    return {"pmcid": lines}, {"records": len(lines)}, None


def build_doi(src):
    data = load_dois(src.paths["dois"])
    dois = data["by_pmcid"]
    lines, out_prompts, out_articles, reasons = [], 0, set(), collections.Counter()
    for rec in src.test:
        p = pmcid_text(rec["group"]["pmcid"])
        entry = dois.get(p)
        if entry is None:
            raise SystemExit(f"{rel(src.paths['dois'])} lacks {p}: run dois again")
        if entry.get("doi"):
            lines.append(dump(with_article(rec, "DOI: " + str(entry["doi"]).strip())))
        else:
            out_prompts += 1
            out_articles.add(p)
            reasons[entry.get("reason") or "no DOI"] += 1
    return {"doi": lines}, {"records": len(lines), "left_out_no_doi": {"prompts": out_prompts,
                                                                         "articles": len(out_articles),
                                                                         "reasons_by_prompt": dict(reasons.most_common())},
                            "dois_file_fetched_utc": data.get("fetched_utc")}, None


def build_abstract(src):
    lines, no_body = [], set()
    for rec in src.test:
        text = src.text(rec["group"]["pmcid"])
        prefix, _ = src.parts(rec["group"]["pmcid"])
        sel = src.selection.get(rec["id"]) or {}
        if "prefix_chars" in sel and not rec["state"]["article"].startswith(prefix[:int(sel["prefix_chars"])]):
            raise SystemExit(f"{rec['id']}: the record's article does not begin with the raw text's title and abstract")
        if not BODY_RE.search(text):
            no_body.add(str(rec["group"]["pmcid"]))
        lines.append(dump(with_article(rec, prefix)))
    return {"abstract": lines}, {"records": len(lines), "articles_without_a_body_line": len(no_body)}, None


def build_wording(src, name, fn):
    lines, changed, texts, empty = [], 0, collections.Counter(), 0
    for rec in src.test:
        out = reworded(rec, fn)
        diff = [k for k in ICO if out["state"][k] != rec["state"][k]]
        changed += bool(diff)
        texts.update(diff)
        empty += sum(1 for k in ICO if not out["state"][k])
        lines.append(dump(out))
    return {name: lines}, {"records": len(lines), "prompts_changed": changed,
                           "texts_changed": {k: texts.get(k, 0) for k in ICO}, "texts_left_empty": empty}, None


def build_deletion(src, seed=SEED):
    rng = random.Random(seed)
    val = src.validation
    deletion, control, per, reasons = [], [], {}, collections.Counter()
    for rid in src.clean_ids:
        rec = val.get(rid)
        if rec is None:
            raise SystemExit(f"{rid} is in the clean validation records but not in the 6,144-token ones")
        lay = src.checked_layout(rec)
        spans = src.evidence(rid)["spans"]
        if not spans:
            reasons["no usable evidence offsets"] += 1
            continue
        if not any(region_of(sp, lay["regions"]) for sp in spans):
            reasons["its annotated evidence does not lie within the cut input"] += 1
            continue
        raw_text = src.text(rec["group"]["pmcid"])
        deleted_text, deleted, beyond = evidence_deletion(raw_text, spans)
        target = len(raw_text) - len(deleted_text)
        control_text, draw = control_deletion(raw_text, lay["passages"], deleted, target, rng)
        deletion.append(dump(with_article(rec, deleted_text)))
        control.append(dump(with_article(rec, control_text)))
        per[rid] = {"evidence_chars": target, "copies_beyond_the_marked_spans": beyond,
                    "control_candidates": draw["candidates"], "control_passages_whole": draw["whole"],
                    "control_partial": draw["partial"], "control_shortfall": draw["shortfall"]}
    counts = {"clean_validation_prompts": len(src.clean_ids), "eligible": len(deletion),
              "left_out": dict(reasons.most_common()),
              "evidence_chars": {"total": sum(v["evidence_chars"] for v in per.values()),
                                 "largest": max([v["evidence_chars"] for v in per.values()] or [0])},
              "prompts_with_copies_beyond_the_marked_spans": sum(1 for v in per.values() if v["copies_beyond_the_marked_spans"]),
              "control_shortfalls": sum(1 for v in per.values() if v["control_shortfall"])}
    draw = {"seed": seed, "method": ("one random.Random(seed) for the whole draw, the prompts in the clean file's order; each "
                                     "prompt's non-evidence passages ordered by rng.sample(candidates, len(candidates)); "
                                     "whole passages in that order, then the last characters of the next to reach the "
                                     "evidence's character count"),
            "per_prompt": per}
    return {"deletion": deletion, "deletioncontrol": control}, counts, draw


def question_record(rec):
    out = json.loads(json.dumps(rec))
    out["state"] = {"question": rec["state"]["question"], "contexts": []}
    return out


def build_question(src):
    lines = [dump(question_record(r)) for r in src.records("pqa_test")]
    return {"question": lines}, {"records": len(lines)}, None


def output_path(out, name):
    if name in EI_TEST_INPUTS:
        return Path(out) / name / f"{EI}_test.jsonl"
    if name in EI_VALIDATION_INPUTS:
        return Path(out) / name / f"{EI}_validation.jsonl"
    return Path(out) / name / f"{PQA}_test.jsonl"


def count_articles(lines, pqa=False):
    recs = [json.loads(line) for line in lines]
    return len(recs) if pqa else len({str(r["group"]["pmcid"]) for r in recs})


def check_session9(src, records_manifest):
    """Session 9's files against the SHA-256 that results/fiorillo_v0_5/records_manifest.json records, when present."""
    if records_manifest is None or not Path(records_manifest).exists():
        return {"checked": False, "note": "results/fiorillo_v0_5/records_manifest.json is not here; not checked"}
    want = json.loads(Path(records_manifest).read_text(encoding="utf-8")).get("sha256", {}).get("files", {})
    names = {"long_test": "long/evidence_effect_test.jsonl", "long_validation": "long/evidence_effect_validation.jsonl",
             "clean_validation": "clean/evidence_effect_validation.jsonl",
             "selection": "long/article_selection_long.jsonl"}
    out = {}
    for key, name in names.items():
        got = src.sha256(key)
        if want.get(name) and want[name] != got:
            raise SystemExit(f"{rel(src.paths[key])} has SHA-256 {got}, not session 9's {want[name]}")
        out[name] = {"sha256": got, "equal": want.get(name) == got if want.get(name) else None}
    return {"checked": True, "file": rel(records_manifest), "files": out}


def build(raw=RAW, s9=S9, pqa_test=PQA_TEST, dois=DOIS, out=CHECKS, records_manifest=RECORDS_MANIFEST_S9,
          max_seconds=150.0, force=False, n_reversal=N_REVERSAL, seed=SEED, pairs=PAIRS):
    """Every check input, one group at a time, and manifest.json after each; returns a summary of the run."""
    t0 = time.time()
    out = Path(out)
    src = Sources(raw, s9, pqa_test, dois)
    for key in ("long_test", "long_validation", "clean_validation", "selection", "annotations", "pqa_test"):
        if not src.paths[key].exists():
            raise SystemExit(f"{rel(src.paths[key])} does not exist")
    load_dois(src.paths["dois"])
    code = sha256_file(Path(__file__))
    params = {"n_reversal": n_reversal, "seed": seed, "pairs": [list(p) for p in pairs]}
    manifest_path = out / "manifest.json"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() and not force else {}
    manifest = {"plan": "docs/prompt_session11.md, THE CHECKS ON EI AND PUBMEDQA (I-104 to I-107, I-47, I-50)",
                "source": "src/eval/checks_session11.py build", "written_utc": now_utc(), "complete": False,
                "seed": seed, "code_sha256": code, "parameters": params,
                "session9_check": check_session9(src, records_manifest),
                "inputs": {rel(p): src.sha256(k) for k, p in src.paths.items()},
                "files": dict(old.get("files", {})), "counts": dict(old.get("counts", {})), "draws": dict(old.get("draws", {}))}
    builders = {"reversal": lambda: build_reversal(src, n_reversal, seed, pairs), "pmcid": lambda: build_identifiers(src),
                "doi": lambda: build_doi(src), "abstract": lambda: build_abstract(src),
                "lower": lambda: build_wording(src, "lower", lower_no_punct),
                "noparen": lambda: build_wording(src, "noparen", no_parentheses),
                "deletion": lambda: build_deletion(src, seed), "question": lambda: build_question(src)}
    built, skipped = [], []
    for group, names in GROUPS:
        fingerprint = sha256_text(json.dumps({"code": code, "params": params,
                                              "sources": {k: src.sha256(k) for k in SOURCES_OF[group]}}, sort_keys=True))
        entries = [manifest["files"].get(rel(output_path(out, n))) for n in names]
        if all(e and e.get("fingerprint") == fingerprint and output_path(out, n).exists()
               and sha256_file(output_path(out, n)) == e.get("sha256") for e, n in zip(entries, names)):
            skipped.append(group)
            continue
        if built and time.time() - t0 > max_seconds:
            write_json(manifest_path, manifest)
            summary = {"complete": False, "built_now": built, "skipped": skipped, "seconds": round(time.time() - t0, 1)}
            print(json.dumps(summary), flush=True)
            return summary
        files, counts, draw = builders[group]()
        for name in names:
            path = write_lines(output_path(out, name), files[name])
            manifest["files"][rel(path)] = {"input": name, "check": CHECK_OF[name], "sha256": sha256_file(path),
                                            "count": len(files[name]),
                                            "articles": count_articles(files[name], pqa=name == PQA_INPUT),
                                            "fingerprint": fingerprint}
        manifest["counts"][group] = counts
        if draw is not None:
            manifest["draws"][group] = draw
        manifest["written_utc"] = now_utc()
        write_json(manifest_path, manifest)
        built.append(group)
    manifest["complete"] = all(rel(output_path(out, n)) in manifest["files"] for n in INPUTS)
    manifest["written_utc"] = now_utc()
    write_json(manifest_path, manifest)
    summary = {"complete": manifest["complete"], "built_now": built, "skipped": skipped,
               "seconds": round(time.time() - t0, 1),
               "counts": {n: manifest["files"][rel(output_path(out, n))]["count"] for n in INPUTS}}
    print(json.dumps(summary), flush=True)
    return summary


# ---------------------------------------------------------------- score (the linked shell)

def read_prediction_file(path):
    """{id: (label, probabilities)} from session 4's prediction CSV (id,label,p0,p1,...)."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{rel(path)} does not exist")
    rows = read_csv(path)
    if not rows:
        raise SystemExit(f"{rel(path)} holds no rows")
    k = sum(1 for c in rows[0] if c.startswith("p") and c[1:].isdigit())
    out = {}
    for r in rows:
        if r["id"] in out:
            raise SystemExit(f"{rel(path)}: the ID {r['id']} appears twice")
        out[r["id"]] = (int(r["label"]), np.array([float(r[f"p{j}"]) for j in range(k)], dtype=np.float64))
    return out


def load_records(path, pqa=False):
    """A check input's IDs, expected answers and articles (group.pmcid as text; each PubMedQA item is its own)."""
    ids, labels, clusters = [], [], []
    for line in read_lines(path):
        r = json.loads(line)
        ids.append(r["id"])
        labels.append(int(r["label"]))
        clusters.append(r["id"] if pqa else str(r["group"]["pmcid"]))
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{rel(path)}: an ID appears twice")
    return {"path": Path(path), "ids": ids, "labels": np.array(labels, dtype=np.int64), "clusters": clusters}


def calibration_of(path):
    """The family and parameters of a calibration file (the release's form, or calibration_s7.json's chosen form)."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{rel(path)} does not exist")
    d = json.loads(path.read_text(encoding="utf-8"))
    if "family" in d and "params" in d:
        fam, params = d["family"], d["params"]
    else:
        fam = d["chosen"]
        params = d["families"][fam]["params"]
    return {"file": rel(path), "sha256": sha256_file(path), "family": fam, "params": params}


def calibrate(probs, cal):
    """The calibration applied to the logarithm of the probabilities floored at 1e-300: softmax(log p / T + b) for the
    temperature families (T = exp(params[0]) in [0.1, 10], b_0 = 0), calibration_family_cv.apply_family otherwise."""
    logp = np.log(np.maximum(np.asarray(probs, dtype=np.float64), LOG_FLOOR))
    fam = cal["family"]
    if fam in ("temperature", "temperature_intercepts"):
        params = [float(v) for v in np.atleast_1d(cal["params"])]
        k = logp.shape[1]
        if len(params) != (1 if fam == "temperature" else k):
            raise SystemExit(f"the {fam} family takes {1 if fam == 'temperature' else k} parameters, not {len(params)}")
        t = float(np.clip(np.exp(params[0]), T_MIN, T_MAX))
        b = np.zeros(k)
        if len(params) > 1:
            b[1:] = params[1:]
        z = logp / t + b
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)
    sys.path.insert(0, str(ROOT / "src" / "eval"))
    import calibration_family_cv as CFC  # only for a family other than the temperature ones

    return np.asarray(CFC.apply_family(fam, cal["params"], logp), dtype=np.float64)


def is_raw(path):
    return "-raw_" in Path(path).name


def aligned(rec, sources, cal=None):
    """The rows of the input `rec` that every file holds, and each file's probabilities on them, in the input's order.
    sources: [(path, own)], own True for a file the pod wrote for this input (it may hold no prompt the input lacks).
    Returns (rows, [probabilities], [how each was made], [prompts each file lacks])."""
    idset = set(rec["ids"])
    got, keeps = [], []
    for path, own in sources:
        g = read_prediction_file(path)
        if own:
            extra = [i for i in g if i not in idset]
            if extra:
                raise SystemExit(f"{rel(path)} holds {len(extra)} prompts that {rel(rec['path'])} lacks (the first: {extra[0]})")
        present = [j for j, i in enumerate(rec["ids"]) if i in g]
        bad = [rec["ids"][j] for j in present if g[rec["ids"][j]][0] not in (-1, int(rec["labels"][j]))]
        if bad:
            raise SystemExit(f"{rel(path)}: {len(bad)} expected answers differ from {rel(rec['path'])}'s (the first: {bad[0]})")
        got.append(g)
        keeps.append(set(present))
    rows = sorted(set.intersection(*keeps)) if keeps else []
    probs, how = [], []
    for (path, _), g in zip(sources, got):
        p = np.array([g[rec["ids"][j]][1] for j in rows], dtype=np.float64).reshape(len(rows), -1)
        if p.shape[1] != 3 and rows:
            raise SystemExit(f"{rel(path)}: {p.shape[1]} probability columns, not 3")
        if is_raw(path):
            if cal is None:
                raise SystemExit(f"{rel(path)} is raw and no calibration was given")
            if rows:
                p = calibrate(p, cal)
            how.append(f"raw, calibrated here with the release's calibration ({cal['family']}, {cal['file']})")
        else:
            how.append("as written (calibrated)")
        probs.append(p)
    missing = [len(rec["ids"]) - len(k) for k in keeps]
    return np.array(rows, dtype=np.int64), probs, how, missing


def side_by_side(labels, p_input, p_ref, clusters, resamples=RESAMPLES, seed=SEED):
    """macro-F1 and log loss on an input and on its reference for the same prompts, and input minus reference, each
    with its interval from the same article resamples."""
    def stat(idx):
        y = labels[idx]
        fa, fb = macro_f1(y, p_input[idx]), macro_f1(y, p_ref[idx])
        la, lb = log_loss(y, p_input[idx]), log_loss(y, p_ref[idx])
        return [fa, la, fb, lb, fa - fb, la - lb]
    est, low, high, arts = resampled(stat, clusters, resamples, seed)
    iv = [interval(est[j], low[j], high[j]) for j in range(6)]
    return {"n": int(len(labels)), "articles": int(arts), "input": {"macro_f1": iv[0], "log_loss": iv[1]},
            "reference": {"macro_f1": iv[2], "log_loss": iv[3]},
            "input_minus_reference": {"macro_f1": iv[4], "log_loss": iv[5]}}


def compare_input(rec, pred, ref, ref_name, cal, resamples=RESAMPLES, seed=SEED):
    """One input's figures beside its reference's, on the prompts both files answer."""
    if not Path(pred).exists():
        return {"not_scored": f"{rel(pred)} does not exist"}
    rows, (p_in, p_ref), how, missing = aligned(rec, [(pred, True), (ref, False)], cal)
    if not len(rows):
        return {"not_scored": "no prompt has an answer in both files"}
    block = side_by_side(rec["labels"][rows], p_in, p_ref, [rec["clusters"][j] for j in rows], resamples, seed)
    return {"records": file_entry(rec["path"], len(rec["ids"])), "predictions": dict(file_entry(pred), probabilities=how[0]),
            "reference_name": ref_name, "reference_predictions": dict(file_entry(ref), probabilities=how[1]),
            "left_out_unanswered": {"input": missing[0], "reference": missing[1]}, **block}


def reversal_reading(share):
    if share is None:
        return NOT_COMPUTED
    if share >= REVERSAL_HIGH - TIE:
        return FOLLOWS
    if share <= REVERSAL_LOW + TIE:
        return NOT_FOLLOWS
    return PARTLY


def question_reading(f1_question, f1_full, f1_prior):
    if f1_question is None or f1_full is None or f1_prior is None:
        return NOT_COMPUTED
    if abs(f1_question - f1_full) <= QUESTION_LINE + TIE:
        return FROM_QUESTION
    if abs(f1_question - f1_prior) <= QUESTION_LINE + TIE:
        return LITTLE
    return PARTLY


def i75_decision(beyond):
    """(the rule's condition holds, the decision) for the evidence deletion's accuracy drop beyond the control's."""
    if beyond is None:
        return None, NOT_COMPUTED
    holds = beyond < I75_LINE - TIE
    return holds, (I75_JOINS if holds else I75_NOT)


def score_reversal(rec, pred, cal, resamples=RESAMPLES, seed=SEED):
    if not Path(pred).exists():
        return {"not_scored": f"{rel(pred)} does not exist", "reading": NOT_COMPUTED, "rule": REVERSAL_RULE}
    rows, (p,), how, missing = aligned(rec, [(pred, True)], cal)
    if not len(rows):
        return {"not_scored": "no prompt has an answer", "reading": NOT_COMPUTED, "rule": REVERSAL_RULE}
    y = rec["labels"][rows]
    ans = p.argmax(1)
    follows = ans == y
    est, low, high, arts = resampled(lambda idx: [float(np.mean(follows[idx]))], [rec["clusters"][j] for j in rows],
                                     resamples, seed)
    share = num(est[0])
    original = np.array([SWAP_LABEL[int(v)] for v in y], dtype=np.int64)
    return {"records": file_entry(rec["path"], len(rec["ids"])), "predictions": dict(file_entry(pred), probabilities=how[0]),
            "drawn": len(rec["ids"]), "n": int(len(rows)), "articles": int(arts), "left_out_unanswered": missing[0],
            "share_following": dict(interval(est[0], low[0], high[0]), count=int(follows.sum()), of=int(len(rows))),
            "answers": {"the exchanged expected answer": int(np.sum(ans == y)),
                        "the original expected answer": int(np.sum(ans == original)),
                        "no significant difference": int(np.sum(ans == 2))},
            "reading": reversal_reading(share), "rule": REVERSAL_RULE,
            "read_from": "the share following, its estimate, over the drawn prompts the release answered"}


def score_deletion(rec_del, rec_ctl, pred_del, pred_ctl, original, cal, resamples=RESAMPLES, seed=SEED):
    if rec_del["ids"] != rec_ctl["ids"] or not np.array_equal(rec_del["labels"], rec_ctl["labels"]):
        raise SystemExit("the deletion and control inputs do not hold the same prompts in the same order")
    absent = [rel(p) for p in (pred_del, pred_ctl, original) if not Path(p).exists()]
    if absent:
        return {"not_scored": f"{', '.join(absent)} does not exist", "i75": {"rule": I75_RULE, "decision": NOT_COMPUTED}}
    rows, (p_o, p_d), how, missing = aligned(rec_del, [(original, False), (pred_del, True)], cal)
    rows_c, (p_c_all,), how_c, missing_c = aligned(rec_ctl, [(pred_ctl, True)], cal)
    answered_c = set(rows_c.tolist())
    both = [j for j in rows.tolist() if j in answered_c]
    pos, pos_c = {j: k for k, j in enumerate(rows.tolist())}, {j: k for k, j in enumerate(rows_c.tolist())}
    if not both:
        return {"not_scored": "no prompt has an answer in all three files", "i75": {"rule": I75_RULE, "decision": NOT_COMPUTED}}
    p_o, p_d = p_o[[pos[j] for j in both]], p_d[[pos[j] for j in both]]
    p_c = p_c_all[[pos_c[j] for j in both]]
    y = rec_del["labels"][both]
    predicted = p_o.argmax(1)
    r = np.arange(len(both))
    q_o, q_d, q_c = p_o[r, predicted], p_d[r, predicted], p_c[r, predicted]

    def stat(idx):
        yy = y[idx]
        a_o, a_d, a_c = accuracy(yy, p_o[idx]), accuracy(yy, p_d[idx]), accuracy(yy, p_c[idx])
        m_o, m_d, m_c = float(np.mean(q_o[idx])), float(np.mean(q_d[idx])), float(np.mean(q_c[idx]))
        return [a_o, a_d, a_c, a_d - a_o, a_c - a_o, m_o, m_d, m_c, m_d - m_o, m_c - m_o,
                (a_o - a_d) - (a_o - a_c), (m_o - m_d) - (m_o - m_c)]
    est, low, high, arts = resampled(stat, [rec_del["clusters"][j] for j in both], resamples, seed)
    iv = [interval(est[j], low[j], high[j]) for j in range(12)]
    holds, decision = i75_decision(num(est[10]))
    return {"records": {"deletion": file_entry(rec_del["path"], len(rec_del["ids"])),
                        "deletioncontrol": file_entry(rec_ctl["path"], len(rec_ctl["ids"]))},
            "n": len(both), "articles": int(arts),
            "left_out_unanswered": {"original": missing[0], "deletion": missing[1], "deletioncontrol": missing_c[0]},
            "original": dict(file_entry(original), probabilities=how[0], accuracy=iv[0], predicted_answer_probability=iv[5]),
            "deletion": dict(file_entry(pred_del), probabilities=how[1], accuracy=iv[1], accuracy_change=iv[3],
                             predicted_answer_probability=iv[6], predicted_answer_probability_change=iv[8]),
            "deletioncontrol": dict(file_entry(pred_ctl), probabilities=how_c[0], accuracy=iv[2], accuracy_change=iv[4],
                                    predicted_answer_probability=iv[7], predicted_answer_probability_change=iv[9]),
            "evidence_drop_beyond_control": {"accuracy": iv[10], "predicted_answer_probability": iv[11]},
            "definitions": {"change": "the figure on the deleted input minus the figure on the original input",
                            "predicted_answer_probability": ("the mean, over the prompts, of the probability of the answer "
                                                             "v0.5 predicts on the original input (ERASER's "
                                                             "comprehensiveness, row I-47)"),
                            "drop_beyond_control": ("(original minus evidence deleted) minus (original minus control "
                                                    "deleted)")},
            "i75": {"rule": I75_RULE, "read_from": "the accuracy drop beyond the control's, its estimate",
                    "value": num(est[10]), "line": I75_LINE, "condition_holds": holds, "decision": decision}}


def read_matched(path):
    """The extractor's matched pairs [(extracted ID, annotated ID)]: a CSV with the columns extracted_id and
    annotated_id, or JSON (a list of pairs, of objects with those keys, or such a list under "matched" or "pairs")."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{rel(path)} does not exist")
    if path.suffix.lower() == ".csv":
        return [(r["extracted_id"], r["annotated_id"]) for r in read_csv(path)]
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("matched", data.get("pairs"))
    if not isinstance(data, list):
        raise SystemExit(f"{rel(path)} holds no list of matched pairs")
    return [(d["extracted_id"], d["annotated_id"]) if isinstance(d, dict) else (d[0], d[1]) for d in data]


def article_of_extracted(eid):
    """The article of an extracted prompt's ID (ex11-<PMCID>-<k>), as the records write it (digits)."""
    parts = str(eid).split("-")
    return "-".join(parts[1:-1]).removeprefix("PMC") if len(parts) >= 3 else str(eid)


def extracted_wording(pairs, extracted, annotated, cal=None, clusters_of=None, resamples=RESAMPLES, seed=SEED):
    """I-107's part (3): v0.5's macro-F1 and log loss on the extractor's matched prompts in the extractor's wording
    (extracted: its predictions on the extracted prompts) beside the same prompts in the annotators' wording
    (annotated: its predictions on EI's test prompts), against EI's labels (annotated's label column), with intervals
    from article resamples (articles from clusters_of[annotated ID], else from the extracted ID). pairs: the matching's
    one-to-one [(extracted ID, annotated ID)]; the matching itself is extractor_session11.py's."""
    pairs = [(str(e), str(a)) for e, a in pairs]
    if len({e for e, _ in pairs}) != len(pairs) or len({a for _, a in pairs}) != len(pairs):
        raise SystemExit("the matched pairs are not one to one")
    ex, an = read_prediction_file(extracted), read_prediction_file(annotated)
    kept = [(e, a) for e, a in pairs if e in ex and a in an]
    out = {"matched": len(pairs), "left_out_unanswered": len(pairs) - len(kept),
           "extracted_predictions": file_entry(extracted), "annotated_predictions": file_entry(annotated)}
    if not kept:
        return dict(out, not_scored="no matched prompt has an answer in both files")
    y = np.array([an[a][0] for _, a in kept], dtype=np.int64)
    if np.any((y < 0) | (y > 2)):
        raise SystemExit(f"{rel(annotated)}: an expected answer is not 0, 1 or 2")
    pe = np.array([ex[e][1] for e, _ in kept], dtype=np.float64)
    pa = np.array([an[a][1] for _, a in kept], dtype=np.float64)
    for path, name in ((extracted, "pe"), (annotated, "pa")):
        if is_raw(path):
            if cal is None:
                raise SystemExit(f"{rel(path)} is raw and no calibration was given")
            if name == "pe":
                pe = calibrate(pe, cal)
            else:
                pa = calibrate(pa, cal)
    clusters = [str(clusters_of[a]) if clusters_of and a in clusters_of else article_of_extracted(e) for e, a in kept]
    block = side_by_side(y, pe, pa, clusters, resamples, seed)
    return dict(out, n=block["n"], articles=block["articles"], extractor_wording=block["input"],
                annotators_wording=block["reference"], extractor_minus_annotators=block["input_minus_reference"])


def score_question(rec, pred, full, prior, cal, resamples=RESAMPLES, seed=SEED):
    absent = [rel(p) for p in (pred, full, prior) if not Path(p).exists()]
    if absent:
        return {"not_scored": f"{', '.join(absent)} does not exist", "reading": NOT_COMPUTED, "rule": QUESTION_RULE}
    rows, (pq, pf, pp), how, missing = aligned(rec, [(pred, True), (full, False), (prior, False)], cal)
    if not len(rows):
        return {"not_scored": "no item has an answer in all three files", "reading": NOT_COMPUTED, "rule": QUESTION_RULE}
    y = rec["labels"][rows]

    def stat(idx):
        yy = y[idx]
        f = [macro_f1(yy, p[idx]) for p in (pq, pf, pp)]
        ll = [log_loss(yy, p[idx]) for p in (pq, pf, pp)]
        return [f[0], ll[0], f[1], ll[1], f[2], ll[2], f[0] - f[1], ll[0] - ll[1], f[0] - f[2], ll[0] - ll[2]]
    est, low, high, arts = resampled(stat, [rec["clusters"][j] for j in rows], resamples, seed)
    iv = [interval(est[j], low[j], high[j]) for j in range(10)]
    f_q, f_f, f_p = num(est[0]), num(est[2]), num(est[4])
    return {"records": file_entry(rec["path"], len(rec["ids"])), "n": int(len(rows)), "articles": int(arts),
            "left_out_unanswered": {"question": missing[0], "full_input": missing[1], "prior": missing[2]},
            "question": dict(file_entry(pred), probabilities=how[0], macro_f1=iv[0], log_loss=iv[1]),
            "full_input": dict(file_entry(full), probabilities=how[1], macro_f1=iv[2], log_loss=iv[3]),
            "prior": dict(file_entry(prior), probabilities=how[2], macro_f1=iv[4], log_loss=iv[5]),
            "question_minus_full_input": {"macro_f1": iv[6], "log_loss": iv[7]},
            "question_minus_prior": {"macro_f1": iv[8], "log_loss": iv[9]},
            "reading": question_reading(f_q, f_f, f_p), "rule": QUESTION_RULE,
            "read_from": "the macro-F1 estimates: |question minus full input| and |question minus prior|, each against 0.05",
            "distances": {"from_full_input": None if f_q is None or f_f is None else abs(f_q - f_f),
                          "from_prior": None if f_q is None or f_p is None else abs(f_q - f_p)}}


def settings(resamples, seed):
    return {"resamples": resamples, "seed": seed, "interval": "95 percent, percentile",
            "resampling": ("numpy's default_rng(seed); articles (group.pmcid for EI, each item for PubMedQA) sorted as text, "
                           "every prompt of a drawn article kept (compare_session8.py's article_rows and cluster_bootstrap, "
                           "as session 9's reading checks resampled); an input, its reference and their difference on the "
                           "same draws"),
            "answer": "the argmax of the calibrated probabilities", "line_tolerance": TIE,
            "metrics": "src/eval/metrics.py's macro_f1 (the classes present in the labels or the answers) and log_loss "
                       "(the true answer's probability clipped at 1e-12)",
            "figures": "descriptive"}


def score(checks=CHECKS, predictions=PREDICTIONS, full_test=FULL_TEST, none_test=NONE_TEST,
          full_validation=FULL_VALIDATION, pqa_full=PQA_FULL, pqa_prior=PQA_PRIOR, release=RELEASE, matched=None,
          extracted=None, annotated=None, out_ei=OUT_EI, out_pqa=OUT_PQA, resamples=RESAMPLES, seed=SEED):
    """checks_ei.json and pubmedqa_title.json; returns both."""
    checks, predictions, release = Path(checks), Path(predictions), Path(release)
    cal_ei = calibration_of(release / EI / "calibration.json")
    cal_pqa = calibration_of(release / PQA / "calibration.json")
    for p in (full_test, none_test, full_validation):
        if not Path(p).exists():
            raise SystemExit(f"{rel(p)} does not exist: a reference is missing")
    rec = {n: load_records(output_path(checks, n), pqa=n == PQA_INPUT) for n in INPUTS}

    def pred(name):
        split = "validation" if name in EI_VALIDATION_INPUTS else "test"
        if name == PQA_INPUT:
            return predictions / f"{SYSTEM_PQA}_{name}_{PQA}_test.csv"
        return predictions / f"{SYSTEM_EI}_{name}_{EI}_{split}.csv"

    i104 = score_reversal(rec["reversal"], pred("reversal"), cal_ei, resamples, seed)
    i105 = {n: compare_input(rec[n], pred(n), none_test, "no article (session 9's checks_v05 none input)", cal_ei,
                             resamples, seed) for n in ("pmcid", "doi")}
    with_doi = set(rec["doi"]["ids"])
    left = {k for k, i in enumerate(rec["pmcid"]["ids"]) if i not in with_doi}
    i105["doi"]["left_out_no_doi"] = {"prompts": len(left),
                                      "articles": len({rec["pmcid"]["clusters"][k] for k in left})}
    i106 = {"abstract": compare_input(rec["abstract"], pred("abstract"), full_test, "the full article (v0.5's evaluated "
                                      "predictions)", cal_ei, resamples, seed)}
    i107 = {n: compare_input(rec[n], pred(n), full_test, "the original wording (v0.5's evaluated predictions)", cal_ei,
                             resamples, seed) for n in ("lower", "noparen")}
    if matched:
        ex_path = Path(extracted) if extracted else predictions / f"{SYSTEM_EI}_extracted_{EI}_test.csv"
        an_path = Path(annotated) if annotated else Path(full_test)
        clusters_of = dict(zip(rec["pmcid"]["ids"], rec["pmcid"]["clusters"]))
        i107["extracted"] = (extracted_wording(read_matched(matched), ex_path, an_path, cal_ei, clusters_of, resamples, seed)
                             if ex_path.exists() else {"not_scored": f"{rel(ex_path)} does not exist"})
        i107["extracted"]["matched_pairs"] = file_entry(matched)
    else:
        i107["extracted"] = {"not_scored": ("no matched pairs were given (--matched); THE EXTRACTOR CHECK's match gives "
                                            "them, and extracted_wording() scores them")}
    i47 = score_deletion(rec["deletion"], rec["deletioncontrol"], pred("deletion"), pred("deletioncontrol"),
                         full_validation, cal_ei, resamples, seed)
    manifest = checks / "manifest.json"
    ei = {"plan": "docs/prompt_session11.md, THE CHECKS ON EI AND PUBMEDQA (I-104 to I-107, I-47)",
          "written_utc": now_utc(), "source": "src/eval/checks_session11.py score",
          "system": f"v0.5's EI specialist ({SYSTEM_EI}) as the release runs it, with its calibration",
          "settings": settings(resamples, seed),
          "calibration": {"evidence_effect": cal_ei,
                          "applied_to": "every file whose name marks it raw; the pod's files are the release's output"},
          "check_inputs_manifest": file_entry(manifest) if manifest.exists() else None,
          "I-104": i104, "I-105": i105, "I-106": i106, "I-107": i107, "I-47": i47,
          "notes": ["I-104's readings are registered (THE REGISTRATION); I-105 to I-107 and I-47 are descriptive, with no "
                    "reading registered; I-47 decides I-75 for session 12 by the rule stated beside it.",
                    "I-107 narrows row I-107: synonyms and word order by hand are not built (the plan's OUT OF SCOPE).",
                    "EI's test split was read before (v0.4's bar, v0.5's bar and session 9's reading checks) and is read "
                    "again by these checks."]}
    write_json(out_ei, ei)
    i50 = score_question(rec[PQA_INPUT], pred(PQA_INPUT), pqa_full, pqa_prior, cal_pqa, resamples, seed)
    pqa = {"plan": "docs/prompt_session11.md, THE CHECKS ON EI AND PUBMEDQA (I-50)", "written_utc": now_utc(),
           "source": "src/eval/checks_session11.py score",
           "system": f"{SYSTEM_PQA} as the release runs it, with its PubMedQA calibration",
           "settings": settings(resamples, seed),
           "calibration": {"pubmedqa_answer": cal_pqa, "applied_to": "every file whose name marks it raw"},
           "I-50": i50,
           "notes": ["I-50's reading is registered (THE REGISTRATION).",
                     "The prior is session 4's: every item given the training split's answer shares."]}
    write_json(out_pqa, pqa)
    summary = {"written": [rel(out_ei), rel(out_pqa)], "I-104": i104.get("reading"),
               "I-104_share": (i104.get("share_following") or {}).get("estimate"),
               "I-47_I-75": (i47.get("i75") or {}).get("decision"), "I-50": i50.get("reading")}
    print(json.dumps(summary, indent=1), flush=True)
    return ei, pqa


# ---------------------------------------------------------------- command line

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dois", help="(cloud workspace) each EI test article's DOI from PubMed")
    d.add_argument("--records", type=Path, default=S9 / "long" / "evidence_effect_test.jsonl",
                   help="records whose group.pmcid name the articles (default session 9's 6,144-token test records)")
    d.add_argument("--pmcid-list", type=Path, default=None, help="instead of --records: one PMCID a line")
    d.add_argument("--out", type=Path, default=DOIS)
    b = sub.add_parser("build", help="(linked shell) the check inputs and checks/manifest.json")
    b.add_argument("--raw", type=Path, default=RAW)
    b.add_argument("--s9", type=Path, default=S9, help="data/processed/session9")
    b.add_argument("--pqa-test", type=Path, default=PQA_TEST)
    b.add_argument("--dois", type=Path, default=DOIS)
    b.add_argument("--out", type=Path, default=CHECKS)
    b.add_argument("--records-manifest", type=Path, default=RECORDS_MANIFEST_S9)
    b.add_argument("--max-seconds", type=float, default=150.0)
    b.add_argument("--force", action="store_true", help="build every input again")
    s = sub.add_parser("score", help="(linked shell) checks_ei.json and pubmedqa_title.json")
    s.add_argument("--checks", type=Path, default=CHECKS)
    s.add_argument("--predictions", type=Path, default=PREDICTIONS)
    s.add_argument("--full-test", type=Path, default=FULL_TEST)
    s.add_argument("--none-test", type=Path, default=NONE_TEST)
    s.add_argument("--full-validation", type=Path, default=FULL_VALIDATION)
    s.add_argument("--pqa-full", type=Path, default=PQA_FULL)
    s.add_argument("--pqa-prior", type=Path, default=PQA_PRIOR)
    s.add_argument("--release", type=Path, default=RELEASE)
    s.add_argument("--matched", type=Path, default=None, help="the extractor's matched pairs (I-107's part (3))")
    s.add_argument("--extracted", type=Path, default=None,
                   help="v0.5 on the extracted prompts (default <predictions>/s9_ei_wavg_extracted_evidence_effect_test.csv)")
    s.add_argument("--annotated", type=Path, default=None, help="v0.5 in the annotators' wording (default --full-test)")
    s.add_argument("--out-ei", type=Path, default=OUT_EI)
    s.add_argument("--out-pqa", type=Path, default=OUT_PQA)
    s.add_argument("--resamples", type=int, default=RESAMPLES)
    a = parser.parse_args(argv)
    if a.cmd == "dois":
        got = run_dois(a.records, a.pmcid_list, a.out)
        print(json.dumps({k: got[k] for k in ("fetched_utc", "articles", "with_doi", "without_doi", "reasons")}, indent=1))
    elif a.cmd == "build":
        summary = build(a.raw, a.s9, a.pqa_test, a.dois, a.out, a.records_manifest, a.max_seconds, a.force)
        return 0 if summary["complete"] else 4
    else:
        if a.resamples < 1:
            parser.error("--resamples must be at least 1")
        score(a.checks, a.predictions, a.full_test, a.none_test, a.full_validation, a.pqa_full, a.pqa_prior, a.release,
              a.matched, a.extracted, a.annotated, a.out_ei, a.out_pqa, a.resamples)
    return 0


if __name__ == "__main__":
    sys.exit(main())
