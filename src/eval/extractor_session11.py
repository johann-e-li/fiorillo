"""Session 11's check of the extractor that session 13's box will serve (docs/prompt_session11.md: THE EXTRACTOR CHECK, I-103
with I-107; DECISIONS 8; THE POD's extractor stage; steps 6 and 8).

Subcommands (run from the project folder; ROOT is the folder two levels above this file):
  extract --part inputs     (the linked shell, before the pod; no tokenizer) data/processed/session11/extractor/
                            articles.jsonl, each of EI's 333 test articles' PMCID and the text the extractor reads (its
                            title and abstract, then its results passages in order), not yet cut; and whole_articles.jsonl,
                            each article's whole text, which v0.5 reads with the extracted prompts.
  extract --part generate   (the pod, stage extractor) Qwen3-4B-Instruct-2507 at its pinned revision on each article, the
                            input cut to 8,192 tokens with the model's own tokenizer: results/session11/pod/
                            extractor_outputs.jsonl (each article's raw output, its parse and its seconds, written article
                            by article, so a run that stops continues where it stopped) and, once every article is done,
                            results/session11/pod/extracted_prompts.jsonl (the records v0.5 answers, ID ex11-<PMCID>-<k>).
  extract --part timing     (the pod, after the release answered the extracted prompts) results/session11/pod/
                            extracted_timing.json: the extractor's seconds per article beside v0.5's seconds per extracted
                            prompt (from the chunk times scripts/pod_session11.sh records), with the pod's GPU and versions.
  match                     (the linked shell, step 8) each article's extracted prompts matched one to one to its annotated
                            prompts: results/session11/extractor.json, its "match" part (every assigned pair with its three
                            word F1 scores and whether it counts as matched).
  score                     (the linked shell, step 8) recall over the 1,218 annotated prompts, the share of extracted
                            prompts matched (not a precision), v0.5's macro-F1 and log loss on the matched prompts in the
                            extractor's wording beside the same prompts in the annotators' wording, the pass criterion for
                            session 13's box, the extraction's counts and the times: extractor.json's "score" part.

Fixed by the plan: Qwen/Qwen3-4B-Instruct-2507 at revision cdbee75f17c01a7cc42f958dc650907174af0554, greedy, at most 1,024
new tokens, bfloat16; the instruction INSTRUCTION, word for word; the text cut to 8,192 tokens of input; the output parsed
as JSON, an article whose output does not parse giving no prompts and being counted; the matching by scipy's
linear_sum_assignment on the mean of the three word F1 scores (lowercased, STOP of src/tasks/evidence_inference.py
removed), a pair matched when each of its three F1 scores is at least 0.5; the pass criterion: recall at least 0.50, and
v0.5's macro-F1 on the matched prompts in the extractor's wording within 0.05 of the same prompts in the annotators'
wording.

How the plan's open points are read here:
- The 333 articles are the PMCIDs of data/processed/session8/evidence_effect_test.jsonl (checked first against the SHA-256
  that FIXED INPUTS gives), in numeric order; a PMCID is written "PMC<digits>" in every file and ID this module writes.
- The text the extractor reads comes from EI's raw text of the article (data/raw/evidence_inference/annotations/
  txt_files/PMC<digits>.txt, read whole), split by evidence_inference.article_parts: the title and abstract (the text
  before the first line that begins with "BODY.", stripped at its end), then every passage whose section heading matches
  RESULTS_RE, in the article's order, each after a blank line (evidence_inference.assemble's form). An article with no
  results passage gives its title and abstract alone; it is counted.
- The instruction and the text form one user message: the instruction word for word, a blank line, then the text. No
  system message is added. The model's chat template renders it with its generation prompt (apply_chat_template with
  tokenize=False and add_generation_prompt=True), and the rendered text is tokenized without adding special tokens.
- "Cut to 8,192 tokens of input" is read as the whole input the model reads (the template, the instruction and the text)
  being at most 8,192 tokens. When it is longer, the text is cut from its end to the longest prefix, in characters, whose
  rendered input fits, found by the binary search with which evidence_inference.select_one cuts a title and abstract.
  The cut is made on the pod with the model's own tokenizer, so the linked shell needs no tokenizer: articles.jsonl holds
  the uncut text, and extractor_outputs.jsonl records each input's tokens and whether it was cut.
- Greedy is do_sample False with one beam and a repetition penalty of 1.0 (the model's own sampling settings, a
  temperature, top_p and top_k, are switched off); at most 1,024 new tokens; the model's end-of-turn tokens end an
  output; bfloat16 on the GPU (cuda), with the attention implementation "sdpa", as the release loads its base.
- An output is parsed as JSON after its spaces at both ends are stripped; when that fails and the output holds a fenced
  code block (three backticks, an optional language name, the block, three backticks), the first such block is parsed.
  An output that parses gives prompts only when it is a JSON array: each element that is an object whose intervention,
  comparator and outcome are strings, non-empty once spaces are stripped, becomes a prompt with its three texts exactly
  as written (other keys are ignored); every other element is left out and counted with its reason. An output that does
  not parse, and an output that parses to anything but an array, give no prompts and are counted, apart.
- k numbers an article's prompts from 1 in the output's order, over the elements that became prompts; each prompt's place
  in the output's array is kept as item_index. No duplicate is removed (the matching is one to one).
- The seconds per article run from the start of the cut to the parsed output (the GPU synchronized before the clock is
  read), with the generation's seconds alone beside them. v0.5's seconds per extracted prompt are each chunk's wall time
  divided by its prompts, the release's own loading of its models included (the release is run unchanged, one process a
  chunk), and the total over all chunks divided by all prompts.
- Word F1: the words are the lowercase letter-and-digit runs of evidence_inference.WORD_RE with the words of STOP removed
  (one-character words are kept, since the plan names only lowercasing and STOP); F1 is computed on the words as bags, as
  SQuAD computes it; two texts with no words give 1, one text with none gives 0.
- The assignment is made within each article, on the matrix of mean F1 (extracted prompts in k's order by annotated
  prompts in the records' order), maximized. Every assigned pair is kept with its scores; it counts as matched when each
  of its three F1 scores is at least 0.5. An assigned pair below that is not matched, and its two prompts are not offered
  to other pairs (the plan assigns on the mean and then applies the threshold).
- Recall is the matched annotated prompts over all 1,218 annotated test prompts; the matched share is the matched
  extracted prompts over all extracted prompts.
- v0.5 in the extractor's wording: results/session11/predictions/s9_ei_wavg_extracted_evidence_effect_test.csv (the release
  on each extracted prompt with its article's whole text, as the release cuts it). In the annotators' wording: v0.5's
  evaluated, calibrated predictions, results/fiorillo_v0_5/predictions/s9_ei_wavg_evidence_effect_test.csv, on the same
  pairs. Both against EI's label of the annotated prompt (the records' label, checked against the evaluated file's). A
  matched pair whose extracted prompt the release answered with an error has no row in the extracted file; it is left out
  of both wordings and counted. Macro-F1 and log loss are src/eval/metrics.py's.
- The pass criterion's "within 0.05" is read on both sides: the absolute difference of the two macro-F1 scores is at most
  0.05. Both comparisons (recall at least 0.50, the difference at most 0.05) allow a tolerance of 1e-12, so that
  floating-point error cannot fail a value that is exactly on the bar; a recall of 609 of 1,218 passes.
- match and score write results/session11/extractor.json, the one file ROOT names for this check: match its "match" part
  (and removes an earlier "score", which no longer rests on it), score its "score" part.
- The repository's own modules (src/tasks/evidence_inference.py and src/eval/metrics.py) are imported where they are first
  needed, so that the pod's generate and timing parts and the tests of the other functions need neither.

Usage:
  python3 src/eval/extractor_session11.py extract --part inputs
  python3 src/eval/extractor_session11.py extract --part generate --model /root/eddm_s11/hf/qwen3_4b_instruct_2507 --device cuda
  python3 src/eval/extractor_session11.py extract --part timing --model /root/eddm_s11/hf/qwen3_4b_instruct_2507 \\
      --release-chunks /root/eddm_s11/work/s9_ei_wavg_extracted_evidence_effect_test/chunks.jsonl
  python3 src/eval/extractor_session11.py match
  python3 src/eval/extractor_session11.py score
"""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
PLAN = "docs/prompt_session11.md, THE EXTRACTOR CHECK (I-103 with I-107)"
MODEL_REPO = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
INSTRUCTION = ("List every comparison this article reports between groups of a randomized trial. For each, give the "
               "intervention, the comparator and the outcome, each as a short phrase taken from the article. Answer with "
               "JSON only: a list of objects with the keys intervention, comparator and outcome.")
MAX_INPUT_TOKENS = 8192
MAX_NEW_TOKENS = 1024
KEYS = ("intervention", "comparator", "outcome")
THRESHOLD = 0.5
RECALL_BAR = 0.50
F1_MARGIN = 0.05
TOLERANCE = 1e-12
N_ANNOTATED = 1218
N_ARTICLES = 333
QID = "evidence_effect"
ID_PREFIX = "ex11"
TEST_RECORDS = "data/processed/session8/evidence_effect_test.jsonl"
TEST_RECORDS_SHA256 = "47e002c9be721e4171822a1ac7ce9e0c2a84a025998d5ae5f8f3bee9af6bb2df"
RAW_TXT = "data/raw/evidence_inference/annotations/txt_files"
INPUT_DIR = "data/processed/session11/extractor"
ARTICLES = f"{INPUT_DIR}/articles.jsonl"
WHOLE = f"{INPUT_DIR}/whole_articles.jsonl"
POD_DIR = "results/session11/pod"
OUTPUTS = f"{POD_DIR}/extractor_outputs.jsonl"
EXTRACTED = f"{POD_DIR}/extracted_prompts.jsonl"
TIMING = f"{POD_DIR}/extracted_timing.json"
EXTRACTED_CSV = "results/session11/predictions/s9_ei_wavg_extracted_evidence_effect_test.csv"
EVALUATED_CSV = "results/fiorillo_v0_5/predictions/s9_ei_wavg_evidence_effect_test.csv"
RESULT = "results/session11/extractor.json"
FENCE_RE = re.compile(r"```[^\n`]*\n(.*?)```", re.S)
PAIR_FIELDS = ["pmcid", "extracted_id", "annotated_id", "f1_intervention", "f1_comparator", "f1_outcome", "mean_f1",
               "matched"]


# ---------------------------------------------------------------- small helpers (as src/data/ctgov_session11.py's)

def now_utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)
    return path


def write_json(path, obj):
    return write_text(path, json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def write_jsonl(path, rows):
    return write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_csv_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digits(pmcid):
    return str(pmcid).strip().removeprefix("PMC")


def pmc(pmcid):
    return "PMC" + digits(pmcid)


def ei():
    """src/tasks/evidence_inference.py (STOP, RESULTS_RE, WORD_RE, article_parts, assemble), imported when first needed."""
    path = str(ROOT / "src" / "tasks")
    if path not in sys.path:
        sys.path.insert(0, path)
    import evidence_inference
    return evidence_inference


def metrics_module():
    """src/eval/metrics.py (log_loss, macro_f1), imported when first needed."""
    path = str(ROOT / "src" / "eval")
    if path not in sys.path:
        sys.path.insert(0, path)
    import metrics
    return metrics


# ---------------------------------------------------------------- the text the extractor reads (extract --part inputs)

def extractor_text(text):
    """(the text the extractor reads, counts): the title and abstract, then the results passages in the article's order."""
    E = ei()
    prefix, passages = E.article_parts(text)
    kept = [i for i, p in enumerate(passages) if p[3]]
    out = E.assemble(prefix, len(prefix), passages, kept)
    return out, {"passages": len(passages), "results_passages": len(kept), "chars": len(out)}


def test_articles(root=ROOT, records=TEST_RECORDS, expected_sha256=TEST_RECORDS_SHA256):
    """{PMCID: [annotated prompt, ...]} from EI's test records (checked against FIXED INPUTS' SHA-256), the prompts in the
    records' order; each prompt: id, pmcid, the three texts and the label."""
    path = Path(root) / records
    got = sha256_file(path)
    if expected_sha256 and got != expected_sha256:
        raise SystemExit(f"{records} has SHA-256 {got}, not {expected_sha256} (FIXED INPUTS)")
    by_article = collections.OrderedDict()
    for r in read_jsonl(path):
        p = pmc(r["group"]["pmcid"])
        by_article.setdefault(p, []).append({"id": r["id"], "pmcid": p, "label": int(r["label"]),
                                             **{k: r["state"][k] for k in KEYS}})
    return by_article


def build_inputs(root=ROOT, records=TEST_RECORDS, expected_sha256=TEST_RECORDS_SHA256, raw_txt=RAW_TXT,
                 out_dir=INPUT_DIR, expected=(N_ANNOTATED, N_ARTICLES)):
    root = Path(root)
    by_article = test_articles(root, records, expected_sha256)
    n_prompts = sum(len(v) for v in by_article.values())
    if expected and (n_prompts, len(by_article)) != tuple(expected):
        raise SystemExit(f"{records}: {n_prompts} prompts in {len(by_article)} articles, not {expected[0]} in {expected[1]}")
    articles, wholes, no_results = [], [], []
    for p in sorted(by_article, key=lambda x: int(digits(x))):
        whole = (root / raw_txt / f"{p}.txt").read_text(encoding="utf-8")
        text, counts = extractor_text(whole)
        if counts["results_passages"] == 0:
            no_results.append(p)
        articles.append({"pmcid": p, "text": text, **counts, "whole_chars": len(whole)})
        wholes.append({"pmcid": p, "text": whole})
    a = write_jsonl(root / out_dir / "articles.jsonl", articles)
    w = write_jsonl(root / out_dir / "whole_articles.jsonl", wholes)
    summary = {"articles": len(articles), "annotated_prompts": n_prompts, "without_a_results_passage": len(no_results),
               "articles.jsonl_sha256": sha256_file(a), "whole_articles.jsonl_sha256": sha256_file(w),
               "written_utc": now_utc()}
    print(json.dumps(summary, indent=1))
    return summary


# ---------------------------------------------------------------- the model's input and the cut (the pod)

def message_for(text):
    """The one user message: the instruction word for word, a blank line, then the text."""
    return INSTRUCTION + "\n\n" + text


def render(tokenizer, message):
    """The model's input as text: its chat template with the generation prompt, one user message, no system message."""
    return tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=False,
                                         add_generation_prompt=True)


def count_tokens(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def input_tokens(tokenizer, text):
    """The tokens of the whole input the model reads for a text: template, instruction and text."""
    return count_tokens(tokenizer, render(tokenizer, message_for(text)))


def cut_to_budget(text, n_tokens, budget=MAX_INPUT_TOKENS):
    """(text kept, the input's tokens, cut or not): the whole text when its input fits the budget, else the longest prefix
    (in characters) whose input fits, by binary search as evidence_inference.select_one cuts a title and abstract.
    n_tokens(text) counts the whole input for a text."""
    full = n_tokens(text)
    if full <= budget:
        return text, full, False
    if n_tokens("") > budget:
        raise ValueError(f"the instruction alone does not fit {budget:,} tokens")
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if n_tokens(text[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo], n_tokens(text[:lo]), True


def build_input(tokenizer, text, budget=MAX_INPUT_TOKENS):
    """(the rendered input, the text kept, its tokens, cut or not) for one article's text."""
    kept, n, cut = cut_to_budget(text, lambda t: input_tokens(tokenizer, t), budget)
    return render(tokenizer, message_for(kept)), kept, n, cut


# ---------------------------------------------------------------- the parse

def parse_output(text):
    """{"status": "json" | "fenced" | "not parsed", "value": the parsed JSON or None, "error": text}."""
    s = str(text).strip()
    try:
        return {"status": "json", "value": json.loads(s), "error": None}
    except ValueError as e:
        error = f"{type(e).__name__}: {e}"
    m = FENCE_RE.search(str(text))
    if m:
        try:
            return {"status": "fenced", "value": json.loads(m.group(1).strip()), "error": None}
        except ValueError as e:
            error = f"{error}; the fenced block: {type(e).__name__}: {e}"
    return {"status": "not parsed", "value": None, "error": error}


def prompts_from(value):
    """(prompts, left out, shape) for a parsed output: prompts [{"item_index", "intervention", "comparator", "outcome"}]
    in the array's order; left out [{"item_index", "reason"}]; shape "array" or "not an array"."""
    if not isinstance(value, list):
        return [], [], "not an array"
    prompts, left = [], []
    for i, item in enumerate(value):
        if not isinstance(item, dict):
            left.append({"item_index": i, "reason": "not an object"})
            continue
        bad = [k for k in KEYS if not isinstance(item.get(k), str)]
        if bad:
            left.append({"item_index": i, "reason": "a key missing or not a string: " + ", ".join(bad)})
            continue
        empty = [k for k in KEYS if not item[k].strip()]
        if empty:
            left.append({"item_index": i, "reason": "a key empty: " + ", ".join(empty)})
            continue
        prompts.append({"item_index": i, **{k: item[k] for k in KEYS}})
    return prompts, left, "array"


def prompt_id(pmcid, k):
    return f"{ID_PREFIX}-{pmc(pmcid)}-{k}"


def extracted_records(outputs, wholes):
    """The records v0.5 answers: each output line's prompts in the articles' order, with the article's whole text."""
    by_pmcid = {o["pmcid"]: o for o in outputs}
    recs = []
    for w in wholes:
        o = by_pmcid.get(w["pmcid"])
        if o is None:
            raise SystemExit(f"{w['pmcid']} has no output yet")
        for p in o["prompts"]:
            recs.append({"id": prompt_id(w["pmcid"], p["k"]), "qid": QID,
                         "state": {"intervention": p["intervention"], "comparator": p["comparator"],
                                   "outcome": p["outcome"], "article": w["text"]},
                         "group": {"source": "extractor_session11", "pmcid": w["pmcid"], "k": p["k"],
                                   "item_index": p["item_index"]}})
    return recs


# ---------------------------------------------------------------- extract --part generate (the pod)

def model_revision(model_dir):
    """The revision REVISION.txt names (its second word, "revision <sha> ..."), or None."""
    path = Path(model_dir) / "REVISION.txt"
    if not path.exists():
        return None
    w = path.read_text(encoding="utf-8").split()
    return w[1] if len(w) > 1 else None


def settings():
    return {"model": MODEL_REPO, "revision": MODEL_REVISION, "max_input_tokens": MAX_INPUT_TOKENS,
            "max_new_tokens": MAX_NEW_TOKENS, "greedy": True, "dtype": "bfloat16"}


def load_done(path):
    """The output lines already written; a last line cut short by a stop is dropped and the file rewritten without it."""
    path = Path(path)
    if not path.exists():
        return []
    good, bad = [], 0
    for line in path.read_text(encoding="utf-8").split("\n"):  # "\n" only: an output may hold U+2028 in its strings
        if not line.strip():
            continue
        try:
            good.append(json.loads(line))
        except ValueError:
            bad += 1
    if bad:
        print(f"{path}: {bad} line(s) cut short by an earlier stop are dropped; their articles run again", flush=True)
        write_jsonl(path, good)
    return good


def generate(model_dir, root=ROOT, device="cuda", articles=ARTICLES, whole=WHOLE, outputs=OUTPUTS, extracted=EXTRACTED):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = Path(root)
    rev = model_revision(model_dir)
    if rev != MODEL_REVISION:
        raise SystemExit(f"{model_dir} holds revision {rev} (REVISION.txt), not {MODEL_REVISION}")
    arts, wholes = read_jsonl(root / articles), read_jsonl(root / whole)
    if [a["pmcid"] for a in arts] != [w["pmcid"] for w in wholes]:
        raise SystemExit("articles.jsonl and whole_articles.jsonl do not hold the same articles in the same order")
    out_path = root / outputs
    done = load_done(out_path)
    for o in done:
        if o.get("settings") != settings():
            raise SystemExit(f"{outputs} holds an output made with other settings ({o.get('settings')}); stopping")
    finished = {o["pmcid"] for o in done}
    todo = [a for a in arts if a["pmcid"] not in finished]
    n_new = 0
    if todo:  # a run made again after every article was done loads no model
        n_new = generate_outputs(model_dir, todo, out_path, device, torch, AutoModelForCausalLM, AutoTokenizer)
    outs = load_done(out_path)
    have = {o["pmcid"] for o in outs}
    missing = [a["pmcid"] for a in arts if a["pmcid"] not in have]
    if missing:
        raise SystemExit(f"{len(missing)} articles have no output yet (for example {missing[:3]}); run again to continue")
    recs = extracted_records(outs, wholes)
    write_jsonl(root / extracted, recs)
    summary = extraction_counts(outs)
    summary.update({"written_now": n_new, "extracted_prompts.jsonl": extracted, "records": len(recs)})
    print(json.dumps(summary, indent=1), flush=True)
    return summary


def generate_outputs(model_dir, todo, out_path, device, torch, AutoModelForCausalLM, AutoTokenizer):
    """The model on each article not yet done, its output line appended (and synced to disk) as soon as it is parsed."""
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    try:
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16, attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device)
    model.eval()
    gc = model.generation_config
    gc.do_sample, gc.num_beams, gc.temperature, gc.top_p, gc.top_k = False, 1, None, None, None
    eos = gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id]
    eos = [e for e in eos if e is not None] or [tok.eos_token_id]
    pad = gc.pad_token_id if gc.pad_token_id is not None else (tok.pad_token_id if tok.pad_token_id is not None else eos[0])
    cuda = str(device).startswith("cuda")

    def sync():
        if cuda:
            torch.cuda.synchronize()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_new = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for a in todo:
            sync()
            t0 = time.perf_counter()
            rendered, kept, n_in, cut = build_input(tok, a["text"])
            ids = tok(rendered, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            sync()
            g0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, num_beams=1,
                                     max_new_tokens=MAX_NEW_TOKENS, repetition_penalty=1.0, eos_token_id=eos,
                                     pad_token_id=pad)
            sync()
            g1 = time.perf_counter()
            new = out[0, ids.shape[1]:].tolist()
            text = tok.decode(new, skip_special_tokens=True)
            parsed = parse_output(text)
            prompts, left, shape = prompts_from(parsed["value"]) if parsed["status"] != "not parsed" else ([], [], None)
            t1 = time.perf_counter()
            line = {"pmcid": a["pmcid"], "input_tokens": n_in, "cut": cut, "chars_read": len(kept), "chars": len(a["text"]),
                    "output": text, "output_tokens": len(new),
                    "ended_by": "end of turn" if new and new[-1] in eos else ("the 1,024-token limit"
                                                                               if len(new) >= MAX_NEW_TOKENS else "other"),
                    "parse": parsed["status"], "parse_error": parsed["error"], "shape": shape,
                    "items": len(parsed["value"]) if isinstance(parsed["value"], list) else None,
                    "left_out": left, "prompts": [dict(p, k=k) for k, p in enumerate(prompts, start=1)],
                    "seconds": t1 - t0, "generate_seconds": g1 - g0, "written_utc": now_utc(), "settings": settings()}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            n_new += 1
            print(f"{now_utc()}  {a['pmcid']}: {line['input_tokens']:,} input tokens{' (cut)' if cut else ''}, "
                  f"{line['output_tokens']} output tokens, parse {line['parse']}, {len(prompts)} prompts, "
                  f"{line['seconds']:.1f} s", flush=True)
    return n_new


def extraction_counts(outs):
    """The counts the plan asks for: articles, outputs parsed and not, outputs that are not an array, prompts, left out."""
    reasons = collections.Counter(x["reason"].split(":")[0] for o in outs for x in o.get("left_out", []))
    return {"articles": len(outs),
            "parsed": sum(o["parse"] != "not parsed" for o in outs),
            "parsed_as_json": sum(o["parse"] == "json" for o in outs),
            "parsed_from_a_fenced_block": sum(o["parse"] == "fenced" for o in outs),
            "not_parsed": sum(o["parse"] == "not parsed" for o in outs),
            "parsed_but_not_an_array": sum(o["parse"] != "not parsed" and o.get("shape") != "array" for o in outs),
            "articles_with_no_prompt": sum(not o["prompts"] for o in outs),
            "cut_to_8192": sum(bool(o.get("cut")) for o in outs),
            "ended_at_the_1024_token_limit": sum(o.get("ended_by") == "the 1,024-token limit" for o in outs),
            "prompts": sum(len(o["prompts"]) for o in outs),
            "items_left_out": sum(len(o.get("left_out", [])) for o in outs),
            "items_left_out_by_reason": dict(sorted(reasons.items()))}


# ---------------------------------------------------------------- extract --part timing (the pod)

def summary_of(values):
    if not values:
        return None
    v = sorted(values)
    return {"n": len(v), "total": sum(v), "mean": sum(v) / len(v), "median": statistics.median(v),
            "p90": v[min(len(v) - 1, int(0.9 * len(v)))], "max": v[-1], "min": v[0]}


def release_chunks(path):
    """The chunks' last successful runs (exit status 0), from the chunk times scripts/pod_session11.sh writes."""
    last = collections.OrderedDict()
    if not Path(path).exists():
        return []
    for c in read_jsonl(path):
        if str(c.get("exit_status")) == "0":
            last[c["chunk"]] = c
    return list(last.values())


def environment(model_dir=None):
    env = {"python": sys.version.split()[0]}
    try:
        import importlib.metadata as md
        for name in ("torch", "transformers", "tokenizers"):
            try:
                env[name] = md.version(name)
            except md.PackageNotFoundError:
                env[name] = None
    except ImportError:
        pass
    try:
        import torch
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except (ImportError, AttributeError, RuntimeError):  # the GPU's name is a record only; its absence stops nothing
        env["gpu"] = None
    if model_dir is not None:
        env["extractor_revision_read"] = model_revision(model_dir)
    return env


def write_timing(root=ROOT, chunks_path=None, model_dir=None, outputs=OUTPUTS, out=TIMING, articles=ARTICLES, whole=WHOLE,
                 extracted=EXTRACTED):
    root = Path(root)
    outs = read_jsonl(root / outputs)
    chunks = release_chunks(chunks_path) if chunks_path else []
    n_prompts = sum(int(c["records"]) for c in chunks)
    seconds = sum(float(c["seconds"]) for c in chunks)
    per_chunk = [float(c["seconds"]) / int(c["records"]) for c in chunks if int(c["records"])]
    data = {"plan": PLAN, "written_utc": now_utc(),
            "note": ("the pod's GPU, not the Space's hardware (THE EXTRACTOR CHECK); v0.5's seconds include the release's "
                     "own loading of its models, once a chunk, since the release runs unchanged"),
            "extractor": {"settings": settings(), "articles": len(outs),
                          "seconds_per_article": summary_of([o["seconds"] for o in outs]),
                          "generation_seconds_per_article": summary_of([o["generate_seconds"] for o in outs]),
                          "input_tokens_per_article": summary_of([o["input_tokens"] for o in outs]),
                          "output_tokens_per_article": summary_of([o["output_tokens"] for o in outs]),
                          "counts": extraction_counts(outs)},
            "v0_5": {"chunks": chunks, "prompts": n_prompts, "seconds": seconds,
                     "seconds_per_extracted_prompt": seconds / n_prompts if n_prompts else None,
                     "seconds_per_extracted_prompt_by_chunk": summary_of(per_chunk)},
            "inputs_sha256": {name: sha256_file(root / name) for name in (articles, whole, extracted)
                              if (root / name).exists()},
            "environment": environment(model_dir)}
    write_json(root / out, data)
    print(json.dumps({k: data[k] for k in ("extractor", "v0_5")}, indent=1, default=str)[:3000], flush=True)
    return data


# ---------------------------------------------------------------- match (the linked shell, step 8)

def words(text):
    E = ei()
    return [w for w in E.WORD_RE.findall(str(text).lower()) if w not in E.STOP]


def word_f1(a, b):
    """F1 between the words of two texts, as bags (SQuAD's way); both without words give 1, one without words gives 0."""
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return 1.0 if not wa and not wb else 0.0
    common = sum((collections.Counter(wa) & collections.Counter(wb)).values())
    if common == 0:
        return 0.0
    p, r = common / len(wa), common / len(wb)
    return 2 * p * r / (p + r)


def match_article(extracted, annotated, threshold=THRESHOLD):
    """The one-to-one assignment within one article: [pair] for every assigned pair, each with its three F1 scores, their
    mean and whether it counts as matched (each of the three at least the threshold). extracted and annotated: lists of
    dicts with id and the three texts."""
    if not extracted or not annotated:
        return []
    f1 = np.array([[[word_f1(e[k], a[k]) for k in KEYS] for a in annotated] for e in extracted], dtype=float)
    mean = f1.mean(axis=2)
    rows, cols = linear_sum_assignment(mean, maximize=True)
    pairs = []
    for i, j in zip(rows.tolist(), cols.tolist()):
        s = f1[i, j]
        pairs.append({"extracted_id": extracted[i]["id"], "annotated_id": annotated[j]["id"],
                      "f1": {k: float(x) for k, x in zip(KEYS, s)}, "mean_f1": float(mean[i, j]),
                      "matched": bool(all(float(x) >= threshold for x in s))})
    return pairs


def match_all(extracted_by_article, annotated_by_article, threshold=THRESHOLD):
    pairs = []
    for p, annotated in annotated_by_article.items():
        for pair in match_article(extracted_by_article.get(p, []), annotated, threshold):
            pairs.append(dict(pair, pmcid=p))
    return pairs


def recall_and_share(pairs, n_annotated, n_extracted):
    """Recall (matched annotated prompts out of all annotated prompts) and the share of extracted prompts matched (not a
    precision: an unmatched extracted prompt may be a real comparison that EI's annotators did not write)."""
    matched = [p for p in pairs if p["matched"]]
    ann, ext = len({p["annotated_id"] for p in matched}), len({p["extracted_id"] for p in matched})
    return {"recall": {"matched_annotated": ann, "annotated": n_annotated,
                       "value": ann / n_annotated if n_annotated else None},
            "matched_share": {"matched_extracted": ext, "extracted": n_extracted,
                              "value": ext / n_extracted if n_extracted else None,
                              "note": "not a precision: an unmatched extracted prompt may be a real comparison that EI's "
                                      "annotators did not write"}}


def pass_criterion(matched_annotated, n_annotated, f1_extractor, f1_annotators):
    """Session 13's box: recall at least 0.50, and v0.5's macro-F1 on the matched prompts in the extractor's wording within
    0.05 of the same prompts in the annotators' wording (the absolute difference)."""
    recall_ok = n_annotated > 0 and matched_annotated / n_annotated >= RECALL_BAR - TOLERANCE
    if f1_extractor is None or f1_annotators is None:
        diff, f1_ok = None, False
    else:
        diff = f1_extractor - f1_annotators
        f1_ok = abs(diff) <= F1_MARGIN + TOLERANCE
    return {"rule": "recall at least 0.50, and v0.5's macro-F1 on the matched prompts in the extractor's wording within "
                    "0.05 of the same prompts in the annotators' wording",
            "recall": matched_annotated / n_annotated if n_annotated else None, "recall_at_least_0_50": bool(recall_ok),
            "macro_f1_difference": diff, "macro_f1_within_0_05": bool(f1_ok),
            "verdict": "PASS" if (recall_ok and f1_ok) else "FAIL",
            "if_it_fails": "session 13 does not serve the extractor as it is, and its plan decides what it serves instead"}


def to_table(rows, fields):
    return {"fields": fields, "rows": [[r[f] for f in fields] for r in rows]}


def from_table(table):
    return [dict(zip(table["fields"], row)) for row in table["rows"]]


def extracted_prompts(path):
    """{PMCID: [extracted prompt]} from extracted_prompts.jsonl (the article texts are not kept), in the file's order."""
    by_article = collections.OrderedDict()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            p = pmc(r["group"]["pmcid"]) if r.get("group", {}).get("pmcid") else r["id"].split("-")[1]
            by_article.setdefault(p, []).append({"id": r["id"], **{k: r["state"][k] for k in KEYS}})
    return by_article


def run_match(root=ROOT, records=TEST_RECORDS, expected_sha256=TEST_RECORDS_SHA256, extracted=EXTRACTED, out=RESULT,
              n_annotated=N_ANNOTATED):
    root = Path(root)
    annotated = test_articles(root, records, expected_sha256)
    n_ann = sum(len(v) for v in annotated.values())
    if n_annotated and n_ann != n_annotated:
        raise SystemExit(f"{records} holds {n_ann} annotated prompts, not {n_annotated}")
    ext = extracted_prompts(root / extracted)
    unknown = sorted(set(ext) - set(annotated))
    if unknown:
        raise SystemExit(f"{extracted} names articles that are not test articles: {unknown[:3]}")
    n_ext = sum(len(v) for v in ext.values())
    pairs = match_all(ext, annotated)
    rs = recall_and_share(pairs, n_ann, n_ext)
    rows = [{"pmcid": p["pmcid"], "extracted_id": p["extracted_id"], "annotated_id": p["annotated_id"],
             "f1_intervention": round(p["f1"]["intervention"], 6), "f1_comparator": round(p["f1"]["comparator"], 6),
             "f1_outcome": round(p["f1"]["outcome"], 6), "mean_f1": round(p["mean_f1"], 6), "matched": p["matched"]}
            for p in pairs]
    block = {"written_utc": now_utc(),
             "rule": ("each article's extracted prompts matched one to one to its annotated prompts by scipy's "
                      "linear_sum_assignment on the mean of three word F1 scores (intervention, comparator, outcome; "
                      "lowercased, STOP of src/tasks/evidence_inference.py removed), maximized; a pair counts as matched "
                      "when each of its three F1 scores is at least 0.5"),
             "articles": len(annotated), "articles_with_extracted_prompts": sum(1 for p in annotated if ext.get(p)),
             "annotated_prompts": n_ann, "extracted_prompts": n_ext, "assigned_pairs": len(pairs),
             "matched_pairs": sum(p["matched"] for p in pairs), **rs,
             "inputs": {records: sha256_file(root / records), extracted: sha256_file(root / extracted)},
             "pairs": to_table(rows, PAIR_FIELDS)}
    path = root / out
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data = {"plan": PLAN, **{k: v for k, v in data.items() if k not in ("plan", "match", "score")}, "match": block}
    write_json(path, data)
    print(json.dumps({k: v for k, v in block.items() if k != "pairs"}, indent=1), flush=True)
    return block


# ---------------------------------------------------------------- score (the linked shell, step 8)

def predictions_by_id(path):
    rows = read_csv_rows(path)
    return {r["id"]: (int(r["label"]), [float(r["p0"]), float(r["p1"]), float(r["p2"])]) for r in rows}


def run_score(root=ROOT, records=TEST_RECORDS, expected_sha256=TEST_RECORDS_SHA256, out=RESULT,
              extracted_csv=EXTRACTED_CSV, evaluated_csv=EVALUATED_CSV, outputs=OUTPUTS, timing=TIMING, articles=ARTICLES,
              whole=WHOLE):
    root = Path(root)
    M = metrics_module()
    data = json.loads((root / out).read_text(encoding="utf-8"))
    if "match" not in data:
        raise SystemExit(f"{out} has no match part; run match first")
    m = data["match"]
    pairs = from_table(m["pairs"])
    labels = {p["id"]: p["label"] for ps in test_articles(root, records, expected_sha256).values() for p in ps}
    ex = predictions_by_id(root / extracted_csv)
    ev = predictions_by_id(root / evaluated_csv)
    matched = [p for p in pairs if p["matched"]]
    used, left = [], []
    for p in matched:
        if p["extracted_id"] not in ex:
            left.append(p["extracted_id"])
            continue
        lab = labels[p["annotated_id"]]
        if ev[p["annotated_id"]][0] != lab:
            raise SystemExit(f"{evaluated_csv}: {p['annotated_id']}'s label {ev[p['annotated_id']][0]} differs from the "
                             f"records' {lab}")
        used.append((lab, ex[p["extracted_id"]][1], ev[p["annotated_id"]][1]))
    figures = {"n": len(used), "left_out_answered_with_an_error": left}
    if used:
        y = np.array([u[0] for u in used])
        pe, pa = np.array([u[1] for u in used]), np.array([u[2] for u in used])
        figures["extractor_wording"] = {"macro_f1": M.macro_f1(y, pe), "log_loss": M.log_loss(y, pe),
                                        "file": extracted_csv}
        figures["annotators_wording"] = {"macro_f1": M.macro_f1(y, pa), "log_loss": M.log_loss(y, pa),
                                         "file": evaluated_csv}
        f1_ex, f1_an = figures["extractor_wording"]["macro_f1"], figures["annotators_wording"]["macro_f1"]
    else:
        f1_ex = f1_an = None
    crit = pass_criterion(m["recall"]["matched_annotated"], m["recall"]["annotated"], f1_ex, f1_an)
    outs = read_jsonl(root / outputs) if (root / outputs).exists() else []
    tim = json.loads((root / timing).read_text(encoding="utf-8")) if (root / timing).exists() else None
    local = {name: sha256_file(root / name) for name in (articles, whole) if (root / name).exists()}
    pod = (tim or {}).get("inputs_sha256", {})
    block = {"written_utc": now_utc(),
             "extraction": extraction_counts(outs) if outs else None,
             "recall": m["recall"], "matched_share": m["matched_share"],
             "v0_5_on_the_matched_prompts": figures,
             "pass_criterion": crit,
             "times": None if tim is None else {
                 "note": tim.get("note"),
                 "extractor_seconds_per_article": tim["extractor"]["seconds_per_article"],
                 "extractor_generation_seconds_per_article": tim["extractor"]["generation_seconds_per_article"],
                 "v0_5_seconds_per_extracted_prompt": tim["v0_5"]["seconds_per_extracted_prompt"],
                 "extracted_prompts_per_article": (tim["v0_5"]["prompts"] / tim["extractor"]["articles"]
                                                   if tim["extractor"]["articles"] else None),
                 "gpu": tim.get("environment", {}).get("gpu")},
             "inputs_checked": {name: {"here": local.get(name), "on_the_pod": pod.get(name),
                                       "same": local.get(name) == pod.get(name)} for name in (articles, whole)},
             "inputs": {extracted_csv: sha256_file(root / extracted_csv), evaluated_csv: sha256_file(root / evaluated_csv),
                        records: sha256_file(root / records)}}
    data["score"] = block
    write_json(root / out, data)
    print(json.dumps({k: block[k] for k in ("recall", "matched_share", "pass_criterion")}, indent=1), flush=True)
    return block


# ---------------------------------------------------------------- the command

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("extract", "match", "score"))
    parser.add_argument("--part", choices=("inputs", "generate", "timing"),
                        help="extract's part: inputs (the linked shell), generate or timing (the pod)")
    parser.add_argument("--root", type=Path, default=ROOT, help="the project folder (default: this file's)")
    parser.add_argument("--model", type=Path, help="the downloaded Qwen3-4B-Instruct-2507 (generate and timing)")
    parser.add_argument("--device", default="cuda", help="generate's device (default cuda)")
    parser.add_argument("--release-chunks", type=Path, help="timing: the chunk times of the release on the extracted prompts")
    args = parser.parse_args(argv)
    if args.command == "extract":
        if args.part == "inputs":
            build_inputs(args.root)
        elif args.part == "generate":
            if args.model is None:
                parser.error("extract --part generate needs --model")
            generate(args.model, args.root, args.device)
        elif args.part == "timing":
            write_timing(args.root, args.release_chunks, args.model)
        else:
            parser.error("extract needs --part inputs, generate or timing")
    elif args.command == "match":
        run_match(args.root)
    else:
        run_score(args.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
