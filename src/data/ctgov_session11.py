"""Session 11's new-trials set (docs/prompt_session11.md: THE NEW-TRIALS SET, THE RULE and THE BLINDED SAMPLE; DECISIONS
2 to 5; corrections 1, 2 and 6).

Subcommands (run from the project folder; ROOT is the folder two levels above this file):
  snapshot              (cloud workspace) ClinicalTrials.gov's API v2, the pool's query, every field of every study, into
                        data/processed/session11/ctgov_snapshot.json.gz with the time the download finished and each study's
                        last-update date.
  articles              (cloud workspace) PubMed's summaries of every RESULT or DERIVED reference with a PMID; the
                        earlier-article rule; the article chosen per trial; its open-access status and license from the PMC
                        Cloud Service (correction 1) with Europe PMC's beside it; its XML, converted by pmc_to_ei_text.py;
                        the abstract arm's titles and abstracts from PubMed. Files: pubmed.json, pmc_oa.json, articles/,
                        trials.json (the article chosen per trial and every trial left out, with its reason).
  prompts               THE RULE's structural part (A), which reads no result: new_trials_{full,title,none,abstract}.jsonl
                        and abstract_arm.jsonl (session 4's record format, no label); results/session11/new_trials/
                        prompts.csv, abstract_arm.csv, exclusions.csv and manifest.json (no count by answer).
  label                 (step 5, after the filing) THE RULE's labels (B) on the main test's prompts and the abstract
                        arm's: rule_labels.csv (with each prompt's arm) and rule_label_counts.json (each arm apart).
  sample                (step 3) THE BLINDED SAMPLE's draw from prompts.csv: results/session11/blinded_sample/sample.csv,
                        sheet_johann.csv and sheet_stanley.csv.
  settle                (step 9) settled.csv from the two sheets as returned (returned_johann.csv and
                        returned_stanley.csv) and the settling sheet the readers filled in together (--settling): every
                        sampled prompt with both first answers, their sentences or table rows and notes, and one settled
                        answer, the common answer where the two agree and the readers' settled answer where they differ.
  dev                   (cloud workspace) the same pipeline on 50 trials whose results were first posted in 2024, with the
                        rule's labels: data/processed/session11/dev/ and results/session11/new_trials/dev_check.json.

How the rule's open points are read in this code (each also stated where it is applied):
- Outcome and analysis indices in a prompt's ID count from 1, in the record's order.
- PubMed dates: the earliest possible day; a season is read as its first month (winter as December of the year before),
  with the precision "season"; any other text after the year is read as the year (1 January, precision "year").
- More than one qualifying RESULT reference (or DERIVED reference marked "Randomized Controlled Trial"): the earliest, ties
  in the record's order.
- (2) An interval counts only when both of its limits are present as numbers (presence and form only; no limit is read).
- (4) "One posted value per group": the measure's single category holds a measurement for each of the two groups whose
  value is a number (its form only). A count measure's denominator is the one in denomUnitsSelected's units when given,
  else the participants'; the class's own denominator is used when the class has one.
- (1) An analysis whose non-inferiority type is missing is left out (it is none of the four types the rule keeps).
- The draw of THE BLINDED SAMPLE uses a fresh random.Random(20261004) for each stratum, in the strata's order below.
"""
import argparse
import collections
import concurrent.futures
import csv
import datetime as dt
import gzip
import hashlib
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "tasks"))
sys.path.insert(0, str(ROOT / "src" / "data"))

OUT = ROOT / "data" / "processed" / "session11"
RES = ROOT / "results" / "session11" / "new_trials"
SAMPLE_DIR = ROOT / "results" / "session11" / "blinded_sample"
CUTOFF = dt.date(2025, 4, 29)
DEV_CUTOFF = dt.date(2024, 1, 1)
SEED = 20261004
API = "https://clinicaltrials.gov/api/v2/studies"
QUERY = ("AREA[ResultsFirstPostDate]RANGE[2025-04-29,MAX] AND AREA[DesignAllocation]RANDOMIZED "
         "AND AREA[StudyType]INTERVENTIONAL")
DEV_QUERY = ("AREA[ResultsFirstPostDate]RANGE[2024-01-01,2024-12-31] AND AREA[DesignAllocation]RANDOMIZED "
             "AND AREA[StudyType]INTERVENTIONAL")
DEV_N = 50
UA = {"User-Agent": "fiorillo-session11/1.0 (ed-decision-model)"}
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

KEEP_NI = {"SUPERIORITY", "OTHER", "SUPERIORITY_OR_OTHER", "SUPERIORITY_OR_OTHER_LEGACY"}
KEEP_MEASURE = {"PRIMARY", "SECONDARY", "OTHER_PRE_SPECIFIED"}
COMPARATOR_ARMS = {"PLACEBO_COMPARATOR", "SHAM_COMPARATOR", "NO_INTERVENTION", "ACTIVE_COMPARATOR"}
# THE RULE (7)'s table: parameter type (case ignored) -> null; "other" has no null.
NULLS = {"cox proportional hazard": 1.0, "hazard ratio (hr)": 1.0, "odds ratio (or)": 1.0, "risk ratio (rr)": 1.0,
         "hazard ratio, log": 0.0, "odds ratio, log": 0.0, "risk ratio, log": 0.0,
         "mean difference (final values)": 0.0, "mean difference (net)": 0.0, "median difference (final values)": 0.0,
         "median difference (net)": 0.0, "risk difference (rd)": 0.0, "slope": 0.0}
RATIO_ROWS = {"cox proportional hazard", "hazard ratio (hr)", "odds ratio (or)", "risk ratio (rr)",
              "hazard ratio, log", "odds ratio, log", "risk ratio, log"}
PERCENT_ROWS = {"cox proportional hazard", "hazard ratio (hr)", "odds ratio (or)", "risk ratio (rr)"}  # null 1
COUNT_TYPES = {"COUNT_OF_PARTICIPANTS", "COUNT_OF_UNITS"}
PEOPLE_RE = re.compile(r"\b(participants?|patients?|subjects?|people)\b", re.I)
CASES = ("three or more groups", "interval only", "ratio", "two groups")
ANSWERS = ("significantly increased", "significantly decreased", "no significant difference")
MONTHS = {m: i + 1 for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                            "dec"))}
SEASONS = {"spring": (0, 3), "summer": (0, 6), "fall": (0, 9), "autumn": (0, 9), "winter": (-1, 12)}


# ---------------------------------------------------------------- small helpers

def now_utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def collapse(text):
    return " ".join(str(text or "").split())


def norm(text):
    return collapse(text).lower()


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


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    tmp.replace(path)
    return path


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def get(url, data=None, tries=6, binary=False, ok404=False):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=180) as r:
                raw = r.read()
                return raw if binary else raw.decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code in (400, 403, 404) and ok404:
                return None
            time.sleep(3 * (i + 1))
        except Exception:
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed after {tries} tries: {url[:160]}")


# ---------------------------------------------------------------- the snapshot

def study_nct(s):
    return s["protocolSection"]["identificationModule"]["nctId"]


def last_update(s):
    return (s.get("protocolSection", {}).get("statusModule", {}).get("lastUpdatePostDateStruct") or {}).get("date")


def results_first_posted(s):
    return (s.get("protocolSection", {}).get("statusModule", {}).get("resultsFirstPostDateStruct") or {}).get("date")


def download(query, path, fields=None, page_size=200, ids=None):
    """Every study the query gives (limited to the NCT numbers `ids` when given), every field (or only `fields`), written
    as one JSON document whose "studies" array holds one study a line, so that it can be read study by study
    (iter_studies). Returns (count, finish time)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    started, n, updates, token = now_utc(), 0, {}, None
    with gzip.open(tmp, "wt", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"api": API, "query": query, "ids": ids, "fields": fields or "all",
                            "download_started_utc": started})[:-1])
        f.write(', "studies": [\n')
        while True:
            q = {"filter.advanced": query, "pageSize": str(page_size), "format": "json"}
            if ids:
                q["filter.ids"] = ",".join(ids)
            if fields:
                q["fields"] = fields
            if token:
                q["pageToken"] = token
            page = json.loads(get(API + "?" + urllib.parse.urlencode(q)))
            for s in page.get("studies", []):
                f.write(("" if n == 0 else ",\n") + json.dumps(s, ensure_ascii=False, separators=(",", ":")))
                updates[study_nct(s)] = last_update(s)
                n += 1
            token = page.get("nextPageToken")
            if not token:
                break
        finished = now_utc()
        f.write("\n],\n" + json.dumps({"download_finished_utc": finished, "n_studies": n, "last_update": updates})[1:])
        f.write("\n")
    tmp.replace(path)
    return n, finished


def iter_studies(path):
    """The studies of a snapshot written by download(), one at a time."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        inside = False
        for line in f:
            if not inside:
                if line.rstrip().endswith('"studies": ['):
                    inside = True
                continue
            if line.startswith("]"):
                return
            if line.strip():
                yield json.loads(line.rstrip("\n").rstrip(","))


def snapshot_meta(path):
    """The snapshot's header and trailer fields (query, times, count, last-update dates), from its first and last lines."""
    meta = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        first = f.readline().rstrip("\n")
        tail = ""
        for line in f:
            tail = line if line.strip() else tail
    meta.update(json.loads(first.removesuffix(', "studies": [') + "}"))
    meta.update(json.loads("{" + tail.rstrip("\n")))
    return meta


# ---------------------------------------------------------------- PubMed

def parse_pubmed_date(text):
    """(date, precision) for a PubMed date text, read as its earliest possible day; (None, None) when empty."""
    s = collapse(text)
    if not s:
        return None, None
    m = re.match(r"^(\d{4})\b\s*(.*)$", s)
    if not m:
        return None, "unparsed"
    year, rest = int(m.group(1)), m.group(2).strip().lower()
    if not rest:
        return dt.date(year, 1, 1), "year"
    mm = re.match(r"^([a-z]{3})[a-z]*\.?(?:\s*-\s*[a-z]+)?(?:\s+(\d{1,2})\b)?", rest)
    if mm and mm.group(1) in MONTHS:
        month = MONTHS[mm.group(1)]
        if mm.group(2):
            try:
                return dt.date(year, month, int(mm.group(2))), "day"
            except ValueError:
                return dt.date(year, month, 1), "month"
        return dt.date(year, month, 1), "month"
    for name, (dy, month) in SEASONS.items():
        if rest.startswith(name):
            return dt.date(year + dy, month, 1), "season"
    return dt.date(year, 1, 1), "year"


def article_date(rec):
    """The earlier of the electronic and print dates, each read as its earliest possible day."""
    days = [d for d in (rec.get("epub_date"), rec.get("print_date")) if d]
    return min(days) if days else None


def esummary(pmids, sleep=0.4):
    """PubMed's summaries for the PMIDs: {pmid: {...}} with the dates parsed and their precision."""
    out = {}
    pmids = sorted({str(p) for p in pmids}, key=int)
    for i in range(0, len(pmids), 200):
        data = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(pmids[i:i + 200]), "retmode": "json",
                                       "tool": "fiorillo-session11"}).encode()
        res = json.loads(get(EUTILS + "/esummary.fcgi", data=data)).get("result", {})
        for u in res.get("uids", []):
            x = res[u]
            ep, epp = parse_pubmed_date(x.get("epubdate"))
            pp, ppp = parse_pubmed_date(x.get("pubdate"))
            out[u] = {"pmid": u, "title": x.get("title"), "epubdate": x.get("epubdate"), "pubdate": x.get("pubdate"),
                      "epub_date": ep.isoformat() if ep else None, "epub_precision": epp,
                      "print_date": pp.isoformat() if pp else None, "print_precision": ppp,
                      "pubtype": x.get("pubtype", []), "attributes": x.get("attributes", []),
                      "pmcid": next((a["value"] for a in x.get("articleids", []) if a.get("idtype") == "pmc"), None)}
        time.sleep(sleep)
    return out


def efetch_abstracts(pmids, sleep=0.4):
    """{pmid: {"title", "sections": [[label or "", text], ...]}} from PubMed's XML."""
    out = {}
    pmids = sorted({str(p) for p in pmids}, key=int)
    for i in range(0, len(pmids), 200):
        data = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(pmids[i:i + 200]), "retmode": "xml",
                                       "tool": "fiorillo-session11"}).encode()
        root = ET.fromstring(get(EUTILS + "/efetch.fcgi", data=data))
        for art in root.iter("PubmedArticle"):
            pmid = art.findtext(".//MedlineCitation/PMID")
            title_el = art.find(".//Article/ArticleTitle")
            title = collapse("".join(title_el.itertext())) if title_el is not None else ""
            secs = []
            for ab in art.findall(".//Article/Abstract/AbstractText"):
                secs.append([collapse(ab.get("Label") or ""), collapse("".join(ab.itertext()))])
            out[pmid] = {"title": title, "sections": [s for s in secs if s[1]]}
        time.sleep(sleep)
    return out


def abstract_text(title, sections):
    """PubMed's title and abstract in Evidence Inference's text format."""
    parts = [f"TITLE: {title}"]
    last = None
    for label, text in sections:
        header = "ABSTRACT." + label.upper() + ":" if label else "ABSTRACT:"
        parts.append((header + "\n" + text) if header != last else text)
        last = header
    return "\n\n".join(parts) + "\n"


def is_protocol(pubtypes):
    return any("protocol" in str(t).lower() for t in pubtypes or [])


# ---------------------------------------------------------------- the articles rule (DECISIONS 3)

def references(study):
    """The study's references of type RESULT or DERIVED with a PMID, in the record's order: [(order, pmid, type)]."""
    refs = study.get("protocolSection", {}).get("referencesModule", {}).get("references", []) or []
    return [(k, str(r["pmid"]).strip(), r.get("type")) for k, r in enumerate(refs)
            if r.get("pmid") and r.get("type") in ("RESULT", "DERIVED") and str(r["pmid"]).strip().isdigit()]


def dated(pub):
    """A PubMed summary with its dates as date objects (or None)."""
    if not pub:
        return None
    d = dict(pub)
    for k in ("epub_date", "print_date"):
        d[k] = dt.date.fromisoformat(pub[k]) if pub.get(k) else None
    return d


def choose(cands):
    """DECISIONS 3's one article per trial among qualifying references [(order, pmid, type, pub)]: a RESULT reference,
    else a DERIVED reference marked "Randomized Controlled Trial", else any; the earliest, ties in the record's order."""
    def first(xs):
        return min(xs, key=lambda c: (article_date(c[3]), c[0])) if xs else None
    return (first([c for c in cands if c[2] == "RESULT"])
            or first([c for c in cands if "Randomized Controlled Trial" in (c[3].get("pubtype") or [])])
            or first(cands))


def trial_articles(study, pubmed, oa, cutoff=CUTOFF):
    """For one trial: ("main", candidate), ("abstract", candidate) or ("out", reason), with the counts the manifest keeps.
    pubmed: {pmid: summary}; oa: {PMCID: {"open_access": bool}} for the PMCIDs looked up."""
    refs = references(study)
    if not refs:
        return "out", "no RESULT or DERIVED reference with a PMID"
    cands, missing = [], 0
    for order, pmid, typ in refs:
        pub = dated(pubmed.get(pmid))
        if pub is None:
            missing += 1
            continue
        if is_protocol(pub.get("pubtype")):
            continue
        d = article_date(pub)
        if d is not None and d < cutoff:
            return "out", "an earlier article: a RESULT or DERIVED reference dated before the cutoff"
        if d is None:
            continue
        cands.append((order, pmid, typ, pub))
    if not cands:
        return "out", ("no RESULT or DERIVED reference dated on or after the cutoff outside protocols"
                       + (f" ({missing} PMID(s) not found in PubMed)" if missing else ""))
    open_ = [c for c in cands if c[3].get("pmcid") and (oa.get(c[3]["pmcid"]) or {}).get("open_access")]
    if open_:
        return "main", choose(open_)
    with_abstract = [c for c in cands if c[3].get("has_abstract")]
    if with_abstract:
        return "abstract", choose(with_abstract)
    return "out", "no qualifying article: none in PMC's open-access subset and none with a PubMed abstract"


# ---------------------------------------------------------------- THE RULE, structural part (A)

PVAL_RE = re.compile(r"^\s*(<=|>=|≤|≥|<|>|=)?\s*((?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$")


def read_p(text):
    """Correction 2's p-value reader: (sign, number) or None when the text is unparsable."""
    m = PVAL_RE.match(str(text or ""))
    if not m:
        return None
    sign = {"≤": "<=", "≥": ">="}.get(m.group(1) or "", m.group(1) or "")
    try:
        return sign, float(m.group(2))
    except ValueError:
        return None


def number(text):
    try:
        x = float(str(text).strip().replace(",", ""))
    except (TypeError, ValueError):
        return None
    return x if x == x and abs(x) != float("inf") else None


def interval_usable(a):
    """(2)'s second branch: a two-sided 95 percent interval whose parameter type has a null and whose two limits are
    present as numbers (their form only)."""
    return (a.get("ciNumSides") == "TWO_SIDED" and number(a.get("ciPctValue")) == 95.0
            and norm(a.get("paramType")) in NULLS
            and number(a.get("ciLowerLimit")) is not None and number(a.get("ciUpperLimit")) is not None)


def match_arm(title, arms):
    """(3): the arm an outcome group's title names, or None. arms: [{"label", "type"}]."""
    t = norm(title)
    exact = [a for a in arms if norm(a.get("label")) == t]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return None
    inside = [a for a in arms if norm(a.get("label")) and norm(a.get("label")) in t]
    if len(inside) == 1:
        return inside[0]
    around = [a for a in arms if t and t in norm(a.get("label"))]
    if len(around) == 1:
        return around[0]
    return None


def roles(gids, groups, arms):
    """(3): (intervention group id, comparator group id) or (None, reason)."""
    matched = []
    for g in gids:
        grp = groups.get(g)
        arm = match_arm(grp.get("title") if grp else "", arms) if grp else None
        if arm is None:
            return None, "which arm is the intervention: a group matches no arm"
        matched.append((g, arm.get("type")))
    types = [t for _, t in matched]
    if "OTHER" in types or any(t is None for t in types):
        return None, "which arm is the intervention: an arm of type OTHER or with no type"
    exp = [g for g, t in matched if t == "EXPERIMENTAL"]
    com = [g for g, t in matched if t in COMPARATOR_ARMS]
    if len(exp) == 2:
        return None, "which arm is the intervention: two experimental arms"
    if len(com) == 2:
        return None, "which arm is the intervention: two comparator arms"
    if len(exp) == 1 and len(com) == 1:
        return (exp[0], com[0]), None
    return None, "which arm is the intervention: not one experimental and one comparator arm"


def count_type(om):
    pt = om.get("paramType")
    return pt in COUNT_TYPES or (pt == "NUMBER" and bool(PEOPLE_RE.search(om.get("unitOfMeasure") or "")))


def denominators(om):
    """{group id: denominator text} for a count measure: the class's own denominators when its single class has them,
    else the measure's; in denomUnitsSelected's units when given, else the participants'."""
    classes = om.get("classes") or []
    pools = (classes[0].get("denoms") if classes and classes[0].get("denoms") else None) or om.get("denoms") or []
    want = norm(om.get("denomUnitsSelected") or "participants")
    for d in pools:
        if norm(d.get("units")) == want:
            return {c.get("groupId"): c.get("value") for c in d.get("counts", [])}
    return {}


def single_values(om):
    """{group id: value text} of the measure's single category, or None when it has several classes or categories."""
    classes = om.get("classes") or []
    if len(classes) != 1:
        return None
    cats = classes[0].get("categories") or []
    if len(cats) != 1:
        return None
    return {m.get("groupId"): m.get("value") for m in cats[0].get("measurements", [])}


def structural(study):
    """THE RULE (A) on one trial: (prompts, exclusions, counts). A prompt: {"nct", "outcome_index", "analysis_index",
    "intervention", "comparator", "outcome", "outcome_type", "case", "decided_by", "interv_gid", "comp_gid"}. Reads no
    result."""
    ps, rs = study.get("protocolSection", {}), study.get("resultsSection", {}) or {}
    nct = ps["identificationModule"]["nctId"]
    arms = [{"label": a.get("label"), "type": a.get("type")}
            for a in ps.get("armsInterventionsModule", {}).get("armGroups", []) or []]
    prompts, excl, counts = [], [], collections.Counter()
    seen_pairs, seen_texts = set(), set()
    for oi, om in enumerate(rs.get("outcomeMeasuresModule", {}).get("outcomeMeasures", []) or [], start=1):
        groups = {g.get("id"): g for g in om.get("groups", []) or []}
        for ai, a in enumerate(om.get("analyses", []) or [], start=1):
            counts["posted_analyses"] += 1

            def out(rule, reason):
                excl.append({"nct": nct, "outcome_index": oi, "analysis_index": ai, "rule": rule, "reason": reason})
                counts[f"left_out_{rule}"] += 1
            gids = a.get("groupIds") or []
            if len(gids) != 2:
                out("1", "the analysis does not compare exactly two groups")
                continue
            if a.get("nonInferiorityType") not in KEEP_NI:
                out("1", f"non-inferiority type {a.get('nonInferiorityType') or 'missing'}")
                continue
            if om.get("type") not in KEEP_MEASURE:
                out("1", f"outcome measure type {om.get('type') or 'missing'}")
                continue
            if read_p(a.get("pValue")) is not None:
                decided_by = "p-value"
            elif interval_usable(a):
                decided_by = "interval"
            else:
                out("2", "no parsable p-value and no usable two-sided 95 percent interval")
                continue
            pair, why = roles(gids, groups, arms)
            if pair is None:
                out("3", why)
                continue
            vals = single_values(om)
            if vals is None:
                out("4", "several classes, categories or time points")
                continue
            if any(number(vals.get(g)) is None for g in pair):
                out("4", "a group's value is not posted as a number")
                continue
            if count_type(om):
                dens = denominators(om)
                if any((number(dens.get(g)) or 0) <= 0 for g in pair):
                    out("4", "a count measure without both denominators above zero")
                    continue
            key = (oi, frozenset(pair))
            if key in seen_pairs:
                out("5", "a repeat: an earlier analysis of the same measure and groups passed")
                continue
            seen_pairs.add(key)
            iv, cv = groups[pair[0]], groups[pair[1]]
            texts = (collapse(iv.get("title")), collapse(cv.get("title")), collapse(om.get("title")))
            tkey = tuple(t.lower() for t in texts)
            if tkey in seen_texts:
                out("dup", "a duplicate: the same three texts as an earlier prompt of the trial")
                continue
            seen_texts.add(tkey)
            if len(groups) >= 3:
                case = "three or more groups"
            elif decided_by == "interval":
                case = "interval only"
            elif norm(a.get("paramType")) in RATIO_ROWS:
                case = "ratio"
            else:
                case = "two groups"
            prompts.append({"nct": nct, "outcome_index": oi, "analysis_index": ai, "intervention": texts[0],
                            "comparator": texts[1], "outcome": texts[2], "outcome_type": om.get("type"), "case": case,
                            "decided_by": decided_by, "interv_gid": pair[0], "comp_gid": pair[1]})
            counts["prompts"] += 1
    return prompts, excl, counts


def prompt_id(p):
    return f"ct11-{p['nct']}-{p['outcome_index']}-{p['analysis_index']}"


def record(p, article, pmcid):
    """Session 4's record format for evidence_effect, with no label."""
    return {"id": prompt_id(p), "qid": "evidence_effect",
            "state": {"intervention": p["intervention"], "comparator": p["comparator"], "outcome": p["outcome"],
                      "article": article},
            "group": {"pmcid": pmcid, "nct": p["nct"], "case": p["case"]}}


def abstract_part(text):
    """The title and the abstract of a converted text: everything before its first line that begins with "BODY."."""
    lines = text.split("\n")
    for k, line in enumerate(lines):
        if line.startswith("BODY."):
            return "\n".join(lines[:k]).rstrip("\n") + "\n"
    return text


# ---------------------------------------------------------------- THE RULE, labels (B), step 5 only

def significance(a):
    """(7) with correction 2: (significant, decided_by, flagged disagreement, percent-read interval)."""
    p = read_p(a.get("pValue"))
    ci = None
    if interval_usable(a):
        pt = norm(a.get("paramType"))
        lo, hi = number(a.get("ciLowerLimit")), number(a.get("ciUpperLimit"))
        null, pct = NULLS[pt], False
        if pt in PERCENT_ROWS and 50 <= lo <= 200 and 50 <= hi <= 200:
            null, pct = 100.0, True
        ci = ((lo > null and hi > null) or (lo < null and hi < null), pct)
    if p is not None:
        sign, x = p
        if sign == "<":
            sig = x <= 0.05
        elif sign in ("<=", "=", ""):
            sig = x < 0.05
        else:
            sig = False
        return sig, "p-value", (ci is not None and ci[0] != sig), False
    if ci is not None:
        return ci[0], "interval", False, ci[1]
    return None, None, False, False


def find_analysis(study, oi, ai):
    oms = study["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"]
    om = oms[oi - 1]
    return om, om["analyses"][ai - 1]


def label_prompt(study, p):
    """(8) and (9): (label or None, details)."""
    om, a = find_analysis(study, p["outcome_index"], p["analysis_index"])
    sig, by, flag, pct = significance(a)
    vals = single_values(om)
    vi, vc = number(vals[p["interv_gid"]]), number(vals[p["comp_gid"]])
    if count_type(om):
        dens = denominators(om)
        vi, vc = vi / number(dens[p["interv_gid"]]), vc / number(dens[p["comp_gid"]])
    info = {"decided_by": by, "flagged": flag, "percent_read": pct, "significant": sig}
    if not sig:
        return "no significant difference", info
    if vi == vc:
        return None, dict(info, excluded="significant with equal values: no direction")
    return ("significantly increased" if vi > vc else "significantly decreased"), info


# ---------------------------------------------------------------- THE BLINDED SAMPLE

def allocate(sizes, total=200, floor=20):
    """{case: n}: each stratum min(floor, size); the rest shared among the strata not taken in full in proportion to
    their sizes by largest remainders, capped at each stratum's size, the excess shared again the same way."""
    alloc = {c: min(floor, n) for c, n in sizes.items()}
    rest = min(total, sum(sizes.values())) - sum(alloc.values())
    while rest > 0:
        open_ = [c for c in sizes if alloc[c] < sizes[c]]
        if not open_:
            break
        weight = sum(sizes[c] for c in open_)
        quotas = {c: rest * sizes[c] / weight for c in open_}
        give = {c: int(quotas[c]) for c in open_}
        left = rest - sum(give.values())
        for c in sorted(open_, key=lambda c: (-(quotas[c] - give[c]), CASES.index(c) if c in CASES else 99))[:left]:
            give[c] += 1
        spent = 0
        for c in open_:
            add = min(give[c], sizes[c] - alloc[c])
            alloc[c] += add
            spent += add
        rest -= spent
        if spent == 0:
            break
    return alloc


def draw(rows, total=200, floor=20, seed=SEED):
    """THE BLINDED SAMPLE's draw from prompts.csv's rows (in its order): [(row, case)] for the drawn prompts."""
    by_case = collections.OrderedDict((c, []) for c in CASES)
    for r in rows:
        by_case.setdefault(r["case"], []).append(r)
    sizes = {c: len(v) for c, v in by_case.items()}
    alloc = allocate(sizes, total, floor)
    picked = []
    for c, items in by_case.items():
        k = alloc.get(c, 0)
        if k:
            for r in random.Random(seed).sample(items, k):
                picked.append((r, c))
    return picked, sizes, alloc


SHEET_FIELDS = ["row", "prompt_id", "treatment", "compared_with", "outcome", "article_link", "answer",
                "sentence_or_table_row", "note"]


def sheet_rows(sample):
    """The readers' sheet: one row a prompt, grouped by article (PMCID, then prompt ID), with no label and no stratum."""
    order = sorted(sample, key=lambda r: (int(str(r["pmcid"]).removeprefix("PMC")), r["id"]))
    return [{"row": k, "prompt_id": r["id"], "treatment": r["intervention"], "compared_with": r["comparator"],
             "outcome": r["outcome"], "article_link": f"https://pmc.ncbi.nlm.nih.gov/articles/{r['pmcid']}/",
             "answer": "", "sentence_or_table_row": "", "note": ""} for k, r in enumerate(order, start=1)]


# ---------------------------------------------------------------- open access (correction 1) and Europe PMC

def oa_lookup(pmcids, workers=8):
    import pmc_to_ei_text as conv
    out = {}

    def one(p):
        meta = conv.pmc_meta(p)
        if not meta:
            return p, {"in_bucket": False, "open_access": False}
        return p, {"in_bucket": True, "open_access": bool(meta.get("is_pmc_openaccess")) and not meta.get("is_retracted"),
                   "is_pmc_openaccess": meta.get("is_pmc_openaccess"), "is_retracted": meta.get("is_retracted"),
                   "license_code": meta.get("license_code"), "version": meta.get("version"),
                   "versions_listed": meta.get("versions_listed"), "xml_url": meta.get("xml_url")}
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for p, v in ex.map(one, sorted(set(pmcids))):
            out[p] = v
    ep = europe_pmc(sorted(set(pmcids)))
    for p in out:
        out[p]["europe_pmc"] = ep.get(p)
    return out


def europe_pmc(pmcids, sleep=0.4):
    out = {}
    for i in range(0, len(pmcids), 50):
        q = " OR ".join(f"PMCID:{x}" for x in pmcids[i:i + 50])
        d = json.loads(get(EPMC + "?" + urllib.parse.urlencode({"query": q, "format": "json", "resultType": "core",
                                                               "pageSize": "100"})))
        for x in d.get("resultList", {}).get("result", []):
            if x.get("pmcid"):
                out[x["pmcid"]] = {"isOpenAccess": x.get("isOpenAccess"), "license": x.get("license")}
        time.sleep(sleep)
    return out


# ---------------------------------------------------------------- the pipeline

def run_articles(snapshot, out_dir, cutoff=CUTOFF, workers=8):
    import pmc_to_ei_text as conv
    out_dir = Path(out_dir)
    studies = list(iter_studies(snapshot))
    pmids = {pmid for s in studies for _, pmid, _ in references(s)}
    pubmed = esummary(pmids)
    for v in pubmed.values():
        v["has_abstract"] = None
    pmcids = set()
    for s in studies:
        for _, pmid, _ in references(s):
            pub = dated(pubmed.get(pmid))
            if pub and pub.get("pmcid") and not is_protocol(pub.get("pubtype")) and article_date(pub) \
                    and article_date(pub) >= cutoff:
                pmcids.add(pub["pmcid"])
    oa = oa_lookup(pmcids, workers)

    def could_serve(pmid):  # dated on or after the cutoff and not a protocol: a possible article of either arm
        pub = dated(pubmed.get(pmid))
        return bool(pub) and not is_protocol(pub.get("pubtype")) and article_date(pub) is not None \
            and article_date(pub) >= cutoff
    want = {pmid for s in studies for _, pmid, _ in references(s) if could_serve(pmid)}
    abstracts = efetch_abstracts(want) if want else {}
    for pmid in want:
        if pmid in pubmed:
            pubmed[pmid]["has_abstract"] = bool((abstracts.get(pmid) or {}).get("sections"))
            pubmed[pmid]["efetch"] = abstracts.get(pmid)
    trials = {}
    for s in studies:
        nct = study_nct(s)
        kind, val = trial_articles(s, pubmed, oa, cutoff)
        if kind == "out":
            trials[nct] = {"arm": "out", "reason": val}
        else:
            order, pmid, typ, pub = val
            trials[nct] = {"arm": kind, "pmid": pmid, "reference_type": typ, "pmcid": pub.get("pmcid"),
                           "results_first_posted": results_first_posted(s)}
    # full texts of the main arm's articles
    arts = out_dir / "articles"
    arts.mkdir(parents=True, exist_ok=True)
    main = sorted({t["pmcid"] for t in trials.values() if t["arm"] == "main"})

    def fetch(p):
        xml, source, md5_ok = conv.fetch_pmc(p.removeprefix("PMC"), {k: v for k, v in (oa[p] or {}).items()}
                                             if oa.get(p, {}).get("in_bucket") else None)
        return p, xml, source, md5_ok
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for p, xml, source, md5_ok in ex.map(fetch, main):
            oa[p]["full_text_source"], oa[p]["md5_ok"] = source, md5_ok
            if xml:
                write_text(arts / f"{p}.xml", xml)
                text, counts = conv.convert(xml)
                write_text(arts / f"{p}.txt", text)
                oa[p]["converted"] = counts
    for nct, t in trials.items():
        if t["arm"] == "main" and not (arts / f"{t['pmcid']}.txt").exists():
            trials[nct] = {"arm": "out", "reason": "the open-access article's full text could not be fetched"}
    write_json(out_dir / "pubmed.json", pubmed)
    write_json(out_dir / "pmc_oa.json", oa)
    write_json(out_dir / "trials.json", trials)
    return trials


def run_prompts(snapshot, out_dir, res_dir, prefix="new_trials", with_csv=True):
    import ei_session9 as e9
    out_dir, res_dir = Path(out_dir), Path(res_dir)
    trials = json.loads((out_dir / "trials.json").read_text())
    pubmed = json.loads((out_dir / "pubmed.json").read_text())
    oa = json.loads((out_dir / "pmc_oa.json").read_text())
    meta = snapshot_meta(snapshot)
    files = {k: [] for k in ("full", "title", "none", "abstract")}
    arm_rows, csv_rows, arm_csv, excl_rows = [], [], [], []
    c = collections.Counter()
    c["studies_in_snapshot"] = meta["n_studies"]
    for s in iter_studies(snapshot):
        nct = study_nct(s)
        t = trials.get(nct, {"arm": "out", "reason": "not in trials.json"})
        c[f"trials_{t['arm']}"] += 1
        if t["arm"] == "out":
            excl_rows.append({"level": "trial", "nct": nct, "rule": "articles", "reason": t["reason"]})
            c[f"trial_out: {t['reason']}"] += 1
            continue
        prompts, excl, counts = structural(s)
        c.update({f"{t['arm']}_{k}": v for k, v in counts.items()})
        for e in excl:
            excl_rows.append({"level": "analysis", "nct": nct, "outcome_index": e["outcome_index"],
                              "analysis_index": e["analysis_index"], "rule": e["rule"], "reason": e["reason"],
                              "arm": t["arm"]})
        if not prompts:
            c[f"{t['arm']}_trials_without_prompt"] += 1
            excl_rows.append({"level": "trial", "nct": nct, "rule": "A", "reason": "no analysis passes THE RULE (A)",
                              "arm": t["arm"]})
            continue
        c[f"{t['arm']}_trials_with_prompts"] += 1
        pub = pubmed.get(t["pmid"], {})
        lic = (oa.get(t["pmcid"]) or {}) if t.get("pmcid") else {}
        base = {"nct": nct, "pmid": t["pmid"], "pmcid": t.get("pmcid") or "",
                "license": lic.get("license_code") or "",
                "license_europe_pmc": ((lic.get("europe_pmc") or {}).get("license") or ""),
                "results_first_posted": t.get("results_first_posted") or "",
                "epub_date": pub.get("epub_date") or "", "epub_precision": pub.get("epub_precision") or "",
                "print_date": pub.get("print_date") or "", "print_precision": pub.get("print_precision") or ""}
        if t["arm"] == "main":
            text = (out_dir / "articles" / f"{t['pmcid']}.txt").read_text(encoding="utf-8")
            title = e9.title_of(text)
            for p in prompts:
                rec = record(p, text, t["pmcid"])
                files["full"].append(rec)
                files["none"].append(json.loads(e9.with_article(json.dumps(rec, ensure_ascii=False), "")))
                if title:
                    files["title"].append(json.loads(e9.with_article(json.dumps(rec, ensure_ascii=False), title)))
                else:
                    c["title_left_out_no_title"] += 1
                files["abstract"].append(dict(rec, state=dict(rec["state"], article=abstract_part(text))))
                csv_rows.append(dict(base, id=prompt_id(p), intervention=p["intervention"],
                                     comparator=p["comparator"], outcome=p["outcome"], outcome_type=p["outcome_type"],
                                     case=p["case"], decided_by=p["decided_by"]))
        else:
            ef = pub.get("efetch") or {}
            text = abstract_text(ef.get("title") or pub.get("title") or "", ef.get("sections") or [])
            for p in prompts:
                arm_rows.append(record(p, text, t.get("pmcid") or ""))
                arm_csv.append(dict(base, id=prompt_id(p), intervention=p["intervention"], comparator=p["comparator"],
                                    outcome=p["outcome"], outcome_type=p["outcome_type"], case=p["case"],
                                    decided_by=p["decided_by"]))
    paths = {}
    for k, rows in files.items():
        paths[f"{prefix}_{k}.jsonl"] = write_jsonl(out_dir / f"{prefix}_{k}.jsonl", rows)
    paths["abstract_arm.jsonl"] = write_jsonl(out_dir / "abstract_arm.jsonl", arm_rows)
    fields = ["id", "nct", "pmid", "pmcid", "intervention", "comparator", "outcome", "outcome_type", "license",
              "license_europe_pmc", "case", "decided_by", "results_first_posted", "epub_date", "epub_precision",
              "print_date", "print_precision"]
    if with_csv:
        write_csv(res_dir / "prompts.csv", csv_rows, fields)
        write_csv(res_dir / "abstract_arm.csv", arm_csv, fields)
        write_csv(res_dir / "exclusions.csv", excl_rows,
                  ["level", "nct", "arm", "outcome_index", "analysis_index", "rule", "reason"])
    c["prompts_main"] = len(csv_rows)
    c["prompts_abstract_arm"] = len(arm_csv)
    c["prompts_by_case_main"] = dict(collections.Counter(r["case"] for r in csv_rows))
    c["prompts_by_license_main"] = dict(collections.Counter(r["license"] or "none" for r in csv_rows))
    c["trials_by_license_main"] = dict(collections.Counter(
        lic or "none" for _, lic in {(r["nct"], r["license"]) for r in csv_rows}))
    return c, paths, csv_rows


def manifest(snapshot, out_dir, res_dir, counts, extra_files):
    meta = snapshot_meta(snapshot)
    names = ["ctgov_snapshot.json.gz", "pubmed.json", "pmc_oa.json", "trials.json", "new_trials_full.jsonl",
             "new_trials_title.jsonl", "new_trials_none.jsonl", "new_trials_abstract.jsonl", "abstract_arm.jsonl"]
    sha = {n: sha256_file(Path(out_dir) / n) for n in names if (Path(out_dir) / n).exists()}
    arts = sorted((Path(out_dir) / "articles").glob("*"))
    sha_articles = {p.name: sha256_file(p) for p in arts}
    for n in extra_files:
        if (Path(res_dir) / n).exists():
            sha["results/session11/new_trials/" + n] = sha256_file(Path(res_dir) / n)
    m = {"rule": "docs/prompt_session11.md: THE NEW-TRIALS SET, THE RULE (A), DECISIONS 3, corrections 1 and 2",
         "snapshot": {"query": meta["query"], "download_started_utc": meta.get("download_started_utc"),
                      "download_finished_utc": meta["download_finished_utc"], "n_studies": meta["n_studies"]},
         "cutoff": CUTOFF.isoformat(), "counts": counts, "sha256": sha, "sha256_articles": sha_articles,
         "note": "No count by answer: no label is computed in this step."}
    write_json(Path(res_dir) / "manifest.json", m)
    return m


# ---------------------------------------------------------------- dev

def run_dev(out_root, res_dir):
    """The dev set: its intermediate files in <out_root>/dev/, its prompts with the rule's labels in
    <out_root>/dev_trials.jsonl, and dev_check.json. Every structural prompt of the 50 trials is labeled (dev is never
    part of the test), whichever arm its article puts the trial in, to exercise the label code."""
    out_root, res_dir = Path(out_root), Path(res_dir)
    out_dir = out_root / "dev"
    ids_path = out_dir / "dev_ids.json.gz"
    n_all, _ = download(DEV_QUERY, ids_path, fields="NCTId", page_size=1000)
    ids = sorted(study_nct(s) for s in iter_studies(ids_path))
    picked = sorted(random.Random(SEED).sample(ids, DEV_N))
    snap = out_dir / "dev_snapshot.json.gz"
    n, _ = download(DEV_QUERY, snap, ids=picked)
    trials = run_articles(snap, out_dir, cutoff=DEV_CUTOFF)
    counts, paths, rows = run_prompts(snap, out_dir, res_dir, prefix="dev", with_csv=False)
    labels, parse, excluded = {}, collections.Counter(), collections.Counter()
    for s in iter_studies(snap):
        prompts, excl, _ = structural(s)
        for e in excl:
            excluded[f"rule {e['rule']}: {e['reason']}"] += 1
        for p in prompts:
            lab, info = label_prompt(s, p)
            labels[prompt_id(p)] = {"label": lab, "arm": trials.get(p["nct"], {}).get("arm"), **info}
        for om in (s.get("resultsSection", {}) or {}).get("outcomeMeasuresModule", {}).get("outcomeMeasures", []) or []:
            for a in om.get("analyses", []) or []:
                pv = a.get("pValue")
                if pv not in (None, "") and read_p(pv) is None:
                    parse[str(pv)] += 1
    dev_records = [dict(json.loads(x), label=(labels.get(json.loads(x)["id"]) or {}).get("label"))
                   for x in (out_dir / "dev_full.jsonl").read_text().splitlines() if x]
    write_jsonl(out_root / "dev_trials.jsonl", dev_records)
    vals = list(labels.values())
    check = {"rule": "docs/prompt_session11.md, THE NEW-TRIALS SET, dev: the same pipeline on 50 trials first posted in "
                     "2024, with the articles' cutoff at 1 January 2024 (the start of the dev range), to find bugs",
             "query": DEV_QUERY, "studies_in_range": n_all, "drawn": DEV_N, "seed": SEED, "drawn_ncts": picked,
             "studies_downloaded": n, "counts": counts, "analysis_exclusions": dict(excluded.most_common()),
             "unparsable_p_values": dict(parse.most_common()),
             "structural_prompts_labeled": len(vals),
             "labels": dict(collections.Counter(x["label"] or "excluded at step 5" for x in vals)),
             "labels_main_arm": dict(collections.Counter(x["label"] or "excluded at step 5" for x in vals
                                                         if x["arm"] == "main")),
             "flagged_disagreements": sum(bool(x["flagged"]) for x in vals),
             "percent_read_intervals": sum(bool(x["percent_read"]) for x in vals),
             "decided_by": dict(collections.Counter(x["decided_by"] for x in vals)),
             "finished_utc": now_utc()}
    write_json(res_dir / "dev_check.json", check)
    return check


# ---------------------------------------------------------------- label and sample (later steps)

def run_label(snapshot, out_dir, res_dir):
    """THE RULE (B) on every prompt (A) kept: the main test's (prompts.csv) and the abstract arm's (abstract_arm.csv),
    whose figures are against the rule's labels only (THE NEW-TRIALS SET). Each row of rule_labels.csv names its arm,
    and rule_label_counts.json counts each arm apart."""
    want = {}
    for arm, name in (("main", "prompts.csv"), ("abstract_arm", "abstract_arm.csv")):
        path = Path(res_dir) / name
        if path.exists():
            want.update({r["id"]: arm for r in read_csv(path)})
    out, c = [], {"main": collections.Counter(), "abstract_arm": collections.Counter()}
    for s in iter_studies(snapshot):
        prompts, _, _ = structural(s)
        for p in prompts:
            pid = prompt_id(p)
            if pid not in want:
                continue
            arm = want[pid]
            lab, info = label_prompt(s, p)
            out.append({"id": pid, "arm": arm, "label": lab or "", "decided_by": info["decided_by"],
                        "flagged": info["flagged"], "percent_read": info["percent_read"],
                        "excluded": info.get("excluded", "")})
            c[arm][lab or "excluded at step 5"] += 1
            c[arm]["flagged_disagreements"] += bool(info["flagged"])
            c[arm]["percent_read_intervals"] += bool(info["percent_read"])
    write_csv(Path(res_dir) / "rule_labels.csv", out, ["id", "arm", "label", "decided_by", "flagged", "percent_read",
                                                      "excluded"])
    write_json(Path(res_dir) / "rule_label_counts.json", {"counts": {k: dict(v) for k, v in c.items()},
                                                          "written_utc": now_utc()})


def run_sample(res_dir, sample_dir):
    rows = read_csv(Path(res_dir) / "prompts.csv")
    picked, sizes, alloc = draw(rows)
    sample = [dict(r, stratum=c) for r, c in picked]
    write_csv(Path(sample_dir) / "sample.csv", sample, ["id", "nct", "pmcid", "stratum", "intervention", "comparator",
                                                         "outcome"])
    sheet = sheet_rows(sample)
    for name in ("sheet_johann.csv", "sheet_stanley.csv"):
        write_csv(Path(sample_dir) / name, sheet, SHEET_FIELDS)
    return {"sizes": sizes, "allocation": alloc, "drawn": len(sample)}


FOUR = ANSWERS + ("can't tell",)
SETTLED_FIELDS = ["row", "prompt_id", "stratum", "johann_answer", "johann_sentence_or_table_row", "johann_note",
                  "stanley_answer", "stanley_sentence_or_table_row", "stanley_note", "settled_answer", "settled_by",
                  "settled_note"]


def canon_answer(text):
    """One of the four answers: spaces trimmed and collapsed, case ignored, a curly apostrophe read as a straight one."""
    a = " ".join(str(text or "").strip().lower().replace("\u2019", "'").split())
    if a not in FOUR:
        raise ValueError(f"not one of the four answers: {text!r}")
    return a


def read_sheet(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def settle(sent, johann, stanley, settling, sample):
    """settled.csv's rows. sent: the sheet as sent; johann, stanley: the sheets as returned; settling: the settling
    sheet as the readers returned it (the prompts on which the two answers differ, with settled_answer filled in);
    sample: sample.csv's rows (for the strata). Every check that fails raises ValueError."""
    fixed = ("row", "prompt_id", "treatment", "compared_with", "outcome", "article_link")
    if not (len(sent) == len(johann) == len(stanley)):
        raise ValueError("the sheets differ in length")
    for s, j, t in zip(sent, johann, stanley):
        for c in fixed:
            if not (s[c] == j[c] == t[c]):
                raise ValueError(f"row {s['row']}: {c} differs from the sheet as sent")
    stratum = {r["id"]: r["stratum"] for r in sample}
    by_id = {r["prompt_id"]: r for r in settling}
    out, differ = [], set()
    for s, j, t in zip(sent, johann, stanley):
        pid = s["prompt_id"]
        ja, sa = canon_answer(j["answer"]), canon_answer(t["answer"])
        row = {"row": s["row"], "prompt_id": pid, "stratum": stratum[pid], "johann_answer": ja,
               "johann_sentence_or_table_row": j["sentence_or_table_row"], "johann_note": j["note"],
               "stanley_answer": sa, "stanley_sentence_or_table_row": t["sentence_or_table_row"],
               "stanley_note": t["note"]}
        if ja == sa:
            if pid in by_id:
                raise ValueError(f"row {s['row']}: the two answers agree, but the prompt is on the settling sheet")
            row.update(settled_answer=ja, settled_by="agreed", settled_note="")
        else:
            differ.add(pid)
            if pid not in by_id:
                raise ValueError(f"row {s['row']}: the two answers differ, but the prompt is not on the settling sheet")
            g = by_id[pid]
            for c in fixed:
                if g[c] != s[c]:
                    raise ValueError(f"row {s['row']}: the settling sheet's {c} differs from the sheet as sent")
            if canon_answer(g["johann_answer"]) != ja or canon_answer(g["stanley_answer"]) != sa:
                raise ValueError(f"row {s['row']}: the settling sheet's first answers differ from the sheets returned")
            if not str(g.get("settled_answer") or "").strip():
                raise ValueError(f"row {s['row']}: no settled answer")
            row.update(settled_answer=canon_answer(g["settled_answer"]), settled_by="settled together",
                       settled_note=g.get("settled_note") or "")
        out.append(row)
    extra = set(by_id) - differ
    if extra:
        raise ValueError(f"the settling sheet holds prompts on which the answers agree: {sorted(extra)[:3]}")
    return out


def run_settle(sample_dir, settling_path):
    d = Path(sample_dir)
    rows = settle(read_sheet(d / "sheet_johann.csv"), read_sheet(d / "returned_johann.csv"),
                  read_sheet(d / "returned_stanley.csv"), read_sheet(settling_path), read_csv(d / "sample.csv"))
    write_csv(d / "settled.csv", rows, SETTLED_FIELDS)
    return {"rows": len(rows), "written": str(d / "settled.csv")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["snapshot", "articles", "prompts", "label", "sample", "dev", "settle"])
    ap.add_argument("--settling", help="settle: the settling sheet as the readers returned it")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--results", default=str(RES))
    ap.add_argument("--sample-dir", default=str(SAMPLE_DIR))
    a = ap.parse_args(argv)
    snap = Path(a.out) / "ctgov_snapshot.json.gz"
    if a.command == "snapshot":
        n, finished = download(QUERY, snap)
        print(json.dumps({"studies": n, "download_finished_utc": finished}))
    elif a.command == "articles":
        trials = run_articles(snap, a.out)
        print(json.dumps(dict(collections.Counter(t["arm"] for t in trials.values()))))
    elif a.command == "prompts":
        counts, paths, _ = run_prompts(snap, a.out, a.results)
        manifest(snap, a.out, a.results, counts, ["prompts.csv", "abstract_arm.csv", "exclusions.csv"])
        print(json.dumps({k: v for k, v in counts.items() if not isinstance(v, dict)}, indent=0))
    elif a.command == "label":
        run_label(snap, a.out, a.results)
    elif a.command == "sample":
        print(json.dumps(run_sample(a.results, a.sample_dir)))
    elif a.command == "dev":
        print(json.dumps(run_dev(a.out, a.results), indent=0)[:4000])
    elif a.command == "settle":
        if not a.settling:
            raise SystemExit("settle needs --settling, the settling sheet as the readers returned it")
        print(json.dumps(run_settle(a.sample_dir, a.settling)))


if __name__ == "__main__":
    main()
