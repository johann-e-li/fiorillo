"""Session 11's figure check of the report, docs/fiorillo_v0_5_new_trials.md (docs/prompt_session11.md, THE ESTIMATES AND
THE REPORT, step 9).

It reads the report and checks every number, date and time in it against results/session11/figure_sources.json, place by
place, as src/eval/check_preprint_session10.py checks the preprint against its figure_sources.json: each number gets one
of PASS, MISMATCH, or NO SOURCE with its origin. It writes nothing unless --out names a file for the table; it prints a
summary and every row. The check passes with no MISMATCH (and, as read below, no NO SOURCE without its origin).

The places. The report is read in parts: "preamble" (from the start to the first level-2 heading) and
"section:<heading>" for each level-2 heading ("## <heading>", the heading's text as written, without the marks), each up
to the next level-2 heading. Level-3 and deeper headings stay in their section. A heading's own line is not read for
numbers (its number, if any, is part of a name).

What is not a number, and so is not read (removed first): HTML comments, fenced code blocks and code spans in backticks;
links' addresses (the text of a link is kept) and bare addresses; any word that holds a slash or an underscore (file
names, keys, paths); names and identifiers that hold digits (NAMES below: model names, versions, H1 and H2, F1, the
register's rows I-<n>, sessions, steps, corrections and rules by number, SHA-256, licenses, NCT numbers, PMCIDs, arXiv
identifiers, "et al., <year>", labels such as "(7)", tables, figures, sections and appendices by number, and the phrase
"95 percent interval"); and any pattern that figure_sources.json's "skip" list adds. Then dates ("8 October 2026",
"October 2026", "2026-10-08" or "2026-10-08T22:00:24Z"), times ("21:59:43 UTC", "22:00 UTC"), ordinals ("3rd") and numbers
("0.512", "1,218", "-0.031") are read, each as one token, as check_preprint_session10.py reads them.

results/session11/figure_sources.json (written with the report; every path relative to the project folder):
  {"time_utc": "<when it was written>",
   "files": {"<results file>": "<its SHA-256 then>", ...},
   "entries": [{"where": "<place>", "printed": "0.512", "file": "<JSON file>", "key": "<dotted key>",
                "digits": 3, "scale": 1, "thousands": false},
               {"where": "<place>", "printed": "1,218", "derived": "<rule>", "digits": 0, "thousands": true}, ...],
   "dates": [{"where": "<place>", "printed": "8 October 2026", "file": "<JSON file>", "key": "<dotted key>",
              "format": "date" | "month_year" | "time_minutes" | "time_seconds" | "iso_date" | "iso_time"}, ...],
   "origins": [{"where": ["<place>", ...], "printed": "200", "origin": "<where it comes from>"}, ...],
   "skip": ["<a regular expression of a name to remove before numbers are read>", ...]}
  A key is dotted, a list element picked by its place (a number) or by its fields (name[field=value,other=value]), as
  check_preprint_session10.py's resolve() reads it. The value prints as fmt(value, digits, scale, thousands): scale 100
  for a share printed as a percentage, thousands for a separator. A date's file value is a time written
  "YYYY-MM-DDTHH:MM:SSZ", "YYYY-MM-DD HH:MM:SS" or "YYYY-MM-DD". A derived entry is computed again here by one of these
  rules, the values read from their files: "<file> <key> minus|plus|times|divided by <file> <key>", "rows of <CSV file>",
  "rows of <CSV file> whose <column> is <value>", "the length of <file> <key>".

How each number is checked.
- PASS: an entry registered for the number's place and printed exactly as the number checks: its value, read again from
  its file and key (or computed again by its rule), prints as the entry says.
- MISMATCH: entries are registered for that place and print, and none of them checks (its file now gives another value,
  or the value cannot be read or computed).
- NO SOURCE: no entry is registered for that place and print. It names its origin when figure_sources.json's origins give
  one for that place and print (a setting fixed in the plan, a date, a count stated in a cited document).
Reported beside the rows, without changing them: entries registered for a place and print that the check did not read
there (a number since changed in the text, or one the reading missed), and results files whose SHA-256 differs from the
one figure_sources.json recorded (every value is read again from the files as they are now, so a changed file shows as a
MISMATCH only where its printed value changed).

How the plan's open points are read here:
- "PASS, MISMATCH, or NO SOURCE with its origin; it passes with no MISMATCH": a number with neither a registered source
  nor an origin is not one of the three outcomes the plan allows; it is reported as NO SOURCE without an origin and, as
  session 10's check (check_preprint_session10.py) failed such a number, the check does not pass while one remains. A
  stale results file, or a registered entry the check did not read, is reported and does not by itself fail the check.
- The places are the report's level-2 sections, since a Markdown report has no "% SECTION:" markers and its tables sit
  inside its sections.
- Exit status: 0 when the check passes, 1 when it does not, 2 when the report or figure_sources.json cannot be read.

Usage (from the project folder or with --root):
  python3 src/eval/check_session11_figures.py              # prints the summary and every row
  python3 src/eval/check_session11_figures.py --list       # prints every number by place, checks nothing
  python3 src/eval/check_session11_figures.py --out FILE   # also writes the rows as a Markdown table to FILE
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = "docs/fiorillo_v0_5_new_trials.md"
SOURCES = "results/session11/figure_sources.json"
PLAN = "docs/prompt_session11.md, THE ESTIMATES AND THE REPORT (the figure check)"

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE = re.compile(r"\b\d{1,2} (?:" + MONTHS + r") \d{4}\b")
MONTH_YEAR = re.compile(r"\b(?:" + MONTHS + r") \d{4}\b")
ISO = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}Z)?(?![\w:-])")
TIME = re.compile(r"\b\d{2}:\d{2}(?::\d{2})? UTC\b")
ORDINAL = re.compile(r"(?<![\w.])\d+(?:st|nd|rd|th)\b")
NUMBER = re.compile(r"(?<![\w.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w.]?\w)")

# Names and identifiers that hold digits; removed before numbers are read.
NAMES = [
    r"Qwen3-4B-Instruct-2507", r"Qwen3-4B-Base", r"\bQwen3\b", r"Evidence Inference 2\.0", r"\bv\d+(?:\.\d+)+\b",
    r"\bH\d+\b", r"\b(?:macro-)?F1\b", r"\bI-\d+\b", r"\bsessions? \d+(?: (?:to|and) \d+)?\b",
    r"\b[Ss]teps? \d+(?: (?:to|and) \d+)?\b", r"\b[Cc]orrections? \d+(?: (?:to|and) \d+)?\b",
    r"\b[Rr]ules? \d+(?: (?:to|and) \d+)?\b", r"\bDECISIONS \d+\b", r"\bSHA-256\b", r"\bCC BY(?:-[A-Z]+)*(?: \d\.\d)?",
    r"\bCC0(?: 1\.0)?", r"\bApache(?: License)?,? (?:version )?2\.0\b", r"\bTRIPOD-LLM\b", r"\bNCT\d{8}\b", r"\bPMC\d+\b",
    r"\bPMID:? ?\d+\b", r"\barXiv:\d{4}\.\d{4,5}(?:v\d+)?\b", r"\bet al\.,? \d{4}[a-z]?\b", r"\bH100\b",
    r"\((?:\d{1,2}|[a-zA-Z])\)", r"\b95 percent (?:\w+ ){0,3}?(?:intervals?|bounds?)\b",
    r"\b(?:Supplementary )?(?:Tables?|Figures?|Sections?|Appendix|Appendices)\.? \d+[A-Za-z]?(?: (?:to|and) \d+[A-Za-z]?)?\b",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fmt(value, digits, scale=1.0, thousands=False):
    """A number as the report prints it (check_preprint_session10.py's rule)."""
    v = float(value) * scale
    if thousands and digits == 0:
        return f"{int(round(v)):,}"
    text = f"{v:,.{digits}f}" if thousands else f"{v:.{digits}f}"
    if re.fullmatch(r"-0(\.0+)?", text):
        text = text[1:]
    return text


def segments(key):
    """A dotted key's segments; a dot inside a selector's brackets does not split, nor one written as a backslash and a
    dot (a key that itself holds a dot)."""
    out, depth, cur, i = [], 0, "", 0
    while i < len(key):
        ch = key[i]
        if ch == "\\" and key[i + 1:i + 2] == ".":
            cur += "."
            i += 2
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "." and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
        i += 1
    out.append(cur)
    return out


def resolve(data, key):
    """The value at a dotted key; name[f=v,g=w] picks the one list element whose fields match (a comma inside a value is
    written as a backslash and a comma)."""
    cur = data
    for seg in segments(key):
        m = re.fullmatch(r"([^\[]+)(?:\[(.+)\])?", seg)
        name, sel = m.group(1), m.group(2)
        cur = cur[int(name)] if name.isdigit() and isinstance(cur, list) else cur[name]
        if sel:
            conds = [c.replace("\\,", ",").split("=", 1) for c in re.split(r"(?<!\\),", sel)]
            hits = [x for x in cur if all(str(x.get(f)) == v for f, v in conds)]
            if len(hits) != 1:
                raise KeyError(f"{key}: {len(hits)} elements match [{sel}]")
            cur = hits[0]
    return cur


def date_text(t, form):
    """A date or time as the report prints it: "day Month year" (no leading zero), "HH:MM UTC" or "HH:MM:SS UTC"."""
    if form == "date":
        return f"{t.day} {t.strftime('%B')} {t.year}"
    if form == "time_minutes":
        return t.strftime("%H:%M") + " UTC"
    if form == "time_seconds":
        return t.strftime("%H:%M:%S") + " UTC"
    if form == "month_year":
        return f"{t.strftime('%B')} {t.year}"
    if form == "iso_date":
        return t.strftime("%Y-%m-%d")
    if form == "iso_time":
        return t.strftime("%Y-%m-%dT%H:%M:%SZ")
    raise ValueError(form)


def parse_time(text):
    for f in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(str(text), f)
        except ValueError:
            continue
    raise ValueError(f"not a time: {text!r}")


# ---------------------------------------------------------------- reading the Markdown report

def strip_markdown(text):
    """The report's text with what is not a figure removed: comments, code, links' addresses, paths and keys."""
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"(?ms)^[ \t]*```.*?^[ \t]*```[ \t]*$", " ", text)
    text = re.sub(r"`[^`\n]*`", " ", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r" \1 ", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r" \1 ", text)
    text = re.sub(r"<https?://[^>]*>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\S*[/_]\S*", " ", text)
    text = text.replace("|", " ").replace("**", " ").replace("*", " ")
    return text


def places(doc_text):
    """[(place, body)]: "preamble", then "section:<heading>" for each level-2 heading; heading lines are not bodies."""
    out, name, body = [], "preamble", []
    for line in doc_text.split("\n"):
        m = re.match(r"^##[ \t]+(.+?)[ \t]*#*[ \t]*$", line)
        if m and not line.startswith("###"):
            out.append((name, "\n".join(body)))
            name, body = "section:" + m.group(1).strip(), []
        elif re.match(r"^#{1,6}[ \t]", line):
            continue
        else:
            body.append(line)
    out.append((name, "\n".join(body)))
    return out


def tokens(text, extra_names=()):
    """(kind, token, context) for every date, time, ordinal and number in plain text, names removed first."""
    for pat in list(NAMES) + list(extra_names):
        text = re.sub(pat, " ", text)
    flat = re.sub(r"\s+", " ", text)
    taken = [False] * len(flat)
    found = []
    for kind, pat in (("date", DATE), ("date", MONTH_YEAR), ("date", ISO), ("time", TIME), ("ordinal", ORDINAL),
                      ("number", NUMBER)):
        for m in pat.finditer(flat):
            if any(taken[m.start():m.end()]):
                continue
            for k in range(m.start(), m.end()):
                taken[k] = True
            ctx = flat[max(0, m.start() - 50):m.end() + 30].strip()
            found.append((m.start(), kind, m.group(0), ctx))
    return [(k, t, c) for _, k, t, c in sorted(found)]


def read_numbers(doc_text, extra_names=()):
    """[(place, kind, token, context)] for the whole report, in order."""
    out = []
    for name, body in places(doc_text):
        for kind, tok, ctx in tokens(strip_markdown(body), extra_names):
            out.append((name, kind, tok, ctx))
    return out


# ---------------------------------------------------------------- checking the registered entries

class Checker:
    def __init__(self, root):
        self.root = Path(root)
        self.cache = {}

    def json(self, rel):
        if rel not in self.cache:
            self.cache[rel] = json.loads((self.root / rel).read_text(encoding="utf-8"))
        return self.cache[rel]

    def csv(self, rel):
        key = ("csv", rel)
        if key not in self.cache:
            with open(self.root / rel, newline="", encoding="utf-8") as f:
                self.cache[key] = list(csv.DictReader(f))
        return self.cache[key]

    def entry(self, e):
        """(status, value found, note) for one entry of figure_sources.json."""
        if "file" in e and "key" in e and "format" in e:
            v = resolve(self.json(e["file"]), e["key"])
            printed = date_text(parse_time(v), e["format"])
            return ("PASS" if printed == e["printed"] else "MISMATCH"), v, f"{e['file']} {e['key']}"
        if "file" in e and "key" in e:
            v = resolve(self.json(e["file"]), e["key"])
            printed = fmt(v, e["digits"], e.get("scale", 1.0), e.get("thousands", False))
            return ("PASS" if printed == e["printed"] else "MISMATCH"), v, f"{e['file']} {e['key']}"
        if "derived" in e:
            v = self.derive(e["derived"])
            if v is None:
                return "MISMATCH", None, "derived, and this check cannot compute it again: " + e["derived"]
            printed = fmt(v, e["digits"], e.get("scale", 1.0), e.get("thousands", False))
            return ("PASS" if printed == e["printed"] else "MISMATCH"), v, "derived: " + e["derived"]
        return "MISMATCH", None, "an entry with neither a file and key nor a derivation"

    def derive(self, how):
        """A derived number computed again here from its files, by its stated rule; None for a rule not known here."""
        m = re.fullmatch(r"(\S+) (\S+) (minus|plus|times|divided by) (\S+) (\S+)", how)
        if m:
            a = float(resolve(self.json(m.group(1)), m.group(2)))
            b = float(resolve(self.json(m.group(4)), m.group(5)))
            op = m.group(3)
            if op == "minus":
                return a - b
            if op == "plus":
                return a + b
            if op == "times":
                return a * b
            return a / b if b else None
        m = re.fullmatch(r"rows of (\S+) whose (\S+) is (.+)", how)
        if m:
            return sum(1 for r in self.csv(m.group(1)) if r.get(m.group(2)) == m.group(3))
        m = re.fullmatch(r"rows of (\S+)", how)
        if m:
            return len(self.csv(m.group(1)))
        m = re.fullmatch(r"the length of (\S+) (\S+)", how)
        if m:
            return len(resolve(self.json(m.group(1)), m.group(2)))
        return None


def check(root=ROOT, doc=DOC, sources=SOURCES):
    """(rows, report facts): rows are (place, kind, token, status, source or origin, value, context)."""
    root = Path(root)
    doc_text = (root / doc).read_text(encoding="utf-8")
    src = json.loads((root / sources).read_text(encoding="utf-8"))
    found = read_numbers(doc_text, src.get("skip", []))
    entries = list(src.get("entries", [])) + list(src.get("dates", []))
    C = Checker(root)
    checked = {}
    for i, e in enumerate(entries):
        try:
            checked[i] = C.entry(e)
        except (KeyError, TypeError, IndexError, ValueError, OSError, ZeroDivisionError) as err:
            checked[i] = ("MISMATCH", None, f"cannot read: {err}")
    by_place = {}
    for i, e in enumerate(entries):
        by_place.setdefault((e["where"], e["printed"]), []).append(i)
    origins = {}
    for o in src.get("origins", []):
        for w in ([o["where"]] if isinstance(o["where"], str) else o["where"]):
            origins.setdefault((w, o["printed"]), []).append(o["origin"])
    rows, read = [], set()
    for where, kind, tok, ctx in found:
        read.add((where, tok))
        hits = by_place.get((where, tok), [])
        if hits:
            states = [checked[i] for i in hits]
            ok = [s for s in states if s[0] == "PASS"]
            s = ok[0] if ok else states[0]
            rows.append((where, kind, tok, "PASS" if ok else "MISMATCH", s[2], s[1], ctx))
        elif (where, tok) in origins:
            rows.append((where, kind, tok, "NO SOURCE", "origin: " + origins[(where, tok)][0], None, ctx))
        else:
            rows.append((where, kind, tok, "NO SOURCE", "", None, ctx))
    unread = sorted({(e["where"], e["printed"]) for e in entries} - read)
    stale = sorted(rel for rel, h in src.get("files", {}).items()
                   if not (root / rel).exists() or sha256_file(root / rel) != h)
    facts = {"unread": unread, "stale": stale, "sources_time_utc": src.get("time_utc")}
    return rows, facts


def verdict(rows):
    """(passes, counts): the check passes with no MISMATCH and no NO SOURCE without its origin."""
    n = {"PASS": 0, "MISMATCH": 0, "NO SOURCE": 0, "NO SOURCE without an origin": 0}
    for r in rows:
        n[r[3]] += 1
        if r[3] == "NO SOURCE" and not r[4]:
            n["NO SOURCE without an origin"] += 1
    return (n["MISMATCH"] == 0 and n["NO SOURCE without an origin"] == 0), n


def value_text(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}" if math.isfinite(value) else str(value)
    return str(value)


def write_table(path, rows, facts, passes, n):
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [f"Figure check of {DOC} against {SOURCES} (src/eval/check_session11_figures.py, {now}): "
             f"{'PASSES' if passes else 'DOES NOT PASS'}; {n['PASS']} PASS, {n['MISMATCH']} MISMATCH, {n['NO SOURCE']} "
             f"NO SOURCE ({n['NO SOURCE without an origin']} without an origin)", "",
             "| # | Place | Number | Status | Source (file and key, derivation or origin) | Value found | Context |",
             "|---|---|---|---|---|---|---|"]
    for k, (where, kind, tok, status, source, value, ctx) in enumerate(rows, 1):
        lines.append(f"| {k} | {where} | {tok} | {status} | {str(source).replace('|', '/')} | {value_text(value)} | "
                     f"{ctx.replace('|', '/')} |")
    if facts["unread"]:
        lines += ["", "Registered but not read in the report: " + "; ".join(f"{w}: {p}" for w, p in facts["unread"])]
    if facts["stale"]:
        lines += ["", "Results files changed since figure_sources.json was written: " + ", ".join(facts["stale"])]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(root=ROOT, doc=DOC, sources=SOURCES, listing=False, out=None):
    root = Path(root)
    try:
        if listing:
            src = json.loads((root / sources).read_text(encoding="utf-8")) if (root / sources).exists() else {}
            for where, kind, tok, ctx in read_numbers((root / doc).read_text(encoding="utf-8"), src.get("skip", [])):
                print(f"{where}\t{kind}\t{tok}\t{ctx}")
            return 0
        rows, facts = check(root, doc, sources)
    except (OSError, ValueError, KeyError, TypeError) as err:
        print(f"the check cannot run: {type(err).__name__}: {err}", flush=True)
        return 2
    passes, n = verdict(rows)
    for r in rows:
        print(f"{r[3]}\t{r[0]}\t{r[2]}\t{r[4]}\t{value_text(r[5])}\t{r[6]}")
    for w, p in facts["unread"]:
        print(f"REGISTERED BUT NOT READ\t{w}\t{p}")
    for rel in facts["stale"]:
        print(f"CHANGED SINCE figure_sources.json WAS WRITTEN\t{rel}")
    print(f"{len(rows)} numbers: {n['PASS']} PASS, {n['MISMATCH']} MISMATCH, {n['NO SOURCE']} NO SOURCE "
          f"({n['NO SOURCE without an origin']} without an origin); registered but not read: {len(facts['unread'])}; "
          f"results files changed: {len(facts['stale'])}; the check {'PASSES' if passes else 'DOES NOT PASS'}", flush=True)
    if out:
        write_table(root / out, rows, facts, passes, n)
    return 0 if passes else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--doc", default=DOC)
    parser.add_argument("--sources", default=SOURCES)
    parser.add_argument("--list", action="store_true", help="print every number by place and check nothing")
    parser.add_argument("--out", default=None, help="also write the rows as a Markdown table to this file")
    args = parser.parse_args(argv)
    return run(args.root, args.doc, args.sources, args.list, args.out)


if __name__ == "__main__":
    sys.exit(main())
