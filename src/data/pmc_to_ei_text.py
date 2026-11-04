"""PMC's JATS XML to Evidence Inference's text format (docs/prompt_session11.md, THE NEW-TRIALS SET; session 11, I-94).

The text, in the order the plan fixes:
- "TITLE: <the article's title>";
- the abstract: the article's main abstract (the first <abstract> without an abstract-type, else the first), each of its
  titled parts after a line "ABSTRACT.<HEADING>:", an untitled abstract after a line "ABSTRACT:";
- the body: each section begins with a line that begins with "BODY." and its heading, the headings of nested sections
  joined by "." and written in upper case, as Evidence Inference's files write them ("BODY.RESULTS.PRIMARY OUTCOME:");
  paragraphs that sit in the body outside any section get the line "BODY.:" (no heading is invented);
- paragraphs separated by blank lines, whitespace inside a paragraph collapsed; list items are paragraphs;
- tables kept as their caption and rows: a first line with the table's label and caption, then one row a line, the cells
  separated by " | " (header rows first, as the XML orders them), then the table's footnotes, one a line, as Evidence
  Inference's texts keep them (correction 7); tables that the XML keeps outside the body (in <floats-group>) follow the
  body after a line "BODY.TABLES:";
- figures kept as their label and caption, joined by one space, as one paragraph (correction 3, part (1), and correction
  4); a figure group's own label and caption come before its figures; figures that the XML keeps outside the body follow
  the floating tables after a line "BODY.FIGURES:";
- a table or figure that the XML places inside a paragraph (or a list item) is written at that place, the paragraph
  split around it (correction 3, part (2), and correction 4);
- left out: references, supplementary material, the back matter (acknowledgments, notes) and everything in the front
  matter but the title and the abstract.

A section's passages are split at blank lines by the release's passage selection (src/tasks/evidence_inference.py,
article_parts), so each paragraph and each table is one passage; a section is a results section when its heading line
matches RESULTS_RE there.

Where the XML comes from (correction 1): the article's latest version in the PMC Cloud Service's bucket pmc-oa-opendata
(the highest version number listed for its PMCID), whose metadata JSON gives is_pmc_openaccess, is_retracted and
license_code and whose XML is checked against the MD5 the JSON gives; Europe PMC's fullTextXML only when the bucket has
no XML. fetch_pmc() returns which source was used.

The converter's check (step 1, before any prompt is built): 40 of EI's training articles, drawn by
random.Random(20261004) (a permutation of the training split's article-ID file in its order, the first 40 whose XML can be
fetched; the others are listed), converted. Since correction 3, part (3), both texts are compared as sequences of
characters: the lower-case letters and digits a to z and 0 to 9, every space and separator removed. An article passes
when (a) the longest common subsequence of characters between EI's own text and the converted text is at least 90 percent
of EI's character count, and (b) EI's results passages (article_parts' results flag on EI's text) are found under a
results heading: the longest common subsequence of their characters and the characters of the converted text's results
passages is at least 90 percent of their character count (vacuous when EI's text has no results passage). The check
passes when every article passes. Run 1 compared words (lower-case runs of letters and digits, stop words kept); its
measures are kept beside the new ones as descriptive figures (coverage_words, results_coverage_words). The figures go to
converter_check.json.

Usage: python3 pmc_to_ei_text.py IN.xml OUT.txt
       python3 pmc_to_ei_text.py --check EI_RAW_DIR OUT_JSON      (cloud workspace: it fetches from PMC)
"""
import hashlib
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "tasks"))

SKIP = {"fig", "fig-group", "supplementary-material", "ref-list", "table-wrap", "table-wrap-group", "graphic",
        "media", "alternatives-graphic", "table-wrap-foot", "fn-group", "ack", "notes", "app-group"}
BLOCK = {"p", "list", "table-wrap", "table-wrap-group", "sec", "disp-quote", "boxed-text", "def-list", "statement",
         "speech", "verse-group", "disp-formula"}
ENTITY_RE = re.compile(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)([A-Za-z][A-Za-z0-9]*);")
NAMED = {"nbsp": " ", "ndash": "–", "mdash": "—", "thinsp": " ", "hellip": "…", "plusmn": "±",
         "times": "×", "le": "≤", "ge": "≥", "deg": "°", "micro": "µ", "minus": "−"}


def local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def collapse(text):
    return " ".join(text.split())


def text_of(el, skip=SKIP):
    """The element's text with the skipped elements (and their text) left out; children's tails kept."""
    parts = []

    def walk(e):
        if e is not el and local(e.tag) in skip:
            return
        if e.text:
            parts.append(e.text)
        for c in e:
            walk(c)
            if c.tail:
                parts.append(c.tail)

    walk(el)
    return collapse("".join(parts))


def parse(xml_text):
    """The parsed root; named HTML entities that XML does not define are replaced first (expat refuses them)."""
    xml_text = re.sub(r"<!DOCTYPE[^>\[]*(\[[^\]]*\])?>", "", xml_text, count=1)
    xml_text = ENTITY_RE.sub(lambda m: NAMED.get(m.group(1), " "), xml_text)
    return ET.fromstring(xml_text)


def find_all(el, name):
    return [e for e in el.iter() if local(e.tag) == name]


def first(el, name):
    for e in el.iter():
        if local(e.tag) == name:
            return e
    return None


FLOATS = {"table-wrap", "table-wrap-group", "fig", "fig-group"}


def segments(el):
    """The element's text split around the tables and figures inside it: a list of ("text", str) and ("float", element)
    in document order. Other skipped elements are left out with their text, as text_of leaves them out."""
    segs, buf = [], []

    def flush():
        t = collapse("".join(buf))
        if t:
            segs.append(("text", t))
        buf.clear()

    def walk(e):
        tag = local(e.tag)
        if e is not el and tag in FLOATS:
            flush()
            segs.append(("float", e))
            return
        if e is not el and tag in SKIP:
            return
        if e.text:
            buf.append(e.text)
        for c in e:
            walk(c)
            if c.tail:
                buf.append(c.tail)

    walk(el)
    flush()
    return segs


def label_caption(el):
    """An element's own label and caption, joined by one space ("" when it has neither)."""
    parts = [text_of(c) for c in el if local(c.tag) in ("label", "caption")]
    return " ".join(p for p in parts if p)


def float_blocks(e):
    """The blocks a table or figure gives: a table its lines as one block; a figure its label and caption."""
    tag = local(e.tag)
    if tag == "table-wrap":
        lines = table_lines(e)
        return ["\n".join(lines)] if lines else []
    if tag == "table-wrap-group":
        return [b for c in e if local(c.tag) == "table-wrap" for b in float_blocks(c)]
    if tag == "fig":
        t = label_caption(e)
        return [t] if t else []
    if tag == "fig-group":
        head = label_caption(e)
        return ([head] if head else []) + [b for c in e if local(c.tag) == "fig" for b in float_blocks(c)]
    return []


def segment_blocks(el, path, out):
    """Appends the element's text and the tables and figures inside it, each at its place."""
    for kind, x in segments(el):
        if kind == "text":
            out.append((path, x))
        else:
            for b in float_blocks(x):
                out.append((path, b))


FOOT_SKIP = SKIP - {"table-wrap-foot", "fn-group"}


def table_lines(tw):
    """A table-wrap's label and caption, then its rows ("cell | cell"), then its footnotes (correction 7: each <fn> of
    its <table-wrap-foot>, or the foot's own text when it holds no <fn>), as a list of lines."""
    head = []
    for c in tw:
        if local(c.tag) in ("label", "caption"):
            t = text_of(c)
            if t:
                head.append(t)
    lines = [" ".join(head)] if head else []
    for tr in (e for e in tw.iter() if local(e.tag) == "tr"):
        cells = [text_of(td) for td in tr if local(td.tag) in ("td", "th")]
        if any(cells):
            lines.append(" | ".join(cells))
    for foot in (e for e in tw if local(e.tag) == "table-wrap-foot"):
        units = [e for e in foot.iter() if local(e.tag) == "fn"] or [foot]
        for u in units:
            t = text_of(u, skip=FOOT_SKIP)
            if t:
                lines.append(t)
    return [ln for ln in lines if ln]


def blocks_of(container, path, out, skip_titles=True):
    """Appends (path, block_text) for the container's paragraphs, lists and tables, in document order; recurses into
    sections with the section's heading added to the path."""
    for c in container:
        tag = local(c.tag)
        if tag in ("title", "label") and skip_titles:
            continue
        if tag == "sec":
            t = first_child(c, "title")
            heading = text_of(t).upper() if t is not None else ""
            blocks_of(c, path + [heading] if heading else path, out)
        elif tag == "p":
            segment_blocks(c, path, out)
        elif tag in FLOATS:
            for b in float_blocks(c):
                out.append((path, b))
        elif tag == "list":
            for item in (e for e in c if local(e.tag) == "list-item"):
                segment_blocks(item, path, out)
        elif tag in ("disp-quote", "boxed-text", "statement", "def-list", "speech", "verse-group"):
            blocks_of(c, path, out)
        elif tag == "disp-formula":
            t = text_of(c)
            if t:
                out.append((path, t))
        elif tag in SKIP:
            continue


def first_child(el, name):
    for c in el:
        if local(c.tag) == name:
            return c
    return None


def main_abstract(front):
    abstracts = find_all(front, "abstract") if front is not None else []
    plain = [a for a in abstracts if not a.get("abstract-type")]
    return (plain or abstracts or [None])[0]


def convert(xml_text):
    """EI-format text for one article, and counts {"body_blocks", "tables", "floats_tables"}."""
    root = parse(xml_text)
    front = first(root, "front")
    title_el = first(front, "article-title") if front is not None else None
    title = text_of(title_el) if title_el is not None else ""
    parts = [f"TITLE: {title}"]
    ab = main_abstract(front)
    if ab is not None:
        ablocks = []
        blocks_of(ab, [], ablocks)
        last = None
        for path, text in ablocks:
            header = "ABSTRACT." + ".".join(path) + ":" if path else "ABSTRACT:"
            parts.append((header + "\n" + text) if header != last else text)
            last = header
    body = first(root, "body")
    bblocks = []
    if body is not None:
        blocks_of(body, [], bblocks)
    last = None
    for path, text in bblocks:
        header = "BODY." + ".".join(path) + ":"
        parts.append((header + "\n" + text) if header != last else text)
        last = header
    floats = first(root, "floats-group")
    ftables = []
    if floats is not None:
        for tw in (e for e in floats.iter() if local(e.tag) == "table-wrap"):
            lines = table_lines(tw)
            if lines:
                ftables.append("\n".join(lines))
    for k, t in enumerate(ftables):
        parts.append(("BODY.TABLES:\n" + t) if k == 0 else t)
    ffigs = []
    if floats is not None:
        for e in floats.iter():
            tag = local(e.tag)
            if tag == "fig-group":
                head = label_caption(e)
                if head:
                    ffigs.append(head)
            elif tag == "fig":
                t = label_caption(e)
                if t:
                    ffigs.append(t)
    for k, t in enumerate(ffigs):
        parts.append(("BODY.FIGURES:\n" + t) if k == 0 else t)
    n_tables = len([e for e in body.iter() if local(e.tag) == "table-wrap"]) if body is not None else 0
    n_figs = len([e for e in body.iter() if local(e.tag) == "fig"]) if body is not None else 0
    return "\n\n".join(parts) + "\n", {"body_blocks": len(bblocks), "tables_in_body": n_tables,
                                       "tables_outside_body": len(ftables), "figures_in_body": n_figs,
                                       "figures_outside_body": len(ffigs), "has_abstract": ab is not None}


# ---------------------------------------------------------------- fetching (cloud workspace)

UA = {"User-Agent": "fiorillo-session11/1.0 (ed-decision-model)"}
BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"


def get(url, tries=5, binary=False):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                data = r.read()
                return data if binary else data.decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def pmc_versions(pmcid):
    """The version numbers the bucket lists for a PMCID ("PMC123"), ascending."""
    pmcid = "PMC" + str(pmcid).removeprefix("PMC")
    xml = get(f"{BUCKET}/?list-type=2&prefix={urllib.parse.quote(pmcid)}.&delimiter=/")
    if not xml:
        return []
    vs = []
    for m in re.finditer(r"<Prefix>" + re.escape(pmcid) + r"\.(\d+)/</Prefix>", xml):
        vs.append(int(m.group(1)))
    return sorted(set(vs))


def pmc_meta(pmcid):
    """The latest version's metadata JSON from the bucket (with "version_used"), or None."""
    pmcid = "PMC" + str(pmcid).removeprefix("PMC")
    vs = pmc_versions(pmcid)
    if not vs:
        return None
    v = vs[-1]
    raw = get(f"{BUCKET}/{pmcid}.{v}/{pmcid}.{v}.json")
    if not raw:
        return None
    meta = json.loads(raw)
    meta["versions_listed"] = vs
    return meta


def epmc_fulltext(pmcid):
    pmcid = "PMC" + str(pmcid).removeprefix("PMC")
    return get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML")


def fetch_pmc(pmcid, meta=None):
    """(xml_text, source, md5_ok): the bucket's XML for the latest version, checked against its MD5; else Europe PMC's
    fullTextXML. source is "pmc_cloud", "europe_pmc" or None."""
    meta = meta if meta is not None else pmc_meta(pmcid)
    if meta and meta.get("xml_url"):
        key, _, query = meta["xml_url"].removeprefix("s3://pmc-oa-opendata/").partition("?")
        want = urllib.parse.parse_qs(query).get("md5", [None])[0]
        data = get(f"{BUCKET}/{key}", binary=True)
        if data is not None:
            ok = (hashlib.md5(data).hexdigest() == want) if want else None
            if ok is not False:
                return data.decode("utf-8"), "pmc_cloud", ok
    text = epmc_fulltext(pmcid)
    if text:
        return text, "europe_pmc", None
    return None, None, None


# ---------------------------------------------------------------- the converter's check

WORD_RE = re.compile(r"[a-z0-9]+")
CHAR_RE = re.compile(r"[a-z0-9]")


def words_all(text):
    return WORD_RE.findall(text.lower())


def chars_all(text):
    """The text's lower-case letters and digits, a to z and 0 to 9, as one string (correction 3, part (3))."""
    return "".join(CHAR_RE.findall(text.lower()))


def lcs_len(a, b):
    """Length of the longest common subsequence of sequences a and b (bit-parallel; Allison and Dix 1986, Hyyro 2004)."""
    if not a or not b:
        return 0
    masks = {}
    for i, t in enumerate(b):
        masks[t] = masks.get(t, 0) | (1 << i)
    full = (1 << len(b)) - 1
    v = full
    for t in a:
        u = v & masks.get(t, 0)
        v = ((v + u) | (v - u)) & full
    return len(b) - bin(v).count("1")


def results_texts(text):
    import evidence_inference as ei
    _, passages = ei.article_parts(text)
    return [t for (_s, _e, t, res) in passages if res]


def results_words(text):
    return [w for t in results_texts(text) for w in words_all(t)]


def r4(x):
    return round(x, 4) if x is not None else None


def check_article(ei_text, ours):
    """Correction 3, part (3): the pass rule on characters; run 1's word measures kept beside them, descriptive."""
    ca, cb = chars_all(ei_text), chars_all(ours)
    cov = lcs_len(ca, cb) / len(ca) if ca else None
    ra = "".join(chars_all(t) for t in results_texts(ei_text))
    rb = "".join(chars_all(t) for t in results_texts(ours))
    rcov = (lcs_len(ra, rb) / len(ra)) if ra else None
    ok = cov is not None and cov >= 0.9 and (rcov is None or rcov >= 0.9)
    wa, wb = words_all(ei_text), words_all(ours)
    wra, wrb = results_words(ei_text), results_words(ours)
    return {"ei_chars": len(ca), "converted_chars": len(cb), "coverage": r4(cov),
            "ei_results_chars": len(ra), "results_coverage": r4(rcov), "pass": ok,
            "coverage_words": r4(lcs_len(wa, wb) / len(wa) if wa else None),
            "results_coverage_words": r4(lcs_len(wra, wrb) / len(wra) if wra else None)}


def run_check(ei_raw, out_json, n=40, seed=20261004):
    ei_raw = Path(ei_raw)
    ids = [x.strip() for x in (ei_raw / "annotations/splits/train_article_ids.txt").read_text().split() if x.strip()]
    order = random.Random(seed).sample(ids, len(ids))
    rows, skipped = [], []
    for pmcid in order:
        if len(rows) >= n:
            break
        ei_path = ei_raw / f"annotations/txt_files/PMC{pmcid}.txt"
        if not ei_path.exists():
            skipped.append({"pmcid": pmcid, "reason": "no EI text file (EI's split file lists it; EI has no text for it)"})
            continue
        ei_text = ei_path.read_text(encoding="utf-8")
        if not ei_text.strip():
            skipped.append({"pmcid": pmcid, "reason": "EI's text is empty"})
            continue
        meta = pmc_meta(pmcid)
        xml, source, md5_ok = fetch_pmc(pmcid, meta)
        if not xml:
            skipped.append({"pmcid": pmcid, "reason": "no XML in the PMC Cloud Service or Europe PMC"})
            continue
        ours, counts = convert(xml)
        r = {"pmcid": pmcid, "source": source, "md5_ok": md5_ok,
             "version": (meta or {}).get("version"), "license_code": (meta or {}).get("license_code")}
        r.update(check_article(ei_text, ours))
        r.update(counts)
        rows.append(r)
        time.sleep(0.3)
    passed = all(r["pass"] for r in rows) and len(rows) == n
    out = {"rule": "docs/prompt_session11.md, THE NEW-TRIALS SET, the converter's check, as corrections 3, 4 and 7 change it "
                   "(characters, not words; figures kept; tables in place; table footnotes kept), and correction 1 for "
                   "the source",
           "seed": seed, "drawn": n, "articles_checked": len(rows), "skipped_before_40": skipped,
           "threshold": 0.9, "unit": "characters", "pass": passed,
           "coverage_min": min((r["coverage"] for r in rows), default=None),
           "results_coverage_min": min((r["results_coverage"] for r in rows if r["results_coverage"] is not None),
                                       default=None),
           "articles": rows}
    Path(out_json).write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) == 3 and argv[0] == "--check":
        out = run_check(argv[1], argv[2])
        print(json.dumps({k: out[k] for k in ("articles_checked", "pass", "coverage_min", "results_coverage_min")}))
        return
    if len(argv) != 2:
        raise SystemExit(__doc__)
    text, _ = convert(open(argv[0], encoding="utf-8").read())
    open(argv[1], "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()
