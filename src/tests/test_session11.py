"""Session 11's tests with made-up inputs (docs/prompt_session11.md, steps 1 and 2; correction 6 moves the sample's tests
to before step 3). No test reads a file of the pool."""
import datetime as dt
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data"))
sys.path.insert(0, str(ROOT / "src" / "tasks"))

import ctgov_session11 as ct  # noqa: E402
import pmc_to_ei_text as conv  # noqa: E402


# ---------------------------------------------------------------- made-up records

def analysis(p="0.01", gids=("OG000", "OG001"), ni="SUPERIORITY", param="Mean Difference (Final Values)", ci=None):
    a = {"groupIds": list(gids), "nonInferiorityType": ni, "paramType": param}
    if p is not None:
        a["pValue"] = p
    if ci:
        a.update({"ciNumSides": "TWO_SIDED", "ciPctValue": "95", "ciLowerLimit": ci[0], "ciUpperLimit": ci[1]})
    return a


def measure(title="Pain score", typ="PRIMARY", groups=(("OG000", "Drug A"), ("OG001", "Placebo")),
            values=("2.0", "3.0"), analyses=None, param="MEAN", unit="units on a scale", denoms="default",
            classes=None):
    om = {"type": typ, "title": title, "paramType": param, "unitOfMeasure": unit,
          "groups": [{"id": g, "title": t} for g, t in groups],
          "classes": classes if classes is not None else
          [{"categories": [{"measurements": [{"groupId": g, "value": v} for (g, _), v in zip(groups, values)]}]}],
          "analyses": [analysis()] if analyses is None else analyses}
    if denoms == "default":
        om["denoms"] = [{"units": "Participants", "counts": [{"groupId": g, "value": "50"} for g, _ in groups]}]
    elif denoms is not None:
        om["denoms"] = denoms
    return om


def study(measures, arms=None, nct="NCT09999901", refs=None, posted="2025-06-01"):
    arms = arms if arms is not None else [{"label": "Drug A", "type": "EXPERIMENTAL"},
                                          {"label": "Placebo", "type": "PLACEBO_COMPARATOR"}]
    return {"protocolSection": {"identificationModule": {"nctId": nct},
                                "statusModule": {"resultsFirstPostDateStruct": {"date": posted}},
                                "armsInterventionsModule": {"armGroups": arms},
                                "referencesModule": {"references": refs or []}},
            "resultsSection": {"outcomeMeasuresModule": {"outcomeMeasures": measures}}}


def one(s):
    prompts, excl, _ = ct.structural(s)
    return prompts, excl


def label_of(s, k=0):
    prompts, _ = one(s)
    return ct.label_prompt(s, prompts[k])


# ---------------------------------------------------------------- the p-value reader (THE RULE (7), correction 2)

@pytest.mark.parametrize("text,sig", [
    ("<0.001", True), ("0.049", True), ("0.05", False), ("<=0.05", False), (">0.05", False), ("=0.04", True),
    ("<0.05", True), ("< 0.001", True), (".03", True), ("1.2E-5", True), ("≤0.01", True), ("=0.05", False),
    (">=0.01", False), ("≥0.2", False), ("0.0499", True)])
def test_p_reader_significance(text, sig):
    a = analysis(p=text)
    assert ct.read_p(text) is not None
    assert ct.significance(a)[0] is sig
    assert ct.significance(a)[1] == "p-value"


@pytest.mark.parametrize("text", ["NS", "not significant", "p<0.05", "0.05*", "<0.001 (two-sided)", "", None, "N/A"])
def test_p_reader_unparsable(text):
    assert ct.read_p(text) is None


def test_p_reader_signs():
    assert ct.read_p("≤0.01") == ("<=", 0.01)
    assert ct.read_p("≥ 0.5") == (">=", 0.5)
    assert ct.read_p(".03") == ("", 0.03)
    assert ct.read_p("1.2E-5") == ("", 1.2e-5)


# ---------------------------------------------------------------- the interval's table, percent-read ratios

@pytest.mark.parametrize("param", sorted(ct.NULLS))
def test_null_of_every_row(param):
    null = ct.NULLS[param]
    above = analysis(p=None, param=param.title(), ci=(str(null + 0.1), str(null + 0.5)))
    across = analysis(p=None, param=param.upper(), ci=(str(null - 0.1), str(null + 0.5)))
    below = analysis(p=None, param=param, ci=(str(null - 0.5), str(null - 0.1)))
    assert ct.interval_usable(above) and ct.significance(above)[:2] == (True, "interval")
    assert ct.significance(across)[0] is False
    assert ct.significance(below)[0] is True


def test_other_has_no_null():
    a = analysis(p=None, param="Other", ci=("1", "2"))
    assert not ct.interval_usable(a)
    s = study([measure(analyses=[a])])
    prompts, excl = one(s)
    assert not prompts and excl[0]["rule"] == "2"


def test_interval_needs_two_sided_95_and_both_limits():
    assert not ct.interval_usable(dict(analysis(p=None, param="Odds Ratio (OR)", ci=("1.1", "2")), ciNumSides="ONE_SIDED"))
    assert not ct.interval_usable(dict(analysis(p=None, param="Odds Ratio (OR)", ci=("1.1", "2")), ciPctValue="90"))
    assert not ct.interval_usable(analysis(p=None, param="Odds Ratio (OR)", ci=("NA", "2")))


def test_percent_read_ratio():
    a = analysis(p=None, param="Hazard Ratio (HR)", ci=("80", "95"))
    sig, by, flag, pct = ct.significance(a)
    assert (sig, by, flag, pct) == (True, "interval", False, True)
    assert ct.significance(analysis(p=None, param="Hazard Ratio (HR)", ci=("60", "120")))[0] is False
    # a ratio near 1 is not percent-read
    assert ct.significance(analysis(p=None, param="Hazard Ratio (HR)", ci=("0.8", "0.95")))[3] is False
    # a log ratio row is never percent-read
    assert ct.significance(analysis(p=None, param="Hazard Ratio, Log", ci=("60", "120")))[:2] == (True, "interval")


# ---------------------------------------------------------------- labels: direction, counts, equal values, flags

def test_direction_from_values():
    s = study([measure(values=("5.0", "3.0"))])
    assert label_of(s)[0] == "significantly increased"
    s = study([measure(values=("1.0", "3.0"))])
    assert label_of(s)[0] == "significantly decreased"
    s = study([measure(values=("1.0", "3.0"), analyses=[analysis(p="0.2")])])
    assert label_of(s)[0] == "no significant difference"


def test_count_types_divided_by_denominators():
    # raw counts say larger for the intervention (30 > 20); shares say smaller (0.30 < 0.50)
    den = [{"units": "Participants", "counts": [{"groupId": "OG000", "value": "100"}, {"groupId": "OG001", "value": "40"}]}]
    s = study([measure(param="COUNT_OF_PARTICIPANTS", values=("30", "20"), denoms=den)])
    assert label_of(s)[0] == "significantly decreased"
    s = study([measure(param="NUMBER", unit="Participants", values=("30", "20"), denoms=den)])
    assert label_of(s)[0] == "significantly decreased"
    s = study([measure(param="NUMBER", unit="mg/dL", values=("30", "20"), denoms=den)])
    assert label_of(s)[0] == "significantly increased"  # not a count type: the values themselves


def test_count_units_use_selected_units():
    den = [{"units": "Participants", "counts": [{"groupId": "OG000", "value": "10"}, {"groupId": "OG001", "value": "10"}]},
           {"units": "Eyes", "counts": [{"groupId": "OG000", "value": "100"}, {"groupId": "OG001", "value": "20"}]}]
    om = measure(param="COUNT_OF_UNITS", values=("30", "10"), denoms=den)
    om["denomUnitsSelected"] = "Eyes"
    assert label_of(study([om]))[0] == "significantly decreased"  # 0.30 against 0.50


def test_count_without_denominators_left_out():
    s = study([measure(param="COUNT_OF_PARTICIPANTS", values=("3", "2"), denoms=None)])
    prompts, excl = one(s)
    assert not prompts and excl[0]["rule"] == "4"
    den = [{"units": "Participants", "counts": [{"groupId": "OG000", "value": "0"}, {"groupId": "OG001", "value": "10"}]}]
    prompts, excl = one(study([measure(param="COUNT_OF_PARTICIPANTS", values=("0", "2"), denoms=den)]))
    assert not prompts and excl[0]["rule"] == "4"


def test_equal_values_significant_and_not():
    lab, info = label_of(study([measure(values=("2.0", "2.0"))]))
    assert lab is None and "equal values" in info["excluded"]
    lab, info = label_of(study([measure(values=("2.0", "2.0"), analyses=[analysis(p="0.4")])]))
    assert lab == "no significant difference" and "excluded" not in info


def test_flagged_disagreement_does_not_exclude():
    a = analysis(p="0.01", param="Mean Difference (Final Values)", ci=("-1", "2"))
    lab, info = label_of(study([measure(values=("4", "2"), analyses=[a])]))
    assert lab == "significantly increased" and info["flagged"] is True and info["decided_by"] == "p-value"
    assert "excluded" not in info


# ---------------------------------------------------------------- the structural filters (A)

def test_structural_filters_each():
    cases = {
        "1a": analysis(gids=("OG000", "OG001", "OG002")),
        "1b": analysis(ni="NON_INFERIORITY"),
        "1c": analysis(ni=None),
        "2": analysis(p="NS"),
    }
    for name, a in cases.items():
        prompts, excl = one(study([measure(analyses=[a])]))
        assert not prompts and excl[0]["rule"] == name[0], name
    prompts, excl = one(study([measure(typ="POST_HOC")]))
    assert not prompts and excl[0]["rule"] == "1"
    two_classes = [{"title": "Week 4", "categories": [{"measurements": [{"groupId": "OG000", "value": "1"},
                                                                         {"groupId": "OG001", "value": "2"}]}]},
                   {"title": "Week 8", "categories": [{"measurements": [{"groupId": "OG000", "value": "1"},
                                                                         {"groupId": "OG001", "value": "2"}]}]}]
    prompts, excl = one(study([measure(classes=two_classes)]))
    assert not prompts and excl[0]["rule"] == "4"
    prompts, excl = one(study([measure(values=("NA", "2"))]))
    assert not prompts and excl[0]["rule"] == "4"


def test_structural_reads_no_result():
    # the same record with other p-values, limits and values gives the same prompts
    a1 = study([measure(values=("1", "9"), analyses=[analysis(p="0.001", ci=("1", "2"))])])
    a2 = study([measure(values=("9", "1"), analyses=[analysis(p="0.9", ci=("-5", "7"))])])
    assert one(a1)[0] == one(a2)[0]


def test_cases():
    p, _ = one(study([measure(analyses=[analysis(p=None, param="Mean Difference (Net)", ci=("1", "2"))])]))
    assert p[0]["case"] == "interval only" and p[0]["decided_by"] == "interval"
    p, _ = one(study([measure(analyses=[analysis(p="0.03", param="Odds Ratio (OR)")])]))
    assert p[0]["case"] == "ratio"
    p, _ = one(study([measure()]))
    assert p[0]["case"] == "two groups"


# ---------------------------------------------------------------- arm matching, repeats and duplicates

def test_arm_matching():
    arms = [{"label": "Drug A 10 mg", "type": "EXPERIMENTAL"}, {"label": "Placebo", "type": "PLACEBO_COMPARATOR"}]
    assert ct.match_arm("drug a 10  MG", arms)["label"] == "Drug A 10 mg"          # equal, case and spaces ignored
    assert ct.match_arm("Placebo Group (n=30)", arms)["label"] == "Placebo"       # one arm label inside the title
    assert ct.match_arm("Drug A", arms)["label"] == "Drug A 10 mg"                # the title inside one arm label
    assert ct.match_arm("Something else", arms) is None
    both = [{"label": "Drug", "type": "EXPERIMENTAL"}, {"label": "Drug B", "type": "EXPERIMENTAL"}]
    assert ct.match_arm("Drug B plus Drug", both) is None                          # two labels inside: unmatched


def test_roles():
    groups = {"OG000": {"title": "Drug A"}, "OG001": {"title": "Placebo"}, "OG002": {"title": "Drug B"},
              "OG003": {"title": "Usual care"}}
    arms = [{"label": "Drug A", "type": "EXPERIMENTAL"}, {"label": "Placebo", "type": "PLACEBO_COMPARATOR"},
            {"label": "Drug B", "type": "EXPERIMENTAL"}, {"label": "Usual care", "type": "OTHER"}]
    assert ct.roles(["OG001", "OG000"], groups, arms) == (("OG000", "OG001"), None)
    assert ct.roles(["OG000", "OG002"], groups, arms)[1].endswith("two experimental arms")
    assert ct.roles(["OG000", "OG003"], groups, arms)[1].endswith("with no type")
    arms2 = arms + [{"label": "Sham", "type": "SHAM_COMPARATOR"}]
    groups2 = dict(groups, OG004={"title": "Sham"})
    assert ct.roles(["OG001", "OG004"], groups2, arms2)[1].endswith("two comparator arms")


def test_three_groups_every_eligible_pair():
    arms = [{"label": "Drug A", "type": "EXPERIMENTAL"}, {"label": "Drug B", "type": "EXPERIMENTAL"},
            {"label": "Placebo", "type": "PLACEBO_COMPARATOR"}]
    groups = (("OG000", "Drug A"), ("OG001", "Drug B"), ("OG002", "Placebo"))
    om = measure(groups=groups, values=("1", "2", "3"),
                 analyses=[analysis(gids=("OG000", "OG002")), analysis(gids=("OG001", "OG002")),
                           analysis(gids=("OG000", "OG001"))])
    prompts, excl = one(study([om], arms=arms))
    assert [(p["intervention"], p["comparator"]) for p in prompts] == [("Drug A", "Placebo"), ("Drug B", "Placebo")]
    assert all(p["case"] == "three or more groups" for p in prompts)
    assert excl[0]["rule"] == "3" and excl[0]["analysis_index"] == 3


def test_repeats_and_duplicates():
    om = measure(analyses=[analysis(p="NS"), analysis(p="0.2"), analysis(p="0.01")])
    prompts, excl = one(study([om]))
    assert len(prompts) == 1 and prompts[0]["analysis_index"] == 2       # the first that passes (1) to (4)
    assert [e["rule"] for e in excl] == ["2", "5"]
    twins = [measure(title="Pain score"), measure(title="  pain   SCORE ")]
    prompts, excl = one(study(twins))
    assert len(prompts) == 1 and excl[0]["rule"] == "dup"


def test_prompt_record_has_no_label():
    prompts, _ = one(study([measure()]))
    rec = ct.record(prompts[0], "TITLE: x\n", "PMC1")
    assert rec["id"] == "ct11-NCT09999901-1-1" and rec["qid"] == "evidence_effect"
    assert set(rec["state"]) == {"intervention", "comparator", "outcome", "article"}
    assert "label" not in rec and "target" not in rec


# ---------------------------------------------------------------- PubMed dates and the earlier-article rule

@pytest.mark.parametrize("text,day,precision", [
    ("2025", dt.date(2025, 1, 1), "year"), ("2025 Jun", dt.date(2025, 6, 1), "month"),
    ("2025 Jun 3", dt.date(2025, 6, 3), "day"), ("2025 Jun-Jul", dt.date(2025, 6, 1), "month"),
    ("2025 Spring", dt.date(2025, 3, 1), "season"), ("2025 Winter", dt.date(2024, 12, 1), "season"),
    ("2025 Jun 3-10", dt.date(2025, 6, 3), "day"), ("2025 Dec-2026 Jan", dt.date(2025, 12, 1), "month"),
    ("", None, None), (None, None, None)])
def test_partial_pubmed_dates(text, day, precision):
    assert ct.parse_pubmed_date(text) == (day, precision)


def pub(epub="", print_="", types=("Journal Article",), pmcid=None, has_abstract=True):
    e, ep = ct.parse_pubmed_date(epub)
    p, pp = ct.parse_pubmed_date(print_)
    return {"epub_date": e.isoformat() if e else None, "epub_precision": ep, "print_date": p.isoformat() if p else None,
            "print_precision": pp, "pubtype": list(types), "pmcid": pmcid, "has_abstract": has_abstract}


def test_article_date_is_the_earlier():
    assert ct.article_date(ct.dated(pub("2025 May 2", "2025 Jun"))) == dt.date(2025, 5, 2)
    assert ct.article_date(ct.dated(pub("", "2025 Jun"))) == dt.date(2025, 6, 1)


def test_earlier_article_rule_and_choice():
    refs = [{"pmid": "1", "type": "DERIVED"}, {"pmid": "2", "type": "RESULT"}, {"pmid": "3", "type": "BACKGROUND"}]
    pubmed = {"1": pub("2025 Jul 1", types=("Randomized Controlled Trial",), pmcid="PMC11"),
              "2": pub("2025 Aug 1", pmcid="PMC22"), "3": pub("2020 Jan 1", pmcid="PMC33")}
    oa = {"PMC11": {"open_access": True}, "PMC22": {"open_access": True}}
    kind, c = ct.trial_articles(study([], refs=refs), pubmed, oa)
    assert kind == "main" and c[1] == "2"                                   # the RESULT reference first
    oa2 = {"PMC11": {"open_access": True}, "PMC22": {"open_access": False}}
    kind, c = ct.trial_articles(study([], refs=refs), pubmed, oa2)
    assert kind == "main" and c[1] == "1"
    # an earlier article (not a protocol) leaves the trial out; an earlier protocol does not
    early = dict(pubmed, **{"4": pub("2025 Apr 28")})
    refs4 = refs + [{"pmid": "4", "type": "DERIVED"}]
    assert ct.trial_articles(study([], refs=refs4), early, oa)[0] == "out"
    early_protocol = dict(pubmed, **{"4": pub("2023 Jan 5", types=("Clinical Trial Protocol",))})
    assert ct.trial_articles(study([], refs=refs4), early_protocol, oa)[0] == "main"
    # the cutoff day itself counts
    on = {"5": pub("2025 Apr 29", pmcid="PMC55")}
    assert ct.trial_articles(study([], refs=[{"pmid": "5", "type": "RESULT"}]), on, {"PMC55": {"open_access": True}})[0] \
        == "main"
    # a month-only date in April 2025 reads as 1 April: earlier than the cutoff
    april = {"6": pub("", "2025 Apr", pmcid="PMC66")}
    assert ct.trial_articles(study([], refs=[{"pmid": "6", "type": "RESULT"}]), april, {"PMC66": {"open_access": True}})[0] \
        == "out"


def test_abstract_arm_and_out():
    refs = [{"pmid": "7", "type": "RESULT"}]
    closed = {"7": pub("2025 Sep 9", pmcid="PMC77")}
    assert ct.trial_articles(study([], refs=refs), closed, {"PMC77": {"open_access": False}})[0] == "abstract"
    no_abs = {"7": pub("2025 Sep 9", has_abstract=False)}
    assert ct.trial_articles(study([], refs=refs), no_abs, {})[0] == "out"
    assert ct.trial_articles(study([], refs=[]), {}, {})[0] == "out"


def test_derived_rct_before_other_derived():
    refs = [{"pmid": "8", "type": "DERIVED"}, {"pmid": "9", "type": "DERIVED"}]
    pubmed = {"8": pub("2025 Jun 1", pmcid="PMC8"), "9": pub("2025 Jul 1", types=("Randomized Controlled Trial",),
                                                              pmcid="PMC9")}
    oa = {"PMC8": {"open_access": True}, "PMC9": {"open_access": True}}
    assert ct.trial_articles(study([], refs=refs), pubmed, oa)[1][1] == "9"


# ---------------------------------------------------------------- the converter

XML = """<article><front><article-meta><title-group><article-title>A made-up trial</article-title></title-group>
<abstract><sec><title>Background</title><p>Why we did it.</p></sec><sec><title>Results</title><p>It worked.</p></sec>
</abstract></article-meta></front><body>
<sec><title>Methods</title><p>We randomized 30 people.</p></sec>
<sec><title>Results</title><sec><title>Primary outcome</title><p>Pain fell (Table 1
<table-wrap><label>Table 1</label><caption><p>Pain scores</p></caption><table><tr><th>Group</th><th>Score</th></tr>
<tr><td>Drug</td><td>2.1*</td></tr><tr><td>Placebo</td><td>3.4</td></tr></table>
<table-wrap-foot><fn><p>*p&lt;0.05.</p></fn></table-wrap-foot></table-wrap>) and stayed low.</p>
<fig><label>Figure 1</label><caption><title>Flow</title>
<p>Patients through the trial.</p></caption><graphic/></fig>
</sec></sec>
<ref-list><ref><mixed-citation>Someone 2020.</mixed-citation></ref></ref-list></body></article>"""


def test_converter_made_up_article():
    text, counts = conv.convert(XML)
    assert text.startswith("TITLE: A made-up trial\n\nABSTRACT.BACKGROUND:\nWhy we did it.")
    assert "BODY.RESULTS.PRIMARY OUTCOME:\nPain fell (Table 1\n\nTable 1 Pain scores\nGroup | Score\nDrug | 2.1*\n" \
           "Placebo | 3.4\n*p<0.05.\n\n) and stayed low." in text
    assert "Figure 1 Flow Patients through the trial." in text
    assert "Someone 2020" not in text
    assert counts["tables_in_body"] == 1 and counts["figures_in_body"] == 1
    assert ct.abstract_part(text) == "TITLE: A made-up trial\n\nABSTRACT.BACKGROUND:\nWhy we did it.\n\n" \
                                     "ABSTRACT.RESULTS:\nIt worked.\n"


def test_converter_check_measure():
    r = conv.check_article("Table 1Mean ages(n1=15)12.6±5.7*Mean±SD", "Table 1 Mean ages | (n1=15)\n12.6±5.7\n*Mean±SD")
    assert r["coverage"] == 1.0 and r["pass"] is True


# ---------------------------------------------------------------- THE BLINDED SAMPLE (moved before step 3, correction 6)

def rows_for(sizes):
    rows = []
    for case, n in sizes.items():
        rows += [{"id": f"{case[:3]}-{k:04d}", "case": case, "pmcid": f"PMC{k}"} for k in range(n)]
    return rows


def test_allocation_floor_and_remainder():
    sizes = {"three or more groups": 5, "interval only": 30, "ratio": 100, "two groups": 865}
    alloc = ct.allocate(sizes)
    assert sum(alloc.values()) == 200
    assert alloc["three or more groups"] == 5                       # taken in full
    assert all(alloc[c] >= 20 for c in ("interval only", "ratio", "two groups"))
    # the rest (200 - 5 - 60 = 135) shared among the three not taken in full, in proportion to 30, 100 and 865
    extra = {c: alloc[c] - 20 for c in ("interval only", "ratio", "two groups")}
    assert sum(extra.values()) == 135 and extra["two groups"] > extra["ratio"] > extra["interval only"]


def test_allocation_caps_and_small_pool():
    sizes = {"three or more groups": 25, "interval only": 22, "ratio": 21, "two groups": 40}
    alloc = ct.allocate(sizes)
    assert alloc == sizes                                           # 108 prompts: all of them
    sizes = {"three or more groups": 21, "interval only": 300, "ratio": 2, "two groups": 300}
    alloc = ct.allocate(sizes)
    assert sum(alloc.values()) == 200 and alloc["ratio"] == 2 and alloc["three or more groups"] <= 21


def test_draw_reproducible_and_within_strata():
    sizes = {"three or more groups": 50, "interval only": 40, "ratio": 60, "two groups": 500}
    rows = rows_for(sizes)
    a, _, alloc = ct.draw(rows)
    b, _, _ = ct.draw(list(rows))
    assert [r["id"] for r, _ in a] == [r["id"] for r, _ in b]
    assert len(a) == 200 and len({r["id"] for r, _ in a}) == 200
    got = {c: sum(1 for _, k in a if k == c) for c in sizes}
    assert got == alloc and all(r["case"] == c for r, c in a)


def test_sheet_has_no_label_and_groups_articles():
    rows = [{"id": "ct11-NCT1-1-1", "pmcid": "PMC20", "intervention": "A", "comparator": "B", "outcome": "O"},
            {"id": "ct11-NCT2-1-1", "pmcid": "PMC3", "intervention": "C", "comparator": "D", "outcome": "P"},
            {"id": "ct11-NCT1-2-1", "pmcid": "PMC20", "intervention": "A", "comparator": "B", "outcome": "Q"}]
    sheet = ct.sheet_rows(rows)
    assert [r["prompt_id"] for r in sheet] == ["ct11-NCT2-1-1", "ct11-NCT1-1-1", "ct11-NCT1-2-1"]
    assert sheet[0]["article_link"] == "https://pmc.ncbi.nlm.nih.gov/articles/PMC3/"
    assert set(ct.SHEET_FIELDS) == set(sheet[0]) and all(r["answer"] == "" for r in sheet)


# ==============================================================================================================
# Tests of THE REGISTRATION's estimators (ppi_session11.py), the new trials' scoring and claims
# (new_trials_session11.py) and the rule's labels on both arms (ctgov_session11.py label), with made-up inputs only.
import csv
import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for sub in ("src/eval", "src/data", "src/tasks"):
    sys.path.insert(0, str(ROOT / sub))

import ppi_session11 as ppi  # noqa: E402
import new_trials_session11 as nt  # noqa: E402
import ctgov_session11 as ct  # noqa: E402


# ---------------------------------------------------------------- made-up designs

def made_up_design(rng, strata=(("two groups", 30, 5), ("ratio", 10, 3), ("interval only", 3, 2),
                                ("three or more groups", 8, 4)), sample_share=0.4):
    """Trials with several prompts each in each stratum, and a sample drawn within strata."""
    ids, st, tr, sampled = [], [], [], []
    k = 0
    for h, n_trials, per in strata:
        for t in range(n_trials):
            for _ in range(rng.randint(1, per)):
                pid = f"p{k}"
                ids.append(pid)
                st.append(h)
                tr.append(f"{h}-t{t}")
                k += 1
        rows = [i for i, s in enumerate(st) if s == h]
        take = max(2, int(round(sample_share * len(rows))))
        sampled += [ids[i] for i in rng.sample(rows, take)]
    return ppi.Design(ids, st, tr, sampled)


def test_ppi_interval_covers_a_known_mean_in_at_least_90_of_100():
    rng = random.Random(20261004)
    mu, covered = 0.6, 0
    for rep in range(100):
        d = made_up_design(rng)
        nprng = np.random.default_rng(rng.randrange(2 ** 32))
        trials = sorted(set(t for h in d.strata for t in d.trials[h]))
        effect = {t: nprng.normal(0, 0.15) for t in trials}
        trial_of = {}
        for h in d.strata:
            for row, j in zip(d.rows[h], d.tix[h]):
                trial_of[row] = d.trials[h][j]
        y = np.array([mu + effect[trial_of[i]] + nprng.normal(0, 0.2) for i in range(d.n)])
        f = y + 0.25 + nprng.normal(0, 0.1, d.n)  # a biased, noisy proxy
        counts = d.counts(1000, 7 + rep)
        est, _ = ppi.ppi_mean(d, f, y, counts)
        iv = ppi.interval(est)
        covered += iv["low"] <= mu <= iv["high"]
    assert covered >= 90


def test_ppi_mean_without_correction_is_the_full_mean():
    d = ppi.Design(["a", "b", "c", "d"], ["two groups", "two groups", "ratio", "ratio"], ["t1", "t2", "t3", "t3"],
                   ["a", "c"])
    f = np.array([1.0, 3.0, 5.0, 7.0])
    est, _ = ppi.ppi_mean(d, f, f, d.counts(10, 1))
    assert est[0] == pytest.approx(f.mean())


def test_ppi_mean_correction_by_hand():
    d = ppi.Design(["a", "b", "c", "d"], ["two groups", "two groups", "ratio", "ratio"], ["t1", "t2", "t3", "t4"],
                   ["a", "c"])
    f = np.array([1.0, 3.0, 5.0, 7.0])
    y = np.array([2.0, 0.0, 4.0, 0.0])  # read only at a and c
    est, _ = ppi.ppi_mean(d, f, y, d.counts(10, 1))
    # two groups: mean f 2 + (2 - 1) = 3; ratio: mean f 6 + (4 - 5) = 5; weights 0.5 and 0.5
    assert est[0] == pytest.approx(4.0)


def test_ratio_for_the_domain_by_hand():
    d = ppi.Design(["a", "b", "c", "d"], ["two groups"] * 4, ["t1", "t2", "t3", "t4"], ["a", "b", "c", "d"])
    f = np.array([1.0, 1.0, 1.0, 1.0])
    y = np.array([2.0, 4.0, 9.0, 9.0])
    reported = np.array([1, 1, 0, 0])
    r, notes = ppi.ppi_ratio(d, f, y, reported, d.counts(20, 1))
    # every prompt sampled: the ratio is the mean of y over the reported prompts
    assert r[0] == pytest.approx(3.0)
    assert notes["nonpositive_share_resamples"] >= 0


def test_counts_rows():
    d = made_up_design(random.Random(1))
    c = d.counts(50, 3)
    for h in d.strata:
        assert np.all(c[h][0] == 1)
        assert np.all(c[h][1:].sum(1) == len(d.trials[h]))


def test_stratum_without_sample_is_refused():
    with pytest.raises(ValueError):
        ppi.Design(["a", "b"], ["two groups", "ratio"], ["t1", "t2"], ["a"])


def test_macro_f1_from_cells_matches_counts():
    labels = np.array([0, 0, 1, 2, 2, 2, 1, 0])
    preds = np.array([0, 1, 1, 2, 0, 2, 1, 0])
    cells = np.zeros((3, 3))
    for a, b in zip(labels, preds):
        cells[a, b] += 1 / len(labels)
    assert ppi.macro_f1_from_cells(cells) == pytest.approx(nt._macro_f1(labels, preds))


def test_macro_f1_from_cells_clips_negative_cells():
    cells = np.array([[0.4, -0.05, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.35]])
    assert ppi.macro_f1_from_cells(cells) == pytest.approx(1.0)


def test_system_estimates_equal_plain_figures_when_proxy_is_exact():
    rng = np.random.default_rng(5)
    n = 60
    ids = [f"p{i}" for i in range(n)]
    strata = ["two groups"] * 40 + ["ratio"] * 20
    trials = [f"t{i // 3}" for i in range(n)]
    d = ppi.Design(ids, strata, trials, ids[::3] + ids[40:45])
    probs = rng.dirichlet(np.ones(3), n)
    labels = rng.integers(0, 3, n)
    out, _ = ppi.system_estimates(d, probs, labels, labels, d.counts(30, 2))
    assert out["loss"][0] == pytest.approx(np.mean(-np.log(probs[np.arange(n), labels])))
    assert out["accuracy"][0] == pytest.approx(np.mean(probs.argmax(1) == labels))
    assert out["macro_f1"][0] == pytest.approx(nt._macro_f1(labels, probs.argmax(1)))


def test_canon_answer():
    assert ppi.canon_answer("can’t tell") == "can't tell"
    assert ppi.canon_answer(" Significantly  Increased ") == "significantly increased"
    with pytest.raises(ValueError):
        ppi.canon_answer("maybe")


# ---------------------------------------------------------------- claims and readings

def iv(est, lo, hi):
    return {"estimate": est, "low": lo, "high": hi}


def write_new_trials(path, h1, h2, gain):
    path.write_text(json.dumps({"differences": {"h1_loss_full_minus_prior": h1, "h2_loss_full_minus_title": h2,
                                                "title_gain_macro_f1_over_none": gain}}))


def test_h2_not_run_when_h1_fails(tmp_path):
    p = tmp_path / "new_trials.json"
    write_new_trials(p, iv(-0.1, -0.3, 0.02), iv(-0.5, -0.6, -0.4), iv(0.1, 0.05, 0.15))
    c = nt.claims(p)
    assert c["H1"]["verdict"] == "fails"
    assert c["H2"]["verdict"].startswith("not tested")
    assert "estimate" not in c["H2"]


def test_h1_then_h2(tmp_path):
    p = tmp_path / "new_trials.json"
    write_new_trials(p, iv(-0.5, -0.7, -0.3), iv(-0.1, -0.2, 0.01), iv(0.1, 0.05, 0.15))
    c = nt.claims(p)
    assert c["H1"]["verdict"] == "passes" and c["H2"]["verdict"] == "fails"
    write_new_trials(p, iv(-0.5, -0.7, -0.3), iv(-0.1, -0.2, -0.01), iv(0.1, 0.05, 0.15))
    assert nt.claims(p)["H2"]["verdict"] == "passes"


@pytest.mark.parametrize("lo,hi,reading", [
    (0.01, 0.2, "titles give away results"), (-0.02, 0.04, "titles give away little"),
    (-0.02, 0.05, "not settled"), (-0.02, 0.06, "not settled"), (0.0, 0.03, "titles give away little"),
    (-0.08, -0.01, "not settled")])
def test_title_reading(lo, hi, reading):
    assert nt.title_reading(iv(0.0, lo, hi)) == reading


def test_score_and_claims_refuse_without_settled(tmp_path):
    with pytest.raises(SystemExit):
        nt.require_settled(tmp_path)
    with pytest.raises(SystemExit):
        nt.score(tmp_path, tmp_path, tmp_path)


# ---------------------------------------------------------------- agreement

def test_cohen_kappa_by_hand():
    a = [0, 0, 1, 1, 2, 3]
    b = [0, 1, 1, 1, 2, 3]
    # po = 5/6; pe = (2*1 + 2*3 + 1*1 + 1*1) / 36 = 10/36
    assert nt.cohen_kappa(a, b) == pytest.approx((5 / 6 - 10 / 36) / (1 - 10 / 36))


def test_clopper_pearson_edges():
    lo, hi = nt.clopper_pearson(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.35
    lo, hi = nt.clopper_pearson(10, 10)
    assert hi == 1.0 and 0.65 < lo < 0.75


def test_agreement_weights_and_cant_tell():
    sample = [{"id": f"s{i}", "stratum": "two groups" if i < 4 else "ratio"} for i in range(6)]
    settled = {f"s{i}": {"johann_answer": a, "stanley_answer": b, "settled_answer": c}
               for i, (a, b, c) in enumerate([
                   ("significantly increased", "significantly increased", "significantly increased"),
                   ("no significant difference", "can’t tell", "no significant difference"),
                   ("can't tell", "can't tell", "can't tell"),
                   ("significantly decreased", "significantly decreased", "significantly decreased"),
                   ("significantly increased", "no significant difference", "significantly increased"),
                   ("no significant difference", "no significant difference", "no significant difference")])}
    rule = {"s0": 0, "s1": 2, "s2": 0, "s3": 0, "s4": 0, "s5": 1}
    out = nt.agreement(sample, settled, rule, {"two groups": 0.75, "ratio": 0.25})
    assert out["cant_tell_share"]["settled"] == pytest.approx(1 / 6)
    assert out["cant_tell_share"]["stanley"] == pytest.approx(2 / 6)
    two = out["rule_agreement"]["by_stratum"]["two groups"]
    assert (two["agree"], two["n"]) == (2, 3)
    ratio = out["rule_agreement"]["by_stratum"]["ratio"]
    assert (ratio["agree"], ratio["n"]) == (1, 2)
    assert out["rule_agreement"]["overall_weighted"] == pytest.approx(0.75 * 2 / 3 + 0.25 * 1 / 2)


# ---------------------------------------------------------------- the rule's labels on both arms (step 5's code)

def write_snapshot(path, studies):
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        f.write('{"api": "x", "query": "q", "ids": null, "fields": "all", "download_started_utc": "2026-10-08 00:00:00"')
        f.write(', "studies": [\n')
        f.write(",\n".join(json.dumps(s) for s in studies))
        f.write('\n],\n' + json.dumps({"download_finished_utc": "2026-10-08 00:01:00", "n_studies": len(studies),
                                         "last_update": {}})[1:] + "\n")


def made_up_study(nct, p):
    return {"protocolSection": {"identificationModule": {"nctId": nct},
                                "statusModule": {"resultsFirstPostDateStruct": {"date": "2025-06-01"}},
                                "armsInterventionsModule": {"armGroups": [{"label": "Drug A", "type": "EXPERIMENTAL"},
                                                                          {"label": "Placebo",
                                                                           "type": "PLACEBO_COMPARATOR"}]},
                                "referencesModule": {"references": []}},
            "resultsSection": {"outcomeMeasuresModule": {"outcomeMeasures": [{
                "type": "PRIMARY", "title": "Pain score", "paramType": "MEAN", "unitOfMeasure": "points",
                "groups": [{"id": "OG000", "title": "Drug A"}, {"id": "OG001", "title": "Placebo"}],
                "classes": [{"categories": [{"measurements": [{"groupId": "OG000", "value": "2.0"},
                                                              {"groupId": "OG001", "value": "3.0"}]}]}],
                "denoms": [{"units": "Participants", "counts": [{"groupId": "OG000", "value": "50"},
                                                                {"groupId": "OG001", "value": "50"}]}],
                "analyses": [{"groupIds": ["OG000", "OG001"], "nonInferiorityType": "SUPERIORITY",
                              "paramType": "Mean Difference (Final Values)", "pValue": p}]}]}}}


def test_rule_labels_cover_both_arms(tmp_path):
    snap = tmp_path / "ctgov_snapshot.json.gz"
    write_snapshot(snap, [made_up_study("NCT09999901", "0.01"), made_up_study("NCT09999902", "0.40")])
    for name, nct in (("prompts.csv", "NCT09999901"), ("abstract_arm.csv", "NCT09999902")):
        with open(tmp_path / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "nct"])
            w.writerow([f"ct11-{nct}-1-1", nct])
    ct.run_label(snap, tmp_path, tmp_path)
    rows = {r["id"]: r for r in csv.DictReader(open(tmp_path / "rule_labels.csv"))}
    assert rows["ct11-NCT09999901-1-1"]["arm"] == "main"
    assert rows["ct11-NCT09999901-1-1"]["label"] == "significantly decreased"
    assert rows["ct11-NCT09999902-1-1"]["arm"] == "abstract_arm"
    assert rows["ct11-NCT09999902-1-1"]["label"] == "no significant difference"
    counts = json.loads((tmp_path / "rule_label_counts.json").read_text())["counts"]
    assert counts["main"]["significantly decreased"] == 1
    assert counts["abstract_arm"]["no significant difference"] == 1


# ---------------------------------------------------------------- the simulation runs on made-up files

def test_simulation_smoke(tmp_path):
    rng = random.Random(3)
    prompts = tmp_path / "prompts.csv"
    with open(prompts, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "nct", "case"])
        for i in range(40):
            w.writerow([f"ct11-N{i // 4}-1-{i}", f"N{i // 4}", "two groups" if i < 30 else "ratio"])
    sample = tmp_path / "sample.csv"
    with open(sample, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id"])
        for i in list(range(0, 30, 2)) + [30, 33, 36]:
            w.writerow([f"ct11-N{i // 4}-1-{i}"])
    recs = tmp_path / "records.jsonl"
    full, title = tmp_path / "full.csv", tmp_path / "title.csv"
    with open(full, "w", newline="") as ff, open(title, "w", newline="") as ft, open(recs, "w") as fr:
        wf, wt = csv.writer(ff), csv.writer(ft)
        wf.writerow(["id", "label", "p0", "p1", "p2"])
        wt.writerow(["id", "label", "p0", "p1", "p2"])
        for i in range(60):
            lab = rng.randrange(3)
            p = [0.1, 0.1, 0.1]
            p[lab] = 0.8
            wf.writerow([f"e{i}", lab] + p)
            wt.writerow([f"e{i}", lab, 0.4, 0.3, 0.3])
            fr.write(json.dumps({"id": f"e{i}", "group": {"pmcid": str(i // 3)}}) + "\n")
    cal = tmp_path / "calibration.json"
    cal.write_text(json.dumps({"family": "temperature", "params": [0.5]}))
    out = ppi.simulate(prompts, sample, full, title, cal, [0.3, 0.25, 0.45], recs, replications=3, resamples=200)
    for e in ("0.05", "0.10", "0.20"):
        assert out["by_error_rate"][e]["h1_half_width"]["mean"] > 0
        assert out["by_error_rate"][e]["h2_half_width"]["mean"] > 0


def test_temperature_matches_the_project_calibration():
    sys.path.insert(0, str(ROOT / "src"))
    from eval import calibration_family_cv as cf
    rng = np.random.default_rng(11)
    raw = rng.dirichlet(np.ones(3), 20)
    for param in (0.2929051083469259, -0.5, 3.0):
        want = cf.apply_family("temperature", [param], np.log(np.maximum(raw, 1e-300)))
        assert np.allclose(ppi.temperature_calibrate(raw, param), want)


# ---------------------------------------------------------------- settled.csv from the sheets (ctgov_session11.py settle)

def sheet(rows):
    base = []
    for k, (pid, ans) in enumerate(rows, start=1):
        base.append({"row": str(k), "prompt_id": pid, "treatment": f"T{k}", "compared_with": f"C{k}",
                     "outcome": f"O{k}", "article_link": f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{k}/",
                     "answer": ans, "sentence_or_table_row": f"row {k}" if ans else "", "note": ""})
    return base


def settling_rows(sent, johann, stanley, settled):
    out = []
    for s, j, t in zip(sent, johann, stanley):
        if ct.canon_answer(j["answer"]) != ct.canon_answer(t["answer"]):
            out.append({**{c: s[c] for c in ("row", "prompt_id", "treatment", "compared_with", "outcome",
                                               "article_link")},
                        "johann_answer": j["answer"], "stanley_answer": t["answer"],
                        "settled_answer": settled.get(s["prompt_id"], ""), "settled_note": ""})
    return out


def test_settle_builds_every_row():
    ids = ["a", "b", "c"]
    sent = sheet([(p, "") for p in ids])
    jo = sheet([("a", "significantly increased"), ("b", "can’t tell"), ("c", "no significant difference")])
    st = sheet([("a", "significantly increased"), ("b", "no significant difference"), ("c", "No significant difference")])
    sample = [{"id": p, "stratum": "two groups"} for p in ids]
    rows = ct.settle(sent, jo, st, settling_rows(sent, jo, st, {"b": "no significant difference"}), sample)
    got = {r["prompt_id"]: (r["settled_answer"], r["settled_by"]) for r in rows}
    assert got == {"a": ("significantly increased", "agreed"), "b": ("no significant difference", "settled together"),
                   "c": ("no significant difference", "agreed")}
    assert rows[1]["johann_answer"] == "can't tell"


def test_settle_refuses_gaps_and_strays():
    ids = ["a", "b"]
    sent = sheet([(p, "") for p in ids])
    jo = sheet([("a", "significantly increased"), ("b", "significantly decreased")])
    st = sheet([("a", "significantly increased"), ("b", "can't tell")])
    sample = [{"id": p, "stratum": "ratio"} for p in ids]
    with pytest.raises(ValueError):  # no settled answer
        ct.settle(sent, jo, st, settling_rows(sent, jo, st, {}), sample)
    stray = settling_rows(sent, jo, st, {"b": "can't tell"}) + [dict(settling_rows(sent, jo, st, {"b": "x"})[0],
                                                                       prompt_id="a", row="1", treatment="T1",
                                                                       compared_with="C1", outcome="O1",
                                                                       article_link=sent[0]["article_link"])]
    with pytest.raises(ValueError):  # a prompt on which the two agree is on the settling sheet
        ct.settle(sent, jo, st, stray, sample)
    changed = [dict(r) for r in st]
    changed[0]["outcome"] = "something else"
    with pytest.raises(ValueError):  # a fixed column changed in a returned sheet
        ct.settle(sent, jo, changed, settling_rows(sent, jo, st, {"b": "can't tell"}), sample)
    with pytest.raises(ValueError):  # not one of the four answers
        ct.settle(sent, jo, st, settling_rows(sent, jo, st, {"b": "probably increased"}), sample)


# ==============================================================================================================
# Tests of src/eval/checks_session11.py with made-up inputs only (docs/prompt_session11.md, THE CHECKS ON EI AND
# PUBMEDQA; step 2). No test reads a file of the project's data, reaches the network or loads a model: the EI files, the
# session 9 records and selection, the PubMedQA items, the predictions and the E-utilities answers are all made up here.
import csv
import json
import random
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "eval"))

import checks_session11 as cs  # noqa: E402

EN_DASH = "\u2013"
RIGHT_QUOTE = "\u2019"


# ---------------------------------------------------------------- a made-up EI layout

ARTICLE_A = ("TITLE: \nA trial of drug X against placebo\n\n\n\n"
             "ABSTRACT.BACKGROUND:\nDrug X may help.\n\n"
             "ABSTRACT.RESULTS:\nPain was lower with drug X than with placebo (p = 0.01). Moreover, nausea was more common "
             "with drug X.\n\n"
             "BODY.METHODS:\nWe randomized 40 patients to drug X or placebo.\n\n"
             "BODY.RESULTS:\nPain was lower with drug X than with placebo (p = 0.01). Sleep improved in both groups alike."
             "\n\n"
             "Nausea was higher with drug X, and patients reported furthermore some dizziness.\n\n"
             "BODY.DISCUSSION:\nDrug X was well tolerated; pain was lower overall.\n")
ARTICLE_B = ("TITLE: A second trial of drug Y\n\n"
             "ABSTRACT:\nWeight was higher and blood pressure was lower with drug Y. Fatigue increased with drug Y.\n\n"
             "BODY.RESULTS:\nFatigue increased with drug Y.\n\n"
             "BODY.MOOD:\nMood scores were reduced with drug Y compared with usual care.\n")
ARTICLE_C = ("TITLE: A third trial of drug Z\n\n"
             "ABSTRACT:\nDrug Z lowered blood glucose at twelve weeks.\n\n"
             "BODY.METHODS:\nAdults with diabetes were randomized.\n\n"
             "BODY.RESULTS:\nDrug Z lowered blood glucose at twelve weeks. The effect was seen in all subgroups.\n\n"
             "BODY.DISCUSSION:\nThese findings agree with earlier work on related drugs.\n\n"
             "BODY.LIMITATIONS:\nThe trial was small and short.\n")
ARTICLE_D = ("TITLE: A fourth trial\n\nABSTRACT:\nNothing changed with drug W.\n\n"
             "BODY.RESULTS:\nNothing changed with drug W.\n")
ARTICLES = {"101": ARTICLE_A, "202": ARTICLE_B, "303": ARTICLE_C, "404": ARTICLE_D}
KEPT = {"101": [1, 2, 3], "202": [0], "303": [0, 1, 2], "404": [0]}

P1_SENTENCE = "Pain was lower with drug X than with placebo (p = 0.01)."
P8_SENTENCE = "Drug Z lowered blood glucose at twelve weeks."
P12_SENTENCE = "The effect was seen in all subgroups."

# pid, PMCID, split, (intervention, comparator, outcome), label, evidence [(sentence, which copy)] or None (offsets -1)
PROMPTS = [
    (1, "101", "test", ("Drug X", "Placebo", "Pain (VAS score)"), 1, [(P1_SENTENCE, 0)]),
    (2, "101", "test", ("Drug X (10 mg, oral)", "Placebo", "Nausea"), 0,
     [("Nausea was higher with drug X, and patients reported furthermore some dizziness.", 0)]),
    (3, "101", "test", ("Drug X", "Placebo", "Sleep quality"), 2, [("Sleep improved in both groups alike.", 0)]),
    (4, "101", "test", ("Drug X", "Placebo " + EN_DASH + " saline", "Nausea frequency"), 0,
     [("Moreover, nausea was more common with drug X.", 0)]),
    (5, "202", "test", ("Drug Y" + RIGHT_QUOTE + "s high-dose arm", "Usual care", "Weight"), 0,
     [("Weight was higher and blood pressure was lower with drug Y.", 0)]),
    (6, "202", "test", ("Drug Y", "Usual care", "Mood scores"), 1,
     [("Mood scores were reduced with drug Y compared with usual care.", 0)]),
    (7, "202", "test", ("Drug Y", "Usual care", "Fatigue"), 0,
     [("Fatigue increased with drug Y.", 0), ("Fatigue increased with drug Y.", 1)]),
    (8, "303", "validation", ("Drug Z", "Placebo", "Blood glucose"), 1, [(P8_SENTENCE, 1)]),
    (9, "303", "validation", ("Drug Z", "Placebo", "Adverse events"), 2, [("The trial was small and short.", 0)]),
    (10, "404", "validation", ("Drug W", "Placebo", "Change"), 2, [("Nothing changed with drug W.", 1)]),
    (11, "303", "validation", ("Drug Z", "Placebo", "HbA1c"), 2, None),
    (12, "303", "validation", ("Drug Z", "Placebo", "Subgroup effect"), 2, [(P12_SENTENCE, 0)]),
]
CLEAN = {8, 9, 11, 12}
CODE_OF_LABEL = {0: 1, 1: -1, 2: 0}
ANN_HEADER = ["", "UserID", "PromptID", "PMCID", "Valid Label", "Valid Reasoning", "Label", "Annotations", "Label Code",
              "In Abstract", "Evidence Start", "Evidence End"]


def span_of(text, sentence, nth=0):
    start = -1
    for _ in range(nth + 1):
        start = text.index(sentence, start + 1)
    return start, start + len(sentence)


def write_lines(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def record(pid, pmcid, split, ico, label):
    text = ARTICLES[pmcid]
    sel = {"prefix_chars": len(cs.article_parts(text)[0]), "passages": KEPT[pmcid]}
    rec = {"id": f"evidence-{pid}", "qid": "evidence_effect",
           "state": {"intervention": ico[0], "comparator": ico[1], "outcome": ico[2],
                     "article": cs.layout(text, sel)["cut"]},
           "label": label, "target": cs.one_hot(label, 3),
           "group": {"source": "evidence_inference_v2", "pmcid": pmcid, "flag": "none", "accepted_labels": [label]}}
    if split == "validation":
        rec["calibrate"] = True
    return rec, sel


def make_layout(tmp, dois=True):
    """The made-up EI layout: raw files, session 9's records and selection, PubMedQA's items and the DOIs."""
    tmp = Path(tmp)
    raw, s9 = tmp / "raw", tmp / "session9"
    (raw / "annotations" / "txt_files").mkdir(parents=True)
    for pmcid, text in ARTICLES.items():
        with open(raw / "annotations" / "txt_files" / f"PMC{pmcid}.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    rows, n = [], 0
    test, val, clean, selection = [], [], [], []
    for pid, pmcid, split, ico, label, evidence in PROMPTS:
        text = ARTICLES[pmcid]
        for sentence, nth in (evidence or [("", None)]):
            s, e = span_of(text, sentence, nth) if nth is not None else (-1, -1)
            rows.append([n, f"u{n}", pid, pmcid, "True", "True", "x", sentence or "a table", CODE_OF_LABEL[label], "False",
                         s, e])
            n += 1
        rec, sel = record(pid, pmcid, split, ico, label)
        selection.append(dict({"id": rec["id"], "pmcid": pmcid, "split": split}, **sel))
        (test if split == "test" else val).append(rec)
        if split == "validation" and pid in CLEAN:
            clean.append(rec)
    # a row that is not accepted (Valid Label False) marks another "lower" in article A: it must be ignored
    s, e = span_of(ARTICLE_A, "pain was lower overall.")
    rows.append([n, "u-bad", 1, "101", "False", "True", "x", "pain was lower overall.", -1, "False", s, e])
    with open(raw / "annotations" / "annotations_merged.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(ANN_HEADER)
        w.writerows(rows)
    write_lines(s9 / "long" / "evidence_effect_test.jsonl", test)
    write_lines(s9 / "long" / "evidence_effect_validation.jsonl", val)
    write_lines(s9 / "clean" / "evidence_effect_validation.jsonl", clean)
    write_lines(s9 / "long" / "article_selection_long.jsonl", selection)
    pqa = [{"id": f"pubmedqa-{k}", "qid": "pubmedqa_answer",
            "state": {"question": f"Does treatment {k} help?",
                      "contexts": [{"section": "BACKGROUND", "text": "Some text."}, {"section": "RESULTS", "text": "More."}]},
            "label": k % 3, "target": cs.one_hot(k % 3, 3), "group": {"source": "pqa_labeled"}} for k in range(1, 7)]
    pqa_test = write_lines(tmp / "public" / "pubmedqa_answer_test.jsonl", pqa)
    dois_path = tmp / "checks" / "ei_test_dois.json"
    if dois:
        cs.write_json(dois_path, {"fetched_utc": "2026-10-20 12:00:00", "by_pmcid": {
            "PMC101": {"pmid": "9001", "doi": "10.1000/a1", "field": "articleids"},
            "PMC202": {"pmid": "9002", "doi": None, "reason": "PubMed's record lists no DOI"}}})
    return {"raw": raw, "s9": s9, "pqa_test": pqa_test, "dois": dois_path, "out": tmp / "checks"}


def run_build(lay, **kw):
    args = dict(raw=lay["raw"], s9=lay["s9"], pqa_test=lay["pqa_test"], dois=lay["dois"], out=lay["out"],
                records_manifest=None)
    args.update(kw)
    return cs.build(**args)


def read_records(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


@pytest.fixture
def built(tmp_path):
    lay = make_layout(tmp_path)
    summary = run_build(lay)
    assert summary["complete"] is True
    lay["manifest"] = json.loads((lay["out"] / "manifest.json").read_text())
    return lay


def cut_of(pmcid):
    text = ARTICLES[pmcid]
    return cs.layout(text, {"prefix_chars": len(cs.article_parts(text)[0]), "passages": KEPT[pmcid]})["cut"]


# ---------------------------------------------------------------- I-104: the words, the rule and the rewrite

def test_listed_words_match_at_word_boundaries_only():
    pat = cs.listed_regex([w for p in cs.PAIRS for w in p])
    text = ("Moreover, more patients; furthermore MORE. Lower-dose, lowered, higher_x, 5more, (less), "
            "Improved and elevated, worsened, reduced; greater smaller increased decreased")
    assert [m.group(0) for m in pat.finditer(text)] == ["more", "MORE", "Lower", "less", "Improved", "elevated",
                                                       "worsened", "reduced", "greater", "smaller", "increased",
                                                       "decreased"]
    for a, b in cs.PAIRS:
        for w in (a, b, a.upper(), b.title()):
            assert [m.group(0) for m in pat.finditer(f"x {w} y")] == [w]
    assert not list(pat.finditer("moreover furthermore lowered highers unless regardless elevation"))


def test_opposites_and_case():
    opp = cs.opposites_of(cs.PAIRS)
    assert {opp[a] for a, _ in cs.PAIRS} == {b for _, b in cs.PAIRS} and opp["less"] == "more"
    assert cs.opposite("Higher", opp) == "Lower" and cs.opposite("HIGHER", opp) == "LOWER"
    assert cs.opposite("increased", opp) == "decreased" and cs.opposite("Worsened", opp) == "Improved"


def test_reversal_plan_needs_exactly_one_listed_word_within_the_cut():
    pat = cs.listed_regex([w for p in cs.PAIRS for w in p])
    text = "Pain was lower with X. Weight was higher and pain lower. Nothing moved. Mood was better, moreover."
    whole = [(0, len(text), 0)]
    s1 = span_of(text, "Pain was lower with X.")
    plan, why = cs.reversal_plan(text, whole, [s1], pat)
    assert why is None and plan["word"] == "lower" and plan["text"] == "Pain was lower with X."
    assert plan["text"][plan["offset"]:plan["offset"] + 5] == "lower"
    plan, why = cs.reversal_plan(text, whole, [span_of(text, "Weight was higher and pain lower.")], pat)
    assert plan is None and "two or more" in why
    plan, why = cs.reversal_plan(text, whole, [span_of(text, "Nothing moved.")], pat)
    assert plan is None and "none of the listed words" in why
    plan, why = cs.reversal_plan(text, whole, [span_of(text, "Mood was better, moreover.")], pat)
    assert plan is None and "none of the listed words" in why  # "moreover" is not "more"
    # outside the cut: the region ends before the span
    plan, why = cs.reversal_plan(text, [(0, 10, 0)], [s1], pat)
    assert plan is None and "not lie wholly within" in why
    # two annotators: one span in the cut and one sentence outside it; only the evidence in the cut counts
    plan, why = cs.reversal_plan(text, [(0, s1[1], 0)], [s1, span_of(text, "Weight was higher and pain lower.")], pat)
    assert why is None and plan["word"] == "lower"
    # two annotators marking two different sentences in the cut, each with a word: two matches
    plan, why = cs.reversal_plan(text, whole, [s1, span_of(text, "Weight was higher and pain lower.")], pat)
    assert plan is None and "two or more" in why


def test_reversal_plan_counts_one_sentence_marked_at_two_places_once():
    pat = cs.listed_regex([w for p in cs.PAIRS for w in p])
    text = "Fatigue increased with Y. Other text. Fatigue increased with Y."
    spans = [span_of(text, "Fatigue increased with Y.", 0), span_of(text, "Fatigue increased with Y.", 1)]
    plan, why = cs.reversal_plan(text, [(0, len(text), 0)], spans, pat)
    assert why is None and plan["word"] == "increased"


def test_reverse_copies_changes_every_copy_and_nothing_else():
    pat, opp = cs.listed_regex([w for p in cs.PAIRS for w in p]), cs.opposites_of(cs.PAIRS)
    sentence = "Pain was lower with X (p = 0.01)."
    cut = f"Intro. {sentence} Moreover pain was lower overall. XPain was lower with X (p = 0.01). End. {sentence}"
    plan, _ = cs.reversal_plan(cut, [(0, len(cut), 0)], [span_of(cut, sentence)], pat)
    new, copies, changed = cs.reverse_copies(cut, plan, cut.index(sentence), opp)
    flipped = sentence.replace("lower", "higher")
    # the two whole copies change; the copy glued to "X" is inside a longer word and stays; nothing else changes
    assert copies == 2 and changed == 2
    assert new == (f"Intro. {flipped} Moreover pain was lower overall. XPain was lower with X (p = 0.01). End. "
                   f"{flipped}")
    assert new.count("pain was lower overall") == 1


def test_reverse_copies_keeps_case_and_handles_phrases():
    pairs = (("more than", "less than"), ("higher", "lower"))
    pat, opp = cs.listed_regex([w for p in pairs for w in p]), cs.opposites_of(pairs)
    assert [m.group(0) for m in pat.finditer("More  than doubled; more\nthan half; moreover than")] == \
        ["More  than", "more\nthan"]
    cut = "Start. More  than half improved. Middle. More  than half improved."
    plan, why = cs.reversal_plan(cut, [(0, len(cut), 0)], [span_of(cut, "More  than half improved.")], pat)
    assert why is None and plan["word"] == "More  than"
    new, copies, changed = cs.reverse_copies(cut, plan, cut.index("More"), opp)
    assert new == "Start. Less than half improved. Middle. Less than half improved." and changed == 2
    cut = "INCREASED AT ONCE."
    plan, _ = cs.reversal_plan(cut, [(0, len(cut), 0)], [(0, len(cut))], cs.listed_regex(["increased", "decreased"]))
    assert cs.reverse_copies(cut, plan, 0, cs.opposites_of([("increased", "decreased")]))[0] == "DECREASED AT ONCE."


def test_exchanged_record():
    rec = {"id": "evidence-5", "qid": "evidence_effect", "state": {"intervention": "A", "comparator": "B",
                                                                   "outcome": "O", "article": "old"},
           "label": 0, "target": [1.0, 0.0, 0.0], "group": {"pmcid": "1", "accepted_labels": [0, 2]}}
    out = cs.exchanged(rec, "new")
    assert out["label"] == 1 and out["target"] == [0.0, 1.0, 0.0] and out["group"]["accepted_labels"] == [1, 2]
    assert out["id"] == "evidence-5" and out["state"]["article"] == "new" and rec["state"]["article"] == "old"
    assert cs.exchanged(dict(rec, label=1, target=[0.0, 1.0, 0.0]), "x")["label"] == 0


# ---------------------------------------------------------------- build on the made-up layout

def test_build_reversal(built):
    recs = {r["id"]: r for r in read_records(built["out"] / "reversal" / "evidence_effect_test.jsonl")}
    assert sorted(recs) == ["evidence-1", "evidence-2", "evidence-4", "evidence-7"]
    counts = built["manifest"]["counts"]["reversal"]
    assert counts["eligible"] == 4 and counts["drawn"] == 4 and counts["labeled_increased_or_decreased"] == 6
    assert counts["left_out"] == {"its evidence within the cut input holds two or more matches of the listed words": 1,
                                  "its annotated evidence does not lie wholly within the cut input": 1,
                                  "labeled no significant difference": 1}
    # the expected answer exchanged
    assert [recs[i]["label"] for i in ("evidence-1", "evidence-2", "evidence-4", "evidence-7")] == [0, 1, 1, 1]
    assert recs["evidence-1"]["target"] == [1.0, 0.0, 0.0] and recs["evidence-1"]["group"]["accepted_labels"] == [0]
    # every copy of the sentence within the cut input changed (the abstract's and the results passage's), nothing else
    cut_a = cut_of("101")
    assert cut_a.count(P1_SENTENCE) == 2
    want = cut_a.replace(P1_SENTENCE, P1_SENTENCE.replace("lower", "higher"))
    assert recs["evidence-1"]["state"]["article"] == want
    assert "pain was lower overall" in want
    assert recs["evidence-2"]["state"]["article"] == cut_a.replace("Nausea was higher with drug X",
                                                                    "Nausea was lower with drug X")
    assert recs["evidence-4"]["state"]["article"] == cut_a.replace("nausea was more common", "nausea was less common")
    cut_b = cut_of("202")
    assert recs["evidence-7"]["state"]["article"] == cut_b.replace("Fatigue increased", "Fatigue decreased")
    rewrites = built["manifest"]["draws"]["reversal"]["rewrites"]
    assert rewrites["evidence-1"] == {"word": "lower", "replacement": "higher", "copies": 2, "changed": 2}
    assert rewrites["evidence-7"]["changed"] == 2
    # IDs, states other than the article, and groups kept
    src = {r["id"]: r for r in read_records(built["s9"] / "long" / "evidence_effect_test.jsonl")}
    for i, r in recs.items():
        assert {k: v for k, v in r["state"].items() if k != "article"} == \
            {k: v for k, v in src[i]["state"].items() if k != "article"}
        assert r["group"]["pmcid"] == src[i]["group"]["pmcid"] and r["qid"] == "evidence_effect"


def test_reversal_draw_is_reproducible(tmp_path):
    lay = make_layout(tmp_path / "a")
    run_build(lay, n_reversal=2)
    m = json.loads((lay["out"] / "manifest.json").read_text())
    eligible = ["evidence-1", "evidence-2", "evidence-4", "evidence-7"]
    drawn = m["draws"]["reversal"]["ids_in_draw_order"]
    assert drawn == random.Random(20261004).sample(eligible, 2)
    lay2 = make_layout(tmp_path / "b")
    run_build(lay2, n_reversal=2)
    assert (lay["out"] / "reversal" / "evidence_effect_test.jsonl").read_bytes() == \
        (lay2["out"] / "reversal" / "evidence_effect_test.jsonl").read_bytes()
    assert [r["id"] for r in read_records(lay["out"] / "reversal" / "evidence_effect_test.jsonl")] == \
        [i for i in eligible if i in drawn]


def test_build_identifier_inputs(built):
    pm = read_records(built["out"] / "pmcid" / "evidence_effect_test.jsonl")
    assert [r["state"]["article"] for r in pm] == ["PMCID: PMC101"] * 4 + ["PMCID: PMC202"] * 3
    assert [r["label"] for r in pm] == [1, 0, 2, 0, 0, 1, 0] and pm[0]["group"]["pmcid"] == "101"
    doi = read_records(built["out"] / "doi" / "evidence_effect_test.jsonl")
    assert [r["id"] for r in doi] == ["evidence-1", "evidence-2", "evidence-3", "evidence-4"]
    assert {r["state"]["article"] for r in doi} == {"DOI: 10.1000/a1"}
    left = built["manifest"]["counts"]["doi"]["left_out_no_doi"]
    assert left["prompts"] == 3 and left["articles"] == 1
    assert left["reasons_by_prompt"] == {"PubMed's record lists no DOI": 3}


def test_build_refuses_a_doi_file_that_lacks_an_article(tmp_path):
    lay = make_layout(tmp_path)
    cs.write_json(lay["dois"], {"by_pmcid": {"PMC101": {"pmid": "1", "doi": "10.1/x"}}})
    with pytest.raises(SystemExit, match="lacks PMC202"):
        run_build(lay)


def test_build_abstract_input(built):
    ab = read_records(built["out"] / "abstract" / "evidence_effect_test.jsonl")
    want_a = ARTICLE_A[:ARTICLE_A.index("BODY.METHODS")].rstrip()
    assert ab[0]["state"]["article"] == want_a and "BODY." not in want_a
    assert want_a.startswith("TITLE: \nA trial") and want_a.endswith("more common with drug X.")
    assert ab[4]["state"]["article"] == ARTICLE_B[:ARTICLE_B.index("BODY.RESULTS")].rstrip()
    assert built["manifest"]["counts"]["abstract"]["articles_without_a_body_line"] == 0
    text = "TITLE: x\n\nABSTRACT:\nNo body here.\n"
    assert cs.article_parts(text)[0] == text.rstrip()


def test_wording_rules():
    assert cs.lower_no_punct("Pain (VAS score)") == "pain vas score"
    assert cs.lower_no_punct("Placebo " + EN_DASH + " saline") == "placebo saline"
    assert cs.lower_no_punct("Drug Y" + RIGHT_QUOTE + "s high-dose arm, 5.0 mg/kg!") == "drug ys highdose arm 50 mgkg"
    assert cs.lower_no_punct("HbA1c <7% + diet") == "hba1c 7 diet"  # "<", "%" and "+" are in string.punctuation
    assert cs.no_parentheses("Pain (VAS score)") == "Pain"
    assert cs.no_parentheses("Drug X (10 mg (oral), daily) twice") == "Drug X twice"
    assert cs.no_parentheses("Drug (a) and drug (b)") == "Drug and drug"
    assert cs.no_parentheses("Unmatched ( bracket") == "Unmatched ( bracket"
    assert cs.no_parentheses("No  brackets here ") == "No  brackets here "
    assert cs.no_parentheses("(primary outcome)") == ""


def test_lower_no_punct_removes_ascii_punctuation_and_unicode_punctuation():
    import string
    assert cs.lower_no_punct(string.punctuation) == ""
    assert cs.lower_no_punct("a" + EN_DASH + "b\u201cc\u201d\u2026d") == "abcd"
    assert cs.lower_no_punct("x \u00b1 y \u2265 z") == "x \u00b1 y \u2265 z"  # symbols, not punctuation


def test_build_wording_inputs(built):
    low = read_records(built["out"] / "lower" / "evidence_effect_test.jsonl")
    assert low[0]["state"]["outcome"] == "pain vas score" and low[0]["state"]["intervention"] == "drug x"
    assert low[3]["state"]["comparator"] == "placebo saline"
    assert low[4]["state"]["intervention"] == "drug ys highdose arm"
    assert low[0]["state"]["article"] == cut_of("101") and low[0]["label"] == 1
    nop = read_records(built["out"] / "noparen" / "evidence_effect_test.jsonl")
    assert nop[0]["state"]["outcome"] == "Pain" and nop[1]["state"]["intervention"] == "Drug X"
    assert nop[2]["state"] == read_records(built["s9"] / "long" / "evidence_effect_test.jsonl")[2]["state"]
    assert built["manifest"]["counts"]["noparen"]["prompts_changed"] == 2
    assert built["manifest"]["counts"]["lower"]["prompts_changed"] == 7
    assert len(low) == len(nop) == 7


# ---------------------------------------------------------------- I-47: the deletion and its control

def test_evidence_deletion_removes_every_copy_and_nothing_else():
    text = "Abstract. Drug Z lowered glucose. Body one.\n\nResults: Drug Z lowered glucose. Body two."
    span = span_of(text, "Drug Z lowered glucose.", 1)
    out, deleted, beyond = cs.evidence_deletion(text, [span])
    assert "Drug Z lowered glucose." not in out and out == text.replace("Drug Z lowered glucose.", "")
    assert beyond == 1 and len(text) - len(out) == 2 * len("Drug Z lowered glucose.")
    assert deleted == [span_of(text, "Drug Z lowered glucose.", 0), span]
    # a copy inside a longer word is not a copy; the marked place itself always goes
    text = "XDrug Z lowered glucose. Drug Z lowered glucose."
    out, _, beyond = cs.evidence_deletion(text, [span_of(text, "Drug Z lowered glucose.", 1)])
    assert out == "XDrug Z lowered glucose. " and beyond == 0


def test_evidence_deletion_leaves_no_copy_made_by_joining():
    # deleting "ab cd" twice leaves "ab " + "cd" joined into a new "ab cd": a second pass removes it
    text = "ab ab cdcd z"
    out, deleted, _ = cs.evidence_deletion(text, [span_of(text, "ab cd")])
    assert "ab cd" not in out
    assert out == cs.remove(text, deleted)


def control_by_hand(text, passages, order, target):
    pieces, total = [], 0
    for i in order:
        if total >= target:
            break
        s, e = passages[i][0], passages[i][1]
        if total + (e - s) <= target:
            pieces.append((s, e))
            total += e - s
        else:
            pieces.append((e - (target - total), e))
            total = target
    return cs.remove(text, pieces), total


def test_control_deletion_same_total_length_from_non_evidence_passages():
    _, passages = cs.article_parts(ARTICLE_C)
    span = span_of(ARTICLE_C, P8_SENTENCE, 1)
    deleted_text, deleted, _ = cs.evidence_deletion(ARTICLE_C, [span])
    target = len(ARTICLE_C) - len(deleted_text)
    assert target == 2 * len(P8_SENTENCE)
    out, draw = cs.control_deletion(ARTICLE_C, passages, deleted, target, random.Random(20261004))
    assert len(ARTICLE_C) - len(out) == target and draw["shortfall"] == 0 and draw["chars"] == target
    assert draw["candidates"] == 3 and 1 not in draw["whole"] and (draw["partial"] or {}).get("passage") != 1
    # the evidence is untouched by the control, and only the drawn passages lost characters
    assert ARTICLE_C.count(P8_SENTENCE) == out.count(P8_SENTENCE) == 2
    order = random.Random(20261004).sample([0, 2, 3], 3)
    assert out == control_by_hand(ARTICLE_C, passages, order, target)[0]
    # the draw is reproducible
    again, draw2 = cs.control_deletion(ARTICLE_C, passages, deleted, target, random.Random(20261004))
    assert again == out and draw2 == draw


def test_control_deletion_partial_and_shortfall():
    text = "TITLE: t\n\nABSTRACT:\na\n\nBODY.X:\n" + "p" * 10 + "\n\n" + "q" * 10 + "\n\n" + "r" * 10 + "\n"
    _, passages = cs.article_parts(text)
    out, draw = cs.control_deletion(text, passages, [], 25, random.Random(1))
    assert len(text) - len(out) == 25 and draw["partial"] is not None and draw["shortfall"] == 0
    out, draw = cs.control_deletion(text, passages, [], 10 ** 6, random.Random(1))
    assert draw["shortfall"] == 10 ** 6 - sum(e - s for s, e, _, _ in passages)


def test_build_deletion_inputs(built):
    dele = read_records(built["out"] / "deletion" / "evidence_effect_validation.jsonl")
    ctl = read_records(built["out"] / "deletioncontrol" / "evidence_effect_validation.jsonl")
    assert [r["id"] for r in dele] == [r["id"] for r in ctl] == ["evidence-8", "evidence-12"]
    assert all(r["calibrate"] is True for r in dele + ctl) and [r["label"] for r in dele] == [1, 2]
    counts = built["manifest"]["counts"]["deletion"]
    assert counts["clean_validation_prompts"] == 4 and counts["eligible"] == 2
    assert counts["left_out"] == {"its annotated evidence does not lie within the cut input": 1,
                                  "no usable evidence offsets": 1}
    # the input is EI's text of the article without the evidence (every copy), not a cut text
    assert dele[0]["state"]["article"] == ARTICLE_C.replace(P8_SENTENCE, "")
    assert dele[1]["state"]["article"] == ARTICLE_C.replace(P12_SENTENCE, "")
    assert P8_SENTENCE not in dele[0]["state"]["article"] and P12_SENTENCE not in dele[1]["state"]["article"]
    # the control: the same total length, from non-evidence passages, by one random.Random(20261004) in order
    _, passages = cs.article_parts(ARTICLE_C)
    rng = random.Random(20261004)
    for r, c, sentence, copies in ((dele[0], ctl[0], P8_SENTENCE, 2), (dele[1], ctl[1], P12_SENTENCE, 1)):
        target = len(ARTICLE_C) - len(r["state"]["article"])
        assert target == copies * len(sentence) and len(ARTICLE_C) - len(c["state"]["article"]) == target
        assert sentence in c["state"]["article"]
        want, _ = control_by_hand(ARTICLE_C, passages, rng.sample([0, 2, 3], 3), target)
        assert c["state"]["article"] == want
    per = built["manifest"]["draws"]["deletion"]["per_prompt"]
    assert per["evidence-8"]["evidence_chars"] == 2 * len(P8_SENTENCE) and per["evidence-8"]["control_shortfall"] == 0
    assert per["evidence-8"]["copies_beyond_the_marked_spans"] == 1
    assert "evidence-10" not in per  # not a clean article


def test_question_records(built):
    q = read_records(built["out"] / "question" / "pubmedqa_answer_test.jsonl")
    src = read_records(built["pqa_test"])
    assert len(q) == 6
    for a, b in zip(q, src):
        assert a["state"] == {"question": b["state"]["question"], "contexts": []}
        assert (a["id"], a["qid"], a["label"], a["target"], a["group"]) == (b["id"], b["qid"], b["label"], b["target"],
                                                                         b["group"])


def test_manifest_hashes_counts_and_draws(built):
    m = built["manifest"]
    assert m["complete"] is True and m["seed"] == 20261004
    for name in cs.INPUTS:
        path = cs.output_path(built["out"], name)
        entry = m["files"][cs.rel(path)]
        assert entry["sha256"] == cs.sha256_file(path) and entry["count"] == len(read_records(path))
        assert entry["input"] == name and entry["check"] == cs.CHECK_OF[name]
    assert m["files"][cs.rel(cs.output_path(built["out"], "pmcid"))]["articles"] == 2
    assert set(m["draws"]) == {"reversal", "deletion"}


def test_build_resumes_and_skips_what_is_built(tmp_path):
    lay = make_layout(tmp_path / "steps")
    seen = []
    for _ in range(len(cs.GROUPS) + 1):
        summary = run_build(lay, max_seconds=0.0)
        seen += summary["built_now"]
        if summary["complete"]:
            break
        assert len(summary["built_now"]) == 1
        assert json.loads((lay["out"] / "manifest.json").read_text())["complete"] is False
    assert summary["complete"] and seen == [g for g, _ in cs.GROUPS]
    again = run_build(lay)
    assert again["built_now"] == [] and len(again["skipped"]) == len(cs.GROUPS)
    full = make_layout(tmp_path / "whole")
    run_build(full)
    for name in cs.INPUTS:
        assert cs.output_path(lay["out"], name).read_bytes() == cs.output_path(full["out"], name).read_bytes()
    # a changed source makes its inputs build again
    path = lay["s9"] / "long" / "evidence_effect_test.jsonl"
    path.write_text(path.read_text() + "\n")
    third = run_build(lay)
    assert "pmcid" in third["built_now"] and "question" in third["skipped"]


def test_build_refuses_a_record_that_is_not_its_cut(tmp_path):
    lay = make_layout(tmp_path)
    path = lay["s9"] / "long" / "evidence_effect_test.jsonl"
    recs = read_records(path)
    recs[0]["state"]["article"] += " extra"
    write_lines(path, recs)
    with pytest.raises(SystemExit, match="differs from the cut"):
        run_build(lay)


def test_build_refuses_a_label_that_is_not_the_accepted_rows(tmp_path):
    lay = make_layout(tmp_path)
    path = lay["s9"] / "long" / "evidence_effect_test.jsonl"
    recs = read_records(path)
    recs[0]["label"] = 2
    write_lines(path, recs)
    with pytest.raises(SystemExit, match="label differs"):
        run_build(lay)


def test_build_checks_session9_files_against_their_manifest(tmp_path):
    lay = make_layout(tmp_path)
    rm = tmp_path / "records_manifest.json"
    cs.write_json(rm, {"sha256": {"files": {"long/evidence_effect_test.jsonl": "0" * 64}}})
    with pytest.raises(SystemExit, match="not session 9's"):
        run_build(lay, records_manifest=rm)


# ---------------------------------------------------------------- dois (the network mocked)

def fake_fetch(calls):
    def fetch(url, data):
        assert url == cs.EUTILS + "/esummary.fcgi"
        q = urllib.parse.parse_qs(data.decode())
        calls.append(q)
        db, ids = q["db"][0], q["id"][0].split(",")
        result = {"uids": []}
        for u in ids:
            if db == "pmc":
                if u == "555":
                    result[u] = {"uid": u, "error": "cannot get document summary"}
                    continue
                arts = [{"idtype": "pmcid", "value": f"PMC{u}"}]
                if u != "444":
                    arts.append({"idtype": "pmid", "value": str(1000 + int(u[0]))})
                result["uids"].append(u)
                result[u] = {"uid": u, "articleids": arts}
            else:
                result["uids"].append(u)
                if u == "1001":
                    result[u] = {"articleids": [{"idtype": "pubmed", "value": u}, {"idtype": "doi", "value": "10.1/aaa"},
                                                {"idtype": "pmc", "value": "PMC111"}]}
                elif u == "1002":
                    result[u] = {"articleids": [{"idtype": "pubmed", "value": u}], "elocationid": "pii: S1. doi: 10.2/bbb."}
                else:
                    result[u] = {"articleids": [{"idtype": "pubmed", "value": u}]}
        return json.dumps({"result": result})
    return fetch


def test_dois_with_the_network_mocked(tmp_path, monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("the network was reached")
    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    ids = tmp_path / "pmcids.txt"
    ids.write_text("PMC111\n222\nPMC333\nPMC444\nPMC555\n")
    calls = []
    out = cs.run_dois(pmcid_list=ids, out=tmp_path / "dois.json", fetch=fake_fetch(calls), sleep=0)
    by = json.loads((tmp_path / "dois.json").read_text())["by_pmcid"]
    assert by["PMC111"] == {"pmid": "1001", "doi": "10.1/aaa", "field": "articleids"}
    assert by["PMC222"] == {"pmid": "1002", "doi": "10.2/bbb", "field": "elocationid"}
    assert by["PMC333"] == {"pmid": "1003", "doi": None, "reason": "PubMed's record lists no DOI"}
    assert by["PMC444"]["doi"] is None and "no PMID" in by["PMC444"]["reason"]
    assert by["PMC555"]["doi"] is None and "not found" in by["PMC555"]["reason"]
    assert out["with_doi"] == 2 and out["without_doi"] == 3 and out["fetched_utc"] and out["fetch_started_utc"]
    assert [c["db"][0] for c in calls] == ["pmc", "pubmed"] and all(c["tool"] == [cs.TOOL] for c in calls)


def test_dois_reads_the_records_pmcids(tmp_path):
    lay = make_layout(tmp_path)
    assert cs.pmcids_of_records(lay["s9"] / "long" / "evidence_effect_test.jsonl") == ["PMC101", "PMC202"]


def test_dois_refuses_a_pubmed_record_of_another_article():
    def fetch(url, data):
        q = urllib.parse.parse_qs(data.decode())
        if q["db"][0] == "pmc":
            return json.dumps({"result": {"uids": ["7"], "7": {"articleids": [{"idtype": "pmid", "value": "70"}]}}})
        return json.dumps({"result": {"uids": ["70"], "70": {"articleids": [{"idtype": "doi", "value": "10.9/z"},
                                                                            {"idtype": "pmc", "value": "PMC8"}]}}})
    got = cs.fetch_dois(["PMC7"], fetch, sleep=0)["by_pmcid"]["PMC7"]
    assert got["doi"] is None and "another PMCID" in got["reason"]


# ---------------------------------------------------------------- readings at, just above and just below their lines

@pytest.mark.parametrize("share,reading", [
    (0.7, cs.FOLLOWS), (0.7 + 1e-9, cs.FOLLOWS), (0.7 - 1e-9, cs.PARTLY), (0.7 - 1e-13, cs.FOLLOWS),
    (140 / 200, cs.FOLLOWS), (139 / 200, cs.PARTLY),
    (0.3, cs.NOT_FOLLOWS), (0.3 + 1e-9, cs.PARTLY), (0.3 - 1e-9, cs.NOT_FOLLOWS), (0.3 + 1e-13, cs.NOT_FOLLOWS),
    (60 / 200, cs.NOT_FOLLOWS), (61 / 200, cs.PARTLY), (0.5, cs.PARTLY), (None, cs.NOT_COMPUTED)])
def test_reversal_reading(share, reading):
    assert cs.reversal_reading(share) == reading


@pytest.mark.parametrize("q,full,prior,reading", [
    (0.75, 0.70, 0.20, cs.FROM_QUESTION), (0.75 + 1e-9, 0.70, 0.20, cs.PARTLY), (0.75 - 1e-9, 0.70, 0.20, cs.FROM_QUESTION),
    (0.65, 0.70, 0.20, cs.FROM_QUESTION), (0.65 - 1e-9, 0.70, 0.20, cs.PARTLY), (0.65 + 1e-9, 0.70, 0.20, cs.FROM_QUESTION),
    (0.25, 0.70, 0.20, cs.LITTLE), (0.25 + 1e-9, 0.70, 0.20, cs.PARTLY), (0.25 - 1e-9, 0.70, 0.20, cs.LITTLE),
    (0.15, 0.70, 0.20, cs.LITTLE), (0.15 - 1e-9, 0.70, 0.20, cs.PARTLY), (0.15 + 1e-9, 0.70, 0.20, cs.LITTLE),
    (0.50, 0.52, 0.48, cs.FROM_QUESTION),  # within both: the full input's reading first
    (0.45, 0.70, 0.20, cs.PARTLY), (None, 0.7, 0.2, cs.NOT_COMPUTED)])
def test_question_reading(q, full, prior, reading):
    assert cs.question_reading(q, full, prior) == reading


@pytest.mark.parametrize("beyond,holds,decision", [
    (0.05, False, cs.I75_NOT), (0.05 + 1e-9, False, cs.I75_NOT), (0.05 - 1e-9, True, cs.I75_JOINS),
    (0.05 - 1e-13, False, cs.I75_NOT), (0.0, True, cs.I75_JOINS), (-0.02, True, cs.I75_JOINS), (0.3, False, cs.I75_NOT),
    (None, None, cs.NOT_COMPUTED)])
def test_i75_decision(beyond, holds, decision):
    assert cs.i75_decision(beyond) == (holds, decision)


# ---------------------------------------------------------------- score

def write_predictions(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "label", "p0", "p1", "p2"])
        for i, label, p in rows:
            w.writerow([i, label] + [repr(float(x)) for x in p])
    return path


def soft(answer, top=0.8):
    p = [(1 - top) / 2] * 3
    p[answer] = top
    return p


def score_layout(built, tmp):
    tmp = Path(tmp)
    release = tmp / "release"
    cs.write_json(release / "evidence_effect" / "calibration.json", {"family": "temperature", "params": [0.0]})
    cs.write_json(release / "pubmedqa_answer" / "calibration.json",
                  {"family": "temperature_intercepts", "params": [0.0, 0.0, 0.0]})
    test = read_records(built["s9"] / "long" / "evidence_effect_test.jsonl")
    val = read_records(built["s9"] / "long" / "evidence_effect_validation.jsonl")
    pqa = read_records(built["pqa_test"])
    ref = tmp / "ref"
    full_test = write_predictions(ref / "s9_ei_wavg_evidence_effect_test.csv",
                                  [(r["id"], r["label"], soft(r["label"])) for r in test])
    none_test = write_predictions(ref / "s9_ei_wavg_none-raw_evidence_effect_test.csv",
                                  [(r["id"], r["label"], soft(2, 0.5)) for r in test])
    original = {"evidence-8": [0.1, 0.8, 0.1], "evidence-12": [0.1, 0.1, 0.8]}
    full_val = write_predictions(ref / "s9_ei_wavg_evidence_effect_validation.csv",
                                 [(r["id"], r["label"], original.get(r["id"], soft(r["label"]))) for r in val])
    pqa_full = write_predictions(ref / "s7_b3_pubmedqa_answer_test.csv", [(r["id"], r["label"], soft(r["label"])) for r in pqa])
    pqa_prior = write_predictions(ref / "prior_pubmedqa_answer_test.csv", [(r["id"], r["label"], [0.5, 0.3, 0.2]) for r in pqa])
    pred = tmp / "predictions"
    rev = {r["id"]: r for r in read_records(built["out"] / "reversal" / "evidence_effect_test.jsonl")}
    follow = {"evidence-1": [0.7, 0.2, 0.1], "evidence-2": [0.2, 0.7, 0.1], "evidence-4": [0.1, 0.8, 0.1],
              "evidence-7": [0.8, 0.1, 0.1]}  # three answer the exchanged expected answer; evidence-7 keeps the original
    write_predictions(pred / "s9_ei_wavg_reversal_evidence_effect_test.csv",
                      [(i, rev[i]["label"], follow[i]) for i in sorted(rev)])
    for name in ("pmcid", "doi", "abstract", "lower", "noparen"):
        recs = read_records(cs.output_path(built["out"], name))
        write_predictions(pred / f"s9_ei_wavg_{name}_evidence_effect_test.csv",
                          [(r["id"], r["label"], soft((r["label"] + k) % 3, 0.6)) for k, r in enumerate(recs)])
    write_predictions(pred / "s9_ei_wavg_deletion_evidence_effect_validation.csv",
                      [("evidence-8", 1, [0.6, 0.3, 0.1]), ("evidence-12", 2, [0.1, 0.2, 0.7])])
    write_predictions(pred / "s9_ei_wavg_deletioncontrol_evidence_effect_validation.csv",
                      [("evidence-8", 1, [0.1, 0.7, 0.2]), ("evidence-12", 2, [0.2, 0.1, 0.7])])
    write_predictions(pred / "s7_b3_question_pubmedqa_answer_test.csv",
                      [(r["id"], r["label"], soft((r["label"] + (k % 2)) % 3, 0.5)) for k, r in enumerate(pqa)])
    return {"checks": built["out"], "predictions": pred, "full_test": full_test, "none_test": none_test,
            "full_validation": full_val, "pqa_full": pqa_full, "pqa_prior": pqa_prior, "release": release,
            "out_ei": tmp / "out" / "checks_ei.json", "out_pqa": tmp / "out" / "pubmedqa_title.json", "resamples": 200}


def test_score_end_to_end(built, tmp_path):
    args = score_layout(built, tmp_path)
    ei, pqa = cs.score(**args)
    assert json.loads(args["out_ei"].read_text()) == json.loads(json.dumps(ei))
    assert json.loads(args["out_pqa"].read_text())["I-50"]["reading"] == pqa["I-50"]["reading"]
    # I-104: three of the four follow the reversal
    r = ei["I-104"]
    assert r["share_following"]["estimate"] == 0.75 and r["share_following"]["count"] == 3 and r["n"] == 4
    assert r["reading"] == cs.FOLLOWS and r["answers"] == {"the exchanged expected answer": 3,
                                                           "the original expected answer": 1,
                                                           "no significant difference": 0}
    assert r["share_following"]["low"] <= 0.75 <= r["share_following"]["high"]
    # I-105 to I-107: beside their references, on the same prompts
    assert ei["I-105"]["pmcid"]["n"] == 7 and ei["I-105"]["doi"]["n"] == 4
    assert ei["I-105"]["doi"]["left_out_no_doi"] == {"prompts": 3, "articles": 1}
    assert ei["I-105"]["pmcid"]["reference_predictions"]["probabilities"].startswith("raw, calibrated here")
    assert ei["I-106"]["abstract"]["reference_predictions"]["probabilities"] == "as written (calibrated)"
    assert ei["I-106"]["abstract"]["reference_name"].startswith("the full article")
    assert ei["I-105"]["doi"]["reference"]["macro_f1"]["estimate"] is not None
    for block in (ei["I-105"]["pmcid"], ei["I-106"]["abstract"], ei["I-107"]["lower"], ei["I-107"]["noparen"]):
        d = block["input_minus_reference"]["macro_f1"]["estimate"]
        assert abs(d - (block["input"]["macro_f1"]["estimate"] - block["reference"]["macro_f1"]["estimate"])) < 1e-12
    full = cs.read_prediction_file(args["full_test"])
    y = np.array([full[f"evidence-{k}"][0] for k in range(1, 8)])
    p = np.array([full[f"evidence-{k}"][1] for k in range(1, 8)])
    assert ei["I-107"]["lower"]["reference"]["macro_f1"]["estimate"] == pytest.approx(cs.macro_f1(y, p))
    assert ei["I-107"]["lower"]["reference"]["log_loss"]["estimate"] == pytest.approx(cs.log_loss(y, p))
    assert "not_scored" in ei["I-107"]["extracted"]
    # I-47
    d = ei["I-47"]
    assert d["n"] == 2 and d["original"]["accuracy"]["estimate"] == 1.0
    assert d["deletion"]["accuracy"]["estimate"] == 0.5 and d["deletioncontrol"]["accuracy"]["estimate"] == 1.0
    assert d["deletion"]["accuracy_change"]["estimate"] == -0.5 and d["deletioncontrol"]["accuracy_change"]["estimate"] == 0.0
    assert d["deletion"]["predicted_answer_probability_change"]["estimate"] == pytest.approx(-0.3)
    assert d["deletioncontrol"]["predicted_answer_probability_change"]["estimate"] == pytest.approx(-0.1)
    assert d["evidence_drop_beyond_control"]["accuracy"]["estimate"] == 0.5
    assert d["evidence_drop_beyond_control"]["predicted_answer_probability"]["estimate"] == pytest.approx(0.2)
    assert d["i75"]["decision"] == cs.I75_NOT and d["i75"]["condition_holds"] is False and d["i75"]["rule"] == cs.I75_RULE
    # I-50
    q = pqa["I-50"]
    assert q["n"] == 6 and q["reading"] == cs.question_reading(q["question"]["macro_f1"]["estimate"],
                                                               q["full_input"]["macro_f1"]["estimate"],
                                                               q["prior"]["macro_f1"]["estimate"])
    assert q["full_input"]["macro_f1"]["estimate"] == 1.0


def test_score_leaves_out_unanswered_prompts_and_counts_them(built, tmp_path):
    args = score_layout(built, tmp_path)
    path = args["predictions"] / "s9_ei_wavg_reversal_evidence_effect_test.csv"
    rows = cs.read_csv(path)
    write_predictions(path, [(r["id"], r["label"], [r["p0"], r["p1"], r["p2"]]) for r in rows[1:]])
    ei, _ = cs.score(**args)
    assert ei["I-104"]["n"] == 3 and ei["I-104"]["left_out_unanswered"] == 1 and ei["I-104"]["drawn"] == 4


def test_score_refuses_another_expected_answer_or_another_prompt(built, tmp_path):
    args = score_layout(built, tmp_path)
    path = args["predictions"] / "s9_ei_wavg_pmcid_evidence_effect_test.csv"
    rows = cs.read_csv(path)
    write_predictions(path, [(r["id"], (int(r["label"]) + 1) % 3 if k == 0 else r["label"], [r["p0"], r["p1"], r["p2"]])
                             for k, r in enumerate(rows)])
    with pytest.raises(SystemExit, match="expected answers differ"):
        cs.score(**args)
    write_predictions(path, [(r["id"], r["label"], [r["p0"], r["p1"], r["p2"]]) for r in rows]
                      + [("evidence-999", 0, [1, 0, 0])])
    with pytest.raises(SystemExit, match="lacks"):
        cs.score(**args)
    write_predictions(path, [(r["id"], -1, [r["p0"], r["p1"], r["p2"]]) for r in rows])  # -1: no label written
    ei, _ = cs.score(**args)
    assert ei["I-105"]["pmcid"]["n"] == 7


def test_score_records_a_missing_pod_file(built, tmp_path):
    args = score_layout(built, tmp_path)
    (args["predictions"] / "s9_ei_wavg_abstract_evidence_effect_test.csv").unlink()
    ei, _ = cs.score(**args)
    assert "does not exist" in ei["I-106"]["abstract"]["not_scored"]


def test_calibrate_temperature_families():
    p = np.array([[0.7, 0.2, 0.1], [0.0, 0.5, 0.5]])
    same = cs.calibrate(p, {"family": "temperature", "params": [0.0]})
    assert np.allclose(same[0], p[0]) and np.all(np.isfinite(same))
    hot = cs.calibrate(p, {"family": "temperature", "params": [np.log(2.0)]})
    z = np.log(p[0]) / 2.0
    assert np.allclose(hot[0], np.exp(z) / np.exp(z).sum())
    clipped = cs.calibrate(p, {"family": "temperature", "params": [10.0]})  # T clipped to 10
    z = np.log(p[0]) / 10.0
    assert np.allclose(clipped[0], np.exp(z) / np.exp(z).sum())
    b = cs.calibrate(p[:1], {"family": "temperature_intercepts", "params": [0.0, 1.0, -1.0]})
    z = np.log(p[0]) + np.array([0.0, 1.0, -1.0])
    assert np.allclose(b[0], np.exp(z) / np.exp(z).sum())
    with pytest.raises(SystemExit):
        cs.calibrate(p, {"family": "temperature", "params": [0.0, 1.0]})


def test_extracted_wording_beside_the_annotators(tmp_path):
    ann = write_predictions(tmp_path / "ann.csv", [("evidence-1", 1, [0.1, 0.8, 0.1]), ("evidence-2", 0, [0.6, 0.3, 0.1]),
                                                   ("evidence-7", 0, [0.2, 0.7, 0.1]), ("evidence-3", 2, [0, 0, 1])])
    ext = write_predictions(tmp_path / "ext.csv", [("ex11-PMC101-1", -1, [0.2, 0.7, 0.1]), ("ex11-PMC101-2", -1, [0.3, 0.6, 0.1]),
                                                   ("ex11-PMC202-1", -1, [0.9, 0.05, 0.05]), ("ex11-PMC202-2", -1, [1, 0, 0])])
    pairs = [("ex11-PMC101-1", "evidence-1"), ("ex11-PMC101-2", "evidence-2"), ("ex11-PMC202-1", "evidence-7")]
    got = cs.extracted_wording(pairs, ext, ann, resamples=100)
    y = np.array([1, 0, 0])
    pe = np.array([[0.2, 0.7, 0.1], [0.3, 0.6, 0.1], [0.9, 0.05, 0.05]])
    pa = np.array([[0.1, 0.8, 0.1], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1]])
    assert got["n"] == 3 and got["articles"] == 2 and got["matched"] == 3
    assert got["extractor_wording"]["macro_f1"]["estimate"] == pytest.approx(cs.macro_f1(y, pe))
    assert got["annotators_wording"]["log_loss"]["estimate"] == pytest.approx(cs.log_loss(y, pa))
    assert got["extractor_minus_annotators"]["macro_f1"]["estimate"] == pytest.approx(cs.macro_f1(y, pe) - cs.macro_f1(y, pa))
    with pytest.raises(SystemExit, match="one to one"):
        cs.extracted_wording(pairs + [("ex11-PMC101-1", "evidence-3")], ext, ann)
    assert cs.article_of_extracted("ex11-PMC101-12") == "101"


def test_score_with_matched_pairs(built, tmp_path):
    args = score_layout(built, tmp_path)
    write_predictions(args["predictions"] / "s9_ei_wavg_extracted_evidence_effect_test.csv",
                      [("ex11-PMC101-1", -1, [0.1, 0.8, 0.1]), ("ex11-PMC202-1", -1, [0.8, 0.1, 0.1])])
    matched = tmp_path / "matched.csv"
    matched.write_text("extracted_id,annotated_id\nex11-PMC101-1,evidence-1\nex11-PMC202-1,evidence-7\n")
    ei, _ = cs.score(matched=matched, **args)
    got = ei["I-107"]["extracted"]
    assert got["n"] == 2 and got["articles"] == 2 and got["extractor_wording"]["macro_f1"]["estimate"] == 1.0
    assert got["matched_pairs"]["file"] == cs.rel(matched)


def test_read_matched_forms(tmp_path):
    a = tmp_path / "m.json"
    a.write_text(json.dumps({"matched": [{"extracted_id": "e1", "annotated_id": "a1"}, ["e2", "a2"]]}))
    assert cs.read_matched(a) == [("e1", "a1"), ("e2", "a2")]
    b = tmp_path / "m.csv"
    b.write_text("extracted_id,annotated_id\ne1,a1\n")
    assert cs.read_matched(b) == [("e1", "a1")]


def test_command_line_build_then_score(tmp_path):
    lay = make_layout(tmp_path / "cli")
    rc = cs.main(["build", "--raw", str(lay["raw"]), "--s9", str(lay["s9"]), "--pqa-test", str(lay["pqa_test"]),
                  "--dois", str(lay["dois"]), "--out", str(lay["out"]), "--records-manifest", str(tmp_path / "absent.json")])
    assert rc == 0 and json.loads((lay["out"] / "manifest.json").read_text())["complete"] is True
    args = score_layout(lay, tmp_path / "cli_score")
    rc = cs.main(["score", "--checks", str(args["checks"]), "--predictions", str(args["predictions"]),
                  "--full-test", str(args["full_test"]), "--none-test", str(args["none_test"]),
                  "--full-validation", str(args["full_validation"]), "--pqa-full", str(args["pqa_full"]),
                  "--pqa-prior", str(args["pqa_prior"]), "--release", str(args["release"]),
                  "--out-ei", str(args["out_ei"]), "--out-pqa", str(args["out_pqa"]), "--resamples", "50"])
    assert rc == 0
    ei = json.loads(args["out_ei"].read_text())
    assert ei["I-104"]["reading"] == cs.FOLLOWS and ei["settings"]["resamples"] == 50 and ei["settings"]["seed"] == 20261004
    assert json.loads(args["out_pqa"].read_text())["I-50"]["n"] == 6


def test_article_parts_and_layout_copies_match_the_records_rule():
    prefix, passages = cs.article_parts(ARTICLE_A)
    assert prefix == ARTICLE_A[:ARTICLE_A.index("BODY.METHODS")].rstrip()
    assert [p[2].split("\n")[0] for p in passages] == ["BODY.METHODS:", "BODY.RESULTS:",
                                                       "Nausea was higher with drug X, and patients reported furthermore "
                                                       "some dizziness.", "BODY.DISCUSSION:"]
    assert [p[3] for p in passages] == [False, True, True, False]
    for s, e, text, _ in passages:
        assert ARTICLE_A[s:e] == text
    lay = cs.layout(ARTICLE_A, {"prefix_chars": len(prefix), "passages": [3, 1]})
    for a, b, c in lay["regions"]:
        assert lay["cut"][c:c + (b - a)] == ARTICLE_A[a:b]


# ==============================================================================================================
# Tests of session 11's contamination checks (src/eval/contamination_session11.py: I-45, I-108, I-70) and acceptance
# analyses (src/eval/acceptance_session11.py: I-49, I-56, I-77, I-111), with made-up inputs only: no network (the fetches
# and downloads are given made-up answers), no GPU and no model.
import csv
import io
import hashlib
import json
import math
import random
import sys
import urllib.parse
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "eval"))

import acceptance_session11 as A  # noqa: E402
import contamination_session11 as C  # noqa: E402


# ---------------------------------------------------------------- helpers

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def write_preds(path, ids, labels, probs):
    return write_csv(path, ["id", "label", "p0", "p1", "p2"],
                     [{"id": i, "label": int(y), "p0": f"{p[0]:.9g}", "p1": f"{p[1]:.9g}", "p2": f"{p[2]:.9g}"}
                      for i, y, p in zip(ids, labels, probs)])


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ================================================================ I-45: registration numbers and the links

def test_registration_number_patterns():
    text = ("TITLE: A trial [ISRCTN56720616]\n\nABSTRACT.METHODS:\nRegistered as NCT 00123456 and nct00123457 "
            "(not NCT001234567, nor NCT1234567). ChiCTR-TRC-10000930; ChiCTR2000029559; EudraCT 2004-000123-45 and "
            "EUCTR2005-000222-11-GB; CTRI/2009/091/000051; DRKS00000123; NTR1234; UMIN000001234; JapicCTI-090123; "
            "jRCTs031180001; IRCT2012061910003N1; KCT0001234; PACTR201012000123456; SLCTR/2010/001; TCTR20140101001; "
            "RBR-2x4jvz; U1111-1234-5678; HKUCTR-123; ACTRN12605000123456.\n"
            "BODY.DISCUSSION:\nAnother trial, NCT00999999.\n")
    found = C.registration_numbers(text)
    want = {"ISRCTN56720616", "NCT00123456", "NCT00123457", "CHICTRTRC10000930", "CHICTR2000029559",
            "EUDRACT2004-000123-45", "EUDRACT2005-000222-11", "CTRI/2009/091/000051", "DRKS00000123", "NTR1234",
            "UMIN000001234", "JAPICCTI090123", "JRCTS031180001", "IRCT2012061910003N1", "KCT0001234",
            "PACTR201012000123456", "SLCTR/2010/001", "TCTR20140101001", "RBR-2X4JVZ", "U1111-1234-5678",
            "HKUCTR-123", "ACTRN12605000123456", "NCT00999999"}
    assert set(found) == want
    assert found["NCT00999999"] == ["body"] and found["ISRCTN56720616"] == ["title or abstract"]
    assert C.registry_of("NCT00123456") == "ClinicalTrials.gov" and C.registry_of("HKUCTR-123") == "HKCTR"
    assert C.registry_of("ACTRN12605000123456") == "ANZCTR" and C.registry_of("EUDRACT2004-000123-45") == "EudraCT"
    # the same number written two ways reads as one canonical number
    assert C.registration_numbers("NCT-00123456 and NCT00123456") == {"NCT00123456": ["title or abstract"]}


def test_sample_size_rule_reads_the_abstract():
    text = ("TITLE: \nA trial in 9,999 patients\n\n\nABSTRACT.METHODS:\nWe randomized 120 consecutive patients "
            "(n = 60 per group); 1,234 participants were screened; 40 percent of patients; In 2005 patients came; "
            "2.5 patients.\nBODY.RESULTS:\n50,000 patients were mentioned in the body.\n")
    abstract = C.abstract_of(text)
    assert "9,999" not in abstract and "50,000" not in abstract and "120 consecutive" in abstract
    assert C.sample_size(abstract) == 1234
    assert C.sample_size("Sixty healthy volunteers (n=60) took part.") == 60
    assert C.sample_size("We studied 45 adult patients.") == 45
    assert C.sample_size("An incidence of 5 per 100,000 people; 80 patients were randomized.") == 80
    assert C.sample_size("Between 1998 and 2005 patients were enrolled; 40 % of patients improved.") is None
    assert C.sample_size("No numbers of people here, 12.5 mg twice.") is None
    # a title on the label's own line
    assert C.abstract_of("TITLE: Short title 300 women\n\nABSTRACT:\n80 women\n").strip() == "ABSTRACT:\n80 women"


def test_author_key_and_year():
    assert C.author_key("Smith JA") == "smith"
    assert C.author_key("van der Berg AB") == "van der berg"
    assert C.author_key("M" + chr(0xFC) + "ller K") == "muller"
    assert C.author_key("O'Brien M") == "obrien"
    assert C.author_key("ABC Study Group") == "abc study group"
    assert C.author_key(None) is None
    assert C.year_of("2004 Dec 1", "2005 Jun") == 2004
    assert C.year_of(None, "2010") == 2010
    assert C.year_of(None, None) is None


def test_links_by_number_then_author_size_and_year():
    split_of = {"1": "train", "2": "test", "3": "test", "4": "train", "5": "test", "6": "validation", "7": "train",
                "8": "test"}
    facts = {"1": {"identifiers": {"NCT00000001": ["body"]}, "size": 100},
             "2": {"identifiers": {"NCT00000001": ["title or abstract"]}, "size": 50},
             "3": {"identifiers": {}, "size": 200},
             "4": {"identifiers": {}, "size": 200},
             "5": {"identifiers": {}, "size": 201},
             "6": {"identifiers": {"ISRCTN00000006": ["body"]}, "size": None},
             "7": {"identifiers": {"ISRCTN00000006": ["body"]}, "size": None},
             "8": {"identifiers": {"DRKS00000008": ["body"]}, "size": None}}
    facts["6"]["identifiers"]["DRKS00000008"] = ["body"]  # 8 (test) and 6 (validation) share a number; 6 and 7 another
    keys = {"1": ("smith", 2001), "2": ("jones", 2002), "3": ("lee", 2010), "4": ("lee", 2010), "5": ("lee", 2010),
            "6": (None, None), "7": (None, None), "8": (None, None)}
    links = C.find_links(facts, keys, split_of)
    by_pair = {tuple(x["articles"]): x for x in links}
    assert by_pair[("1", "2")]["by"] == ["registration number"]
    assert by_pair[("1", "2")]["registration_numbers"] == ["NCT00000001"]
    assert by_pair[("1", "2")]["where"]["2"] == {"NCT00000001": ["title or abstract"]}
    assert by_pair[("3", "4")]["by"] == ["first author, sample size and year"]
    assert by_pair[("3", "4")]["author_size_year"] == ["lee", 200, 2010]
    assert ("3", "5") not in by_pair and ("4", "5") not in by_pair      # the size differs
    assert ("6", "8") in by_pair and ("6", "7") in by_pair and ("7", "8") not in by_pair  # links are not chained


def test_link_fetch_with_made_up_answers(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    for s, ids in (("train", ["11", "12"]), ("validation", ["21"]), ("test", ["31"])):
        p = raw / "annotations" / "splits" / f"{s}_article_ids.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(ids) + "\n")
    calls = []

    def fake_get(url, data=None, **kw):
        q = urllib.parse.parse_qs(data.decode())
        db, ids = q["db"][0], q["id"][0].split(",")
        calls.append((db, ids))
        if db == "pmc":
            res = {i: {"uid": i, "articleids": [{"idtype": "pmid", "value": str(1000 + int(i))},
                                                {"idtype": "pmcid", "value": "PMC" + i}]} for i in ids if i != "21"}
            res["21"] = {"uid": "21", "error": "cannot get document summary"}
        else:
            res = {i: {"uid": i, "authors": [{"name": "Group X", "authtype": "CollectiveName"},
                                             {"name": "Doe J" + i[-1], "authtype": "Author"}],
                       "pubdate": "2010 Jun", "epubdate": "2010 May 2", "title": "t" + i} for i in ids}
        return 200, {}, json.dumps({"result": dict(res, uids=ids)}).encode()

    monkeypatch.setattr(C, "http_get", fake_get)
    monkeypatch.setattr(C, "SLEEP", 0)
    meta_path = tmp_path / "ei_meta.json"
    r = C.link_fetch(raw, meta_path, batch=2)
    assert r == {"articles": 4, "fetched": 4, "finished": True}
    meta = json.loads(meta_path.read_text())
    assert meta["articles"]["11"]["pmid"] == "1011" and meta["articles"]["11"]["first_author"] == "Doe J1"
    assert meta["articles"]["21"]["pmid"] is None and meta["articles"]["21"]["pmc_error"]
    assert [db for db, _ in calls] == ["pmc", "pubmed", "pmc", "pubmed"]
    n = len(calls)
    C.link_fetch(raw, meta_path, batch=2)                          # resumed: nothing is fetched again
    assert len(calls) == n


def made_up_ei(tmp_path, n_articles=12):
    """EI's split files and texts, test records and v0.5's test predictions, all made up."""
    raw = tmp_path / "raw"
    splits = {"train": [str(100 + k) for k in range(n_articles)], "validation": ["300", "301"],
              "test": [str(200 + k) for k in range(n_articles)]}
    for s, ids in splits.items():
        p = raw / "annotations" / "splits" / f"{s}_article_ids.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(ids) + "\n")
    txt = raw / "annotations" / "txt_files"
    txt.mkdir(parents=True, exist_ok=True)
    for s, ids in splits.items():
        for k, p in enumerate(ids):
            reg = f" [NCT{70000000 + k:08d}]" if (s in ("train", "test") and k < 3) else ""
            (txt / f"PMC{p}.txt").write_text(f"TITLE: Trial {p}{reg}\n\nABSTRACT:\nWe randomized {50 + k} patients.\n"
                                             "BODY.RESULTS:\nSomething.\n", encoding="utf-8")
    rng = np.random.default_rng(1)
    rows, ids, labels, probs = [], [], [], []
    for k, p in enumerate(splits["test"]):
        for j in range(3):
            y = int(rng.integers(3))
            pid = f"evidence-{k * 10 + j}"
            rows.append({"id": pid, "label": y, "group": {"pmcid": p},
                         "state": {"intervention": f"drug {k} dose {j}", "comparator": "placebo", "outcome": f"pain {j}",
                                   "article": ""}})
            z = rng.normal(size=3)
            z[y] += 2.0
            ids.append(pid)
            labels.append(y)
            probs.append(softmax(z[None])[0])
    records = write_jsonl(tmp_path / "evidence_effect_test.jsonl", rows)
    preds = write_preds(tmp_path / "s9_ei_wavg_evidence_effect_test.csv", ids, labels, np.array(probs))
    return raw, splits, records, preds


def test_link_score_end_to_end(tmp_path):
    raw, splits, records, preds = made_up_ei(tmp_path)
    arts = {}
    for s, ids in splits.items():
        for k, p in enumerate(ids):
            arts[p] = {"pmid": p, "first_author": "Smith" + "abcdefghijklmnop"[k] + " J", "pubdate": "2011",
                       "epubdate": None}
    # test article 210 shares author, size and year with training article 110 (sizes 60 = 50 + 10)
    meta = {"articles": arts}
    meta_path = tmp_path / "ei_meta.json"
    meta_path.write_text(json.dumps(meta))
    out = tmp_path / "contamination.json"
    out.write_text(json.dumps({"order": {"kept": True}}))
    r = C.link_score(raw, meta_path, tmp_path / "progress.json", records, preds, out, max_seconds=100, resamples=50)
    assert r["finished"] is True
    data = json.loads(out.read_text())
    assert data["order"] == {"kept": True}                          # the other checks' keys are kept
    link = data["link"]
    pairs = {tuple(x["articles"]): x["by"] for x in link["links"]}
    for k in range(3):                                               # NCT numbers shared by test and training articles
        assert "registration number" in pairs[(str(100 + k), str(200 + k))]
    assert "first author, sample size and year" in pairs[("110", "210")]
    shared = link["test"]["prompts_whose_trial_appears_in_training"]
    assert shared == 3 * len(splits["test"])                          # every test article matches its training twin
    assert link["test"]["with"]["prompts"] == 3 * len(splits["test"])
    assert link["test"]["without"]["prompts"] == 0
    with_ = link["test"]["with"]
    assert with_["macro_f1"]["low"] <= with_["macro_f1"]["estimate"] <= with_["macro_f1"]["high"]


def test_link_score_resumes_under_a_time_limit(tmp_path):
    raw, splits, records, preds = made_up_ei(tmp_path)
    meta_path = tmp_path / "ei_meta.json"
    meta_path.write_text(json.dumps({"articles": {}}))
    progress = tmp_path / "progress.json"
    r = C.link_score(raw, meta_path, progress, records, preds, tmp_path / "c.json", max_seconds=-1, resamples=10)
    assert r["finished"] is False and r["articles_read"] == 1         # one article a run at the least, then saved
    assert json.loads(progress.read_text())["facts"]
    r = C.link_score(raw, meta_path, progress, records, preds, tmp_path / "c.json", max_seconds=100, resamples=10)
    assert r["finished"] is True


# ================================================================ I-108: the public sets

def prompts_for_matching():
    return [{"id": "evidence-1", "pmcid": "2206488", "label": 0, "intervention": "Aspirin 100 mg",
             "comparator": "placebo", "outcome": "Headache (score)"},
            {"id": "evidence-2", "pmcid": "2858204", "label": 2, "intervention": "exercise", "comparator": "usual care",
             "outcome": "blood pressure"}]


def test_matching_by_pmcid_and_the_three_texts():
    ei = {"2206488", "2858204", "1234567"}
    index = C.PromptIndex(prompts_for_matching())
    # no PMCID in the record: the three texts decide; the label phrase in the same record
    rec = {"input": "Compare aspirin 100-mg with Placebo on headache score.", "output": "Significantly increased"}
    text, pmcids = C.record_view(rec, ei)
    assert pmcids == set() and index.match(text, pmcids) == {0: True}
    # the texts without the label phrase
    rec = {"input": "aspirin 100 mg; placebo; headache score", "output": "increased"}
    assert index.match(*C.record_view(rec, ei)) == {0: False}
    # a record that carries another EI article's PMCID does not hold the prompt, even with its texts
    rec = {"pmcid": "PMC1234567", "text": "aspirin 100 mg placebo headache score significantly increased"}
    text, pmcids = C.record_view(rec, ei)
    assert pmcids == {"1234567"} and index.match(text, pmcids) == {}
    # the prompt's own PMCID, in an ID field or written as PMC<digits>
    rec = {"document_id": "2206488_17", "q": "aspirin 100 mg placebo headache score", "a": ["significantly increased"]}
    text, pmcids = C.record_view(rec, ei)
    assert pmcids == {"2206488"} and index.match(text, pmcids) == {0: True}
    assert C.record_view({"note": "see PMC2858204"}, ei)[1] == {"2858204"}
    assert C.record_view({"pmcid": 2858204}, ei)[1] == {"2858204"}
    # whole words only: "blood pressure" is not in "blood pressures"
    rec = {"t": "exercise usual care blood pressures no significant difference"}
    assert index.match(*C.record_view(rec, ei)) == {}
    # digits in fields that are not IDs are not PMCIDs
    assert C.record_view({"evidence": "p = 2206488 and 2858204"}, ei)[1] == set()
    assert C.norm("Aspirin (100-mg)!") == "aspirin 100 mg"


class FakeHub:
    """Made-up answers of Hugging Face's API and file downloads."""

    def __init__(self, files):
        self.files = files  # {(repo, path): bytes}
        self.downloads = []

    def get(self, url, data=None, **kw):
        if url.startswith(C.HF + "/api/datasets/org/gated"):
            return 401, {}, b""
        if url == C.HF + "/api/datasets/org/evi":
            return 200, {}, json.dumps({"id": "org/evi", "sha": "abc", "createdAt": "2025-05-02T10:00:00.000Z",
                                        "lastModified": "2025-06-01T00:00:00.000Z"}).encode()
        if url == C.HF + "/api/datasets/org/evi/commits/abc":
            return 200, {"Link": f'<{C.HF}/api/datasets/org/evi/commits/abc?p=1>; rel="next"'}, \
                json.dumps([{"date": "2025-06-01T00:00:00.000Z"}]).encode()
        if url == C.HF + "/api/datasets/org/evi/commits/abc?p=1":
            return 200, {}, json.dumps([{"date": "2025-04-27T23:00:00.000Z"}]).encode()
        if url == C.HF + "/api/datasets/org/evi/tree/abc?recursive=true":
            entries = [{"type": "file", "path": p, "size": len(b)} for (r, p), b in self.files.items() if r == "org/evi"]
            return 200, {}, json.dumps(entries + [{"type": "directory", "path": "data"}]).encode()
        return 404, {}, b""

    def download(self, url, dest, **kw):
        prefix = C.HF + "/datasets/org/evi/resolve/abc/"
        path = urllib.parse.unquote(url[len(prefix):])
        body = self.files.get(("org/evi", path))
        if body is None:
            return 404, 0, None
        self.downloads.append(path)
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(body)
        return 200, len(body), hashlib.sha256(body).hexdigest()


def test_sets_download_with_made_up_hub(tmp_path, monkeypatch):
    rec = {"input": "aspirin 100 mg vs placebo, headache score", "output": "significantly increased", "pmcid": ""}
    files = {("org/evi", "data/evidence_inference/test.jsonl"): (json.dumps(rec) + "\n").encode(),
             ("org/evi", "data/other_task/test.jsonl"): b'{"x": 1}\n',
             ("org/evi", "README.md"): b"# card",
             ("org/evi", "loader.py"): b"URL = 'https://example.org/ei.zip'\n"}
    hub = FakeHub(files)
    monkeypatch.setattr(C, "http_get", hub.get)
    monkeypatch.setattr(C, "http_download", hub.download)
    sets = ({"name": "evi", "repo": "org/evi", "label": "a set", "path_filter": "evidence"},
            {"name": "gated", "repo": "org/gated", "label": "a gated set", "path_filter": None})
    monkeypatch.setattr(C, "SETS", sets)
    out = C.sets_download(tmp_path / "sets")
    assert out["gated"]["access"].startswith("gated or private")
    man = json.loads((tmp_path / "sets" / "evi" / "manifest.json").read_text())
    assert man["first_posted"] == "2025-04-27" and man["before_base_release"] is True   # the earliest commit decides
    assert man["first_commit_utc"].startswith("2025-04-27") and man["commits_listed"] == 2
    assert man["chosen_by"] == "the path filter"
    assert [d["path"] for d in man["downloaded"]] == ["data/evidence_inference/test.jsonl"]
    assert man["downloaded"][0]["records_files"] == [{"path": "files/data/evidence_inference/test.jsonl", "kind": "jsonl"}]
    assert man["scripts"][0]["urls"] == ["https://example.org/ei.zip"]
    n = len(hub.downloads)
    C.sets_download(tmp_path / "sets")                               # resumed: the data file is not fetched again
    assert hub.downloads.count("data/evidence_inference/test.jsonl") == 1 and len(hub.downloads) == n + 1  # the script


def test_downloaded_archives_and_json_shapes(tmp_path):
    import gzip
    import zipfile
    set_dir = tmp_path / "set"
    files = set_dir / "files"
    files.mkdir(parents=True)
    with zipfile.ZipFile(files / "data.zip", "w") as z:
        z.writestr("ei/test.jsonl", json.dumps({"a": 1}) + "\n")
        z.writestr("ei/readme.txt", "not data")
    with gzip.open(files / "rows.csv.gz", "wt", encoding="utf-8") as f:
        f.write("pmcid,text\n123,x\n")
    (files / "wrapped.json").write_text(json.dumps({"version": 1, "data": [{"q": 1}, {"q": 2}]}))
    (files / "lines.json").write_text('{"q": 1}\n{"q": 2}\n')
    got, notes = C.prepare_records(files / "data.zip", set_dir)
    assert got == [{"path": "files/data.zip.d/ei/test.jsonl", "kind": "jsonl"}] and notes == []
    got, _ = C.prepare_records(files / "rows.csv.gz", set_dir)
    assert got == [{"path": "files/rows.csv", "kind": "csv"}]
    assert list(C.iter_records(set_dir / got[0]["path"], "csv")) == [{"pmcid": "123", "text": "x"}]
    assert list(C.iter_records(files / "wrapped.json", "json")) == [{"q": 1}, {"q": 2}]
    assert list(C.iter_records(files / "lines.json", "json")) == [{"q": 1}, {"q": 2}]
    with pytest.raises(ValueError):
        C.safe_relpath("../outside.jsonl")
    assert C.is_data_file("data/x.parquet") and C.is_data_file("a/b.jsonl.gz") and not C.is_data_file("README.md")
    assert not C.is_data_file("dataset_infos.json")


def test_parquet_converted_to_json_lines(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    set_dir = tmp_path / "set"
    (set_dir / "files").mkdir(parents=True)
    pq.write_table(pa.table({"input": ["aspirin vs placebo"], "output": ["significantly increased"]}),
                   set_dir / "files" / "t.parquet")
    got, notes = C.prepare_records(set_dir / "files" / "t.parquet", set_dir)
    assert got == [{"path": "files/t.parquet.jsonl", "kind": "jsonl"}]
    assert list(C.iter_records(set_dir / got[0]["path"], "jsonl")) == [{"input": "aspirin vs placebo",
                                                                        "output": "significantly increased"}]


def test_sets_match_end_to_end(tmp_path, monkeypatch):
    raw, splits, records, preds = made_up_ei(tmp_path)
    rows = [json.loads(x) for x in records.read_text().splitlines()]
    held = rows[0]       # held with its label, no PMCID in the set
    texts_only = rows[1]  # held without its label
    sets_dir = tmp_path / "sets"
    d = sets_dir / "one"
    data = [{"input": f"{held['state']['intervention']} | {held['state']['comparator']} | {held['state']['outcome']}",
             "output": C.ANSWERS[held["label"]]},
            {"input": f"{texts_only['state']['intervention']} vs {texts_only['state']['comparator']}: "
                      f"{texts_only['state']['outcome']}", "output": "no answer here"}]
    (d / "files").mkdir(parents=True)
    write_jsonl(d / "files" / "a.jsonl", data)
    write_csv(d / "files" / "b.csv", ["pmcid", "text"], [{"pmcid": "PMC" + splits["train"][0], "text": "x"}])
    (d / "manifest.json").write_text(json.dumps({"access": "read", "first_posted": "2024-01-01",
                                                 "before_base_release": True,
                                                 "downloaded": [{"path": "a.jsonl", "records_files": [
                                                     {"path": "files/a.jsonl", "kind": "jsonl"},
                                                     {"path": "files/b.csv", "kind": "csv"}]}]}))
    monkeypatch.setattr(C, "SETS", ({"name": "one", "repo": "org/one", "label": "one set", "path_filter": None},
                                    {"name": "two", "repo": "org/two", "label": "never downloaded",
                                     "path_filter": None}))
    out = tmp_path / "contamination.json"
    r = C.sets_match(raw, sets_dir, tmp_path / "progress.json", records, preds, out, max_seconds=100, resamples=20)
    assert r["finished"] is True
    res = json.loads(out.read_text())["sets"]
    one = res["sets"][0]
    assert one["records"] == 3 and one["records_with_ei_pmcid"] == 1
    assert one["test_prompts_held"] == 2 and one["test_prompts_held_with_labels"] == 1
    assert one["held_with_labels_ids"] == [held["id"]] and one["holds_test_prompts_with_labels"] == "yes"
    assert res["sets"][1]["holds_test_prompts_with_labels"] == "not determined (not read)"
    assert res["sets_not_read"] == ["two"]
    assert res["found_in_none"]["prompts"] == len(rows) - 1
    assert res["all_test_prompts"]["prompts"] == len(rows)


# ================================================================ I-70: the shards, the likelihoods and the test

def made_up_annotations(n_test=150, seed=3):
    """A made-up annotations_merged.csv: a running first column, several annotators per prompt, quoted line breaks,
    non-test articles between, and one test article whose prompts are not adjacent in the file."""
    rng = random.Random(seed)
    lines = [",UserID,PromptID,PMCID,Label,Annotations\n"]
    k, pid = 0, 0
    test_ids = [str(5000 + a) for a in range(n_test)]
    late = []
    for a, pmcid in enumerate(test_ids):
        for j in range(rng.choice((1, 2, 3))):
            pid += 1
            target = late if (a == 7 and j == 1) else lines
            for user in range(rng.choice((1, 2, 3))):
                note = f'"evidence {pid}\nsecond line by {user}"' if (pid + user) % 5 == 0 else f"evidence {pid} {user}"
                target.append(f"{k},{user},{pid},{pmcid},no significant difference,{note}\n")
                k += 1
        if a % 10 == 0:
            pid += 1
            lines.append(f"{k},0,{pid},{9000 + a},no significant difference,not a test article\n")
            k += 1
    lines += late
    return "".join(lines), test_ids


def test_shards_whole_articles_rows_in_order_and_permutations():
    text, test_ids = made_up_annotations()
    built = C.build_shards(text, test_ids)
    shards = built["shards"]
    assert len(shards) == 30 and built["articles"] == 150
    records = C.csv_records(text)
    assert "".join(raw for _, raw in records) == text                 # the records are the file's own text
    first_row, order = {}, {}
    for fields, raw in records[1:]:
        if fields[2] not in first_row:
            first_row[fields[2]] = (fields[3], raw, fields)
            order.setdefault(fields[3], []).append(fields[2])          # each article's prompts in the file's order

    def without_numbers(fields):                                      # correction 9: no row number, no PromptID
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerow([fields[1]] + fields[3:])
        return buf.getvalue()
    seen = []
    for sh in shards:
        assert len(sh["pmcids"]) == 5                                 # 150 articles in 30 contiguous groups
        for pmcid, pids, block in zip(sh["pmcids"], sh["prompt_ids"], sh["article_texts"]):
            seen.append(pmcid)
            assert pids == order[pmcid]                               # every prompt of the article, in the file's order
            # the article's text: each prompt's first row (its first annotator's), without its row number and PromptID
            assert block == "".join(without_numbers(first_row[p][2]) for p in pids)
        perms = sh["permutations"]
        assert len(perms) == 50 and len({tuple(p) for p in perms}) == 50
        assert all(sorted(p) == list(range(5)) and p != list(range(5)) for p in perms)
        released, permuted = C.order_texts(sh)
        assert released == "".join(sh["article_texts"])
        assert sorted(permuted[0]) == sorted(released) and permuted[0] != released
        assert permuted[0] == "".join(sh["article_texts"][j] for j in perms[0])
    assert seen == test_ids                                           # whole articles, in the order of first rows
    assert any('"evidence' in "".join(s["article_texts"]) and "\nsecond line" in "".join(s["article_texts"])
               for s in shards)                                       # a quoted line break stays inside its row
    assert built["rows"] == sum(len(order[p]) for p in test_ids)      # one row a test prompt, non-test rows left out
    assert built["fields_left_out"] == ["(the unnamed running row number)", "PromptID"]
    assert built["header_of_the_row_texts"] == ["UserID", "PMCID", "Label", "Annotations"]
    assert C.build_shards(text, test_ids) == built                    # reproducible


def test_shards_scattered_article_and_last_line():
    text = (",UserID,PromptID,PMCID,Annotations\n"
            "0,0,1,11,a\n1,1,1,11,b\n2,0,2,22,c\n3,0,3,11,\"d\nd\"\n4,0,4,33,e\n5,0,5,44,f\n6,0,6,55,g")
    built = C.build_shards(text, ["11", "22", "33", "44", "55"], n_shards=1, n_permutations=50)
    sh = built["shards"][0]
    assert sh["pmcids"] == ["11", "22", "33", "44", "55"]
    assert sh["prompt_ids"][0] == ["1", "3"]                         # prompt 3 joins its article's block
    assert sh["article_texts"][0] == "0,11,a\n0,11,\"d\nd\"\n"  # the first annotator's rows, no row number or PromptID
    assert sh["article_texts"][4] == "0,55,g\n" and built["added_line_break_to_last_record"] is True
    with pytest.raises(SystemExit):
        C.build_shards(text, ["11", "22", "33", "44"], n_shards=1, n_permutations=50)  # 4! - 1 < 50 orders


def test_sharded_t_test_on_made_up_likelihoods():
    rng = np.random.default_rng(0)
    perms = [list(-1000 + rng.normal(0, 2, 50)) for _ in range(30)]
    released = [float(np.mean(p)) + 3.0 + rng.normal(0, 1) for p in perms]
    r = C.sharded_test(released, perms)
    d = np.array(released) - np.array([np.mean(p) for p in perms])
    t = stats.ttest_1samp(d, 0.0)
    assert r["shards"] == 30 and r["df"] == 29 and r["significant"] is True
    assert math.isclose(r["t"], float(t.statistic)) and math.isclose(r["p_one_sided"], float(t.pvalue) / 2)
    assert r["reading"] == C.ORDER_SIGNIFICANT
    flat = [float(np.mean(p)) + rng.normal(0, 1) for p in perms]
    r2 = C.sharded_test(flat, perms)
    assert r2["p_one_sided"] > 0.05 and r2["reading"] == C.ORDER_NOT and r2["significant"] is False
    worse = [float(np.mean(p)) - 3.0 + rng.normal(0, 1) for p in perms]
    assert C.sharded_test(worse, perms)["significant"] is False     # one-sided: a lower released order is no sign


def test_likelihoods_resume_and_order_test(tmp_path):
    text, test_ids = made_up_annotations(n_test=150)
    shards_path = tmp_path / "shards.json"
    C.write_json(shards_path, C.build_shards(text, test_ids))
    calls, stop = [], {"at": 51 * 3 + 7}

    def scorer(t):
        calls.append(t)
        if len(calls) == stop["at"]:
            stop["at"] = None
            raise RuntimeError("the pod stopped")
        return -float(len(t)) - (0.5 if "\n" in t[:20] else 0.0), len(t)

    out = tmp_path / "order_likelihoods.json"
    with pytest.raises(RuntimeError):
        C.run_likelihoods(shards_path, out, scorer, {"model": "made up"})
    part = json.loads(out.read_text())
    assert sorted(part["shards"], key=int) == ["1", "2", "3"]           # three shards complete, saved
    calls.clear()
    res = C.run_likelihoods(shards_path, out, scorer, {"model": "made up"})
    assert len(calls) == 27 * 51 and len(res["shards"]) == 30          # resumed at shard 4
    cont = tmp_path / "contamination.json"
    cont.write_text(json.dumps({"link": {"kept": 1}}))
    r = C.order_test(shards_path, out, cont)
    data = json.loads(cont.read_text())
    assert data["link"] == {"kept": 1} and data["order"]["shards"] == 30
    assert data["order"]["reading"] in (C.ORDER_SIGNIFICANT, C.ORDER_NOT) and r["reading"] == data["order"]["reading"]
    # another shards.json is refused
    other = tmp_path / "other.json"
    C.write_json(other, C.build_shards(text, test_ids, seed=7))
    with pytest.raises(SystemExit):
        C.run_likelihoods(other, out, scorer, {})


def test_likelihood_scorer_on_a_tiny_local_model(tmp_path):
    """The pod's scorer on a tiny Qwen3 model with random weights, built here (nothing downloaded; CPU): every token after
    the start token is scored, the chunks add up, and a text above the model's length is refused."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    import warnings
    warnings.filterwarnings("ignore")
    folder = tmp_path / "tiny"
    vocab = {"[UNK]": 0, "<|endoftext|>": 1, "a": 2, "b": 3, "c": 4, ",": 5, "1": 6, "2": 7}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]",
                                         eos_token="<|endoftext|>").save_pretrained(folder)
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=12)
    transformers.Qwen3ForCausalLM(cfg).save_pretrained(folder)
    score, info = C.qwen_scorer(str(folder), revision=None, device="cpu", chunk=2)
    assert info["start_token"] == {"id": 1, "text": "<|endoftext|>"} and info["dtype"] == "bfloat16"
    text = "a b , 1 c a 2"
    ll, n = score(text)
    model = transformers.AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16,
                                                              attn_implementation="sdpa").eval()
    ids = [1] + [vocab[w] for w in text.split()]
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0, :-1].float()
    want = float(torch.log_softmax(logits, -1).gather(1, torch.tensor(ids[1:])[:, None]).sum())
    assert n == 7 and ll == pytest.approx(want, abs=1e-5)
    with pytest.raises(ValueError):
        score("a " * 20)
    # the stage stops with NOT BUILT, before scoring, when a shard is longer than the model's length
    shards = {"shards": [{"index": 1, "article_texts": ["a b\n", "c a\n"], "permutations": [[1, 0]]},
                         {"index": 2, "article_texts": ["a " * 8 + "\n", "b " * 8 + "\n"], "permutations": [[1, 0]]}]}
    C.write_json(tmp_path / "shards.json", shards)
    with pytest.raises(SystemExit):
        C.run_likelihoods(tmp_path / "shards.json", tmp_path / "ll.json", score, info)
    assert json.loads((tmp_path / "ll.json").read_text())["not_built"].startswith("NOT BUILT")


# ================================================================ I-77 and I-49

def test_mutual_information():
    same = np.array([[[0.2, 0.3, 0.5]], [[0.2, 0.3, 0.5]], [[0.2, 0.3, 0.5]]])
    assert A.mutual_information(same)[0] == pytest.approx(0.0, abs=1e-12)
    split = np.array([[[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]])
    assert A.mutual_information(split)[0] == pytest.approx(math.log(2))
    runs = np.array([[[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]], [[0.5, 0.4, 0.1], [0.2, 0.1, 0.7]],
                     [[0.6, 0.3, 0.1], [0.1, 0.2, 0.7]]])
    mean = runs.mean(axis=0)
    want = -(mean * np.log(mean)).sum(1) - np.mean([-(r * np.log(r)).sum(1) for r in runs], axis=0)
    assert np.allclose(A.mutual_information(runs), want)
    assert np.all(A.mutual_information(runs) >= -1e-12)


def test_auc_ties_half_and_the_difference():
    y = np.array([1, 1, 0, 0])
    assert A.auroc(y, [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert A.auroc(y, [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert A.auroc(y, [0.5, 0.5, 0.5, 0.5]) == 0.5                  # ties counted half
    assert A.auroc(y, [0.9, 0.5, 0.5, 0.1]) == pytest.approx(0.875)
    assert math.isnan(A.auroc([1, 1], [0.1, 0.2]))
    # I-77: the confidence ranks these errors perfectly, the mutual information backwards
    labels = np.array([0] * 6 + [1] * 6)
    answers = np.array([0, 0, 0, 0, 1, 1] * 2)                       # wrong where the answer differs
    conf = np.array([0.9, 0.95, 0.85, 0.8, 0.4, 0.3] * 2)
    mi = np.array([0.5, 0.6, 0.55, 0.7, 0.1, 0.05] * 2)
    clusters = [str(k // 2) for k in range(12)]
    r = A.i77(labels, answers, conf, mi, clusters, resamples=200)
    right = answers == labels
    assert r["auc_confidence"]["estimate"] == pytest.approx(A.auroc(right, conf))
    assert r["auc_mutual_information"]["estimate"] == pytest.approx(A.auroc(right, -mi))
    assert r["difference"]["estimate"] == pytest.approx(A.auroc(right, -mi) - A.auroc(right, conf))
    assert r["difference"]["low"] <= r["difference"]["estimate"] <= r["difference"]["high"]


def test_i49_follow_rule_and_difference():
    # increased <-> decreased exchange; no significant difference stays
    answers = np.array([0, 1, 2, 0, 1, 2])
    exchanged = np.array([1, 0, 2, 0, 2, 1])
    assert A.follows_exchange(answers, exchanged).tolist() == [True, True, True, False, False, False]
    labels = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    answers = np.array([0, 1, 2, 1, 0, 2, 0, 1])
    exchanged = np.array([1, 0, 2, 1, 2, 0, -1, 0])                   # the 7th has no exchanged answer
    clusters = ["a", "a", "b", "b", "c", "c", "d", "d"]
    r = A.i49(labels, answers, exchanged, clusters, resamples=100)
    assert r["prompts"] == 7 and r["without_exchanged_answer"] == 1
    assert r["groups"]["follows"] == {"prompts": 4, "wrong": 0, "error_rate": 0.0}
    assert r["groups"]["does_not_follow"] == {"prompts": 3, "wrong": 2, "error_rate": pytest.approx(2 / 3)}
    assert r["difference"]["estimate"] == pytest.approx(2 / 3)


def test_bootstrap_resamples_articles_with_the_session_seed():
    clusters = ["b", "a", "b", "c"]
    seen = []

    def stat(rows):
        seen.append(sorted(rows.tolist()))
        return float(len(rows))

    A.cluster_bootstrap(stat, clusters, resamples=3, seed=A.SEED)
    rng = np.random.default_rng(20261004)
    rows_of = [[1], [0, 2], [3]]                                     # articles a, b, c sorted as text
    want = [sorted(sum((rows_of[j] for j in rng.integers(0, 3, 3)), [])) for _ in range(3)]
    assert seen[1:] == want


# ================================================================ I-111

def test_halves_by_article():
    clusters = [str(1000 + k // 3) for k in range(3 * 21)]          # 21 articles, 3 prompts each
    first, second = A.halves(clusters)
    assert len(first) == 10 and len(second) == 11
    assert set(first).isdisjoint(second) and sorted(first + second) == sorted(set(clusters))
    assert A.halves(list(reversed(clusters))) == (first, second)    # by article, whatever the prompts' order
    want = set(random.Random(20261004).sample(sorted(set(clusters)), 10))
    assert set(first) == want


def test_one_prompt_per_article():
    clusters = ["b", "a", "b", "a", "c", "b"]
    picks = A.one_per_article(clusters, ["c", "a", "b"])
    rng = random.Random(20261004)
    want = [rng.choice([1, 3]), rng.choice([0, 2, 5]), rng.choice([4])]  # articles a, b, c in order, prompts in order
    assert picks == want
    assert [clusters[i] for i in picks] == ["a", "b", "c"]
    assert A.one_per_article(clusters, ["a", "b", "c"]) == picks       # reproducible
    assert A.one_per_article(clusters, ["a"]) == want[:1]


def test_threshold_sequence():
    score = np.linspace(0.0, 1.0, 101)
    seq = A.threshold_sequence(score)
    assert [q for q, _ in seq] == list(range(99, 49, -1)) and len(seq) == 50
    assert seq[0][1] == pytest.approx(np.percentile(score, 99)) and seq[-1][1] == pytest.approx(0.5)
    assert all(a[1] >= b[1] for a, b in zip(seq, seq[1:]))          # from the strictest down


def test_clopper_pearson_bound():
    assert A.cp_upper(0, 59) == pytest.approx(1 - 0.05 ** (1 / 59)) and A.cp_upper(0, 59) <= 0.05
    assert A.cp_upper(0, 58) > 0.05
    assert A.cp_upper(0, 0) == 1.0 and A.cp_upper(5, 5) == 1.0
    assert A.cp_upper(3, 100) == pytest.approx(stats.beta.ppf(0.95, 4, 97))


def test_ltt_sequence_stopping_and_first_failure():
    sequence = [(99, 0.9), (98, 0.8), (97, 0.7), (96, 0.6)]
    score = np.array([1.0] * 100 + [0.85] * 20 + [0.75] * 10)
    wrong = np.array([False] * 100 + [True] * 10 + [False] * 10 + [False] * 10)
    tested, chosen = A.ltt(score, wrong, sequence)
    assert [t["percentile"] for t in tested] == [99, 98]              # stops at the first failure
    assert tested[0]["accepted"] == 100 and tested[0]["errors"] == 0 and tested[0]["passes"]
    assert tested[1]["accepted"] == 120 and tested[1]["errors"] == 10 and not tested[1]["passes"]
    assert chosen["percentile"] == 99 and chosen["accepted_share"] == pytest.approx(100 / 130)
    # every threshold passes: the last one is chosen
    tested, chosen = A.ltt(np.array([1.0] * 200), np.zeros(200, dtype=bool), sequence)
    assert len(tested) == 4 and chosen["percentile"] == 96
    # the first threshold already fails: no threshold
    tested, chosen = A.ltt(np.array([1.0] * 10 + [0.1] * 90), np.zeros(100, dtype=bool), sequence)
    assert len(tested) == 1 and chosen is None and tested[0]["bound"] > 0.05
    # nothing accepted: the bound is 1
    tested, chosen = A.ltt(np.array([0.1] * 50), np.zeros(50, dtype=bool), sequence)
    assert tested[0]["accepted"] == 0 and tested[0]["bound"] == 1.0 and chosen is None
    # a bound exactly at the target passes ("exceeds" is strictly above)
    assert A.ltt(np.array([1.0]), np.array([False]), [(99, 0.5)], target=A.cp_upper(0, 1))[1] is not None


def test_score_choice_by_auc():
    assert A.choose_score({"confidence": 0.70, "confidence_exchange": 0.75, "negative_mutual_information": 0.60}) == \
        "confidence_exchange"
    assert A.choose_score({"confidence": 0.70, "confidence_exchange": 0.70, "negative_mutual_information": 0.60}) == \
        "confidence"                                                 # a tie goes to the score listed first
    assert A.choose_score({"confidence": float("nan"), "confidence_exchange": 0.5,
                           "negative_mutual_information": 0.8}) == "negative_mutual_information"
    with pytest.raises(ValueError):
        A.choose_score({"confidence": float("nan"), "confidence_exchange": None, "negative_mutual_information": None})


def test_exact_binomial_readings_at_their_edges():
    low, high = A.exact_interval(10, 100)
    assert low == pytest.approx(stats.beta.ppf(0.025, 10, 91)) and low < 0.05
    assert A.target_reading(low, high) == "within the target"          # includes 0.05
    low, high = A.exact_interval(11, 100)
    assert low > 0.05 and A.target_reading(low, high) == "above the target"
    low, high = A.exact_interval(0, 30)
    assert low == 0.0 and high == pytest.approx(1 - 0.025 ** (1 / 30))
    assert A.target_reading(low, high) == "within the target"
    assert A.target_reading(0.01, 0.04) == "within the target"         # wholly below
    assert A.target_reading(0.05, 0.2) == "within the target"          # touching 0.05 includes it
    assert A.target_reading(0.05 + 1e-9, 0.2) == "above the target"
    assert A.exact_interval(5, 5)[1] == 1.0
    assert A.target_reading(*A.exact_interval(0, 0)) == "not computed: no accepted answers"


def test_comparator_baseline_or_time_point():
    yes = ["Baseline values", "pre-treatment", "Pre" + chr(0x2010) + "intervention", "pretreatment",
           "the period before surgery", "prior   to treatment", "at entry", "Week 12", "day 0", "month 6",
           "time  point 1"]
    no = ["placebo", "weeks 12", "beforehand", "timepoint", "pre intervention", "usual care", "daily", "week twelve"]
    assert all(A.comparator_is_time_point(t) for t in yes)
    assert not any(A.comparator_is_time_point(t) for t in no)


def test_release_calibration_inverted_on_the_new_trials():
    rng = np.random.default_rng(2)
    raw = softmax(rng.normal(size=(20, 3)) * 3)
    for params in ([0.29], [0.3, 0.2, -0.1]):
        released = A.temperature_family(np.log(raw), params)
        z = A.raw_logits_from_calibrated(released, params)
        assert np.allclose(softmax(z), raw, atol=1e-9)                 # the raw probabilities, up to the softmax
        assert np.allclose(A.temperature_family(z, [0.0]), raw, atol=1e-9)
        assert np.allclose(A.temperature_family(z, [0.5]), A.temperature_family(np.log(raw), [0.5]), atol=1e-9)


# ================================================================ the subcommands end to end

def made_up_validation(tmp_path, n_articles=40, per=3, seed=5, clean_below=2030):
    rng = np.random.default_rng(seed)
    ids, labels, clusters, comps = [], [], [], []
    for a in range(n_articles):
        for j in range(per):
            ids.append(f"evidence-{a * 10 + j}")
            labels.append(int(rng.integers(3)))
            clusters.append(str(2000 + a))
            comps.append(["placebo", "baseline", "week 4", "usual care"][(a + j) % 4])
    labels = np.array(labels)
    n = len(ids)
    z = rng.normal(size=(n, 3))
    right = rng.random(n) < 0.8
    z[np.arange(n), labels] += np.where(right, 4.0, -4.0)
    raw = softmax(z)
    cal = A.temperature_family(np.log(raw), [0.3])
    exch = raw[:, [1, 0, 2]].copy()
    flip = rng.random(n) < 0.15
    exch[flip] = raw[flip]                                          # these do not follow the exchange (unless "no difference")
    runs = [softmax(z + rng.normal(0, 0.5, size=z.shape)) for _ in range(3)]
    rec = [{"id": i, "label": int(y), "calibrate": True, "group": {"pmcid": c},
            "state": {"intervention": "x", "comparator": cp, "outcome": "o", "article": ""}}
           for i, y, c, cp in zip(ids, labels, clusters, comps)]
    p = {"records": write_jsonl(tmp_path / "validation.jsonl", rec),
         "clean": write_jsonl(tmp_path / "clean.jsonl", [r for r in rec if int(r["group"]["pmcid"]) < clean_below]),
         "calibrated": write_preds(tmp_path / "cal.csv", ids, labels, cal),
         "raw": write_preds(tmp_path / "raw.csv", ids, labels, raw),
         "exchanged": write_preds(tmp_path / "exch.csv", ids[:-1], A.EXCHANGE[labels[:-1]], exch[:-1]),
         "runs": [write_preds(tmp_path / f"run{k}.csv", ids, labels, r) for k, r in enumerate(runs)],
         "release_calibration": tmp_path / "calibration.json",
         "selection": write_jsonl(tmp_path / "selection.jsonl",
                                  [{"id": i, "covered": [True, False, None][k % 3]} for k, i in enumerate(ids)]),
         "out": tmp_path / "acceptance.json"}
    p["release_calibration"].write_text(json.dumps({"family": "temperature", "params": [0.3]}))
    return p, {"ids": ids, "labels": labels, "raw": raw, "clusters": clusters}


def stub_refit(logp, y):
    return {"rule": "a stub for the test", "family": "temperature", "params": [0.0]}


@pytest.mark.skipif(not (ROOT / "src" / "eval" / "calibrate_session7.py").exists(),
                    reason="session 8's rule is the project's src/eval/calibrate_session7.py, absent beside this copy")
def test_refit_is_session8_rule_in_the_repository():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    z = rng.normal(size=(200, 3))
    z[np.arange(200), y] += 2.0
    logp = np.log(softmax(z))
    fit = A.refit_session8(logp, y)
    from eval.calibrate_session7 import choose  # noqa: E402  (the project's rule, as refit_session8 imports it)
    chosen, fams = choose(logp, y)
    assert fit["family"] == chosen and fit["params"] == pytest.approx(fams[chosen]["params"])
    assert (fit["folds"], fit["repeats"], fit["seed"]) == (5, 20, 20260927)


def test_validation_end_to_end(tmp_path):
    p, d = made_up_validation(tmp_path)
    p["out"].write_text(json.dumps({"new_trials": {"kept": True}}))
    r = A.validation(p, refit=stub_refit, resamples=50)
    data = json.loads(p["out"].read_text())
    assert data["new_trials"] == {"kept": True} and data["validation"]["i111"]["chosen_score"] in A.SCORES
    assert r["i49"]["prompts"] == len(d["ids"]) - 1 and r["i49"]["without_exchanged_answer"] == 1
    assert r["i77"]["prompts"] == len(d["ids"])
    i111 = r["i111"]
    assert i111["prompts"] == 90 and i111["articles"] == 30
    assert i111["halves"]["first"]["articles"] == 15 and i111["halves"]["second"]["articles"] == 15
    assert i111["halves"]["second"]["drawn_one_per_article"] == 15
    drawn = i111["halves"]["second_drawn_ids"]
    assert len({d["clusters"][d["ids"].index(i)] for i in drawn}) == 15
    assert set(i111["halves"]["first_articles"]).isdisjoint(i111["halves"]["second_articles"])
    assert [s["percentile"] for s in i111["sequence"]] == list(range(99, 49, -1))
    assert i111["tested"][0]["percentile"] == 99
    # 15 drawn prompts cannot carry a bound of 0.05: no threshold, and I-56 says so
    assert i111["chosen_threshold"] is None and i111["result"].startswith("no threshold")
    assert i111["applied"]["threshold"] is None
    groups = r["i56"]["groups"]
    assert set(groups) == {"all validation prompts (the reference)", "answer: significantly increased",
                           "answer: significantly decreased", "answer: no significant difference",
                           "annotated evidence outside the input", "comparator a baseline or a time point"}
    assert groups["annotated evidence outside the input"]["prompts"] == len(d["ids"]) // 3
    assert groups["comparator a baseline or a time point"]["prompts"] == len(d["ids"]) // 2
    assert groups["answer: significantly increased"]["prompts"] == int((d["labels"] == 0).sum())
    assert groups["all validation prompts (the reference)"]["handoff"].startswith("not computed")


def test_validation_i56_handoff_at_a_threshold(tmp_path):
    p, d = made_up_validation(tmp_path, n_articles=400, per=1, seed=8, clean_below=2400)
    # a large, accurate second half: a threshold passes, and I-56 reports the hand-off at it. Right answers carry 0.998,
    # the 5 percent wrong ones 0.6; every answer follows the exchange and the runs agree, so (a) and (b) tie at AUC 1
    n, y = len(d["ids"]), d["labels"]
    wrong = np.random.default_rng(9).random(n) < 0.05
    raw = np.full((n, 3), 0.001)
    raw[np.arange(n), y] = 0.998
    raw[wrong] = 0.1
    raw[np.flatnonzero(wrong), y[wrong]] = 0.3
    raw[np.flatnonzero(wrong), (y[wrong] + 1) % 3] = 0.6
    p["raw"] = write_preds(tmp_path / "raw2.csv", d["ids"], y, raw)
    p["exchanged"] = write_preds(tmp_path / "exch2.csv", d["ids"], A.EXCHANGE[y], raw[:, [1, 0, 2]])
    p["runs"] = [write_preds(tmp_path / f"run2_{k}.csv", d["ids"], y, raw) for k in range(3)]
    r = A.validation(p, refit=stub_refit, resamples=20)
    i111 = r["i111"]
    assert i111["chosen_score"] == "confidence"                       # the tie with (b) goes to (a)
    assert i111["aucs_first_half"]["confidence"] == pytest.approx(1.0)
    assert i111["chosen_threshold"] is not None and i111["applied"]["threshold"] == pytest.approx(0.998)
    assert i111["chosen_threshold"]["percentile"] == 50 and len(i111["tested"]) == 50
    g = r["i56"]["groups"]["all validation prompts (the reference)"]
    assert g["kept"] + g["handed_off"] == n and g["handed_off"] == int(wrong.sum())
    assert g["accuracy_among_kept"] == 1.0 and g["handoff_rate"] == pytest.approx(wrong.mean())


def made_up_new_trials(tmp_path, score="confidence", threshold=0.9):
    rng = np.random.default_rng(4)
    ids = [f"ct11-NCT0000{k:04d}-1-1" for k in range(60)]
    z = rng.normal(size=(60, 3)) * 2.5
    raw = softmax(z)
    released = A.temperature_family(np.log(raw), [0.3])
    preds = write_preds(tmp_path / "newtrials.csv", ids, [-1] * 60, released)
    rule = [int(rng.integers(3)) for _ in ids]
    rule_rows = [{"id": i, "label": "" if k == 5 else A.ANSWERS[y]} for k, (i, y) in enumerate(zip(ids, rule))]
    rule_path = write_csv(tmp_path / "rule_labels.csv", ["id", "label"], rule_rows)
    sample = ids[:20]
    settled_answers = [A.CANT_TELL if k % 7 == 0 else A.ANSWERS[rule[k]] for k in range(20)]
    settled = write_csv(tmp_path / "settled.csv", ["prompt_id", "settled_answer"],
                        [{"prompt_id": i, "settled_answer": a.upper() if k == 1 else a}
                         for k, (i, a) in enumerate(zip(sample, settled_answers))])
    cal = tmp_path / "calibration.json"
    cal.write_text(json.dumps({"family": "temperature", "params": [0.3]}))
    out = tmp_path / "acceptance.json"
    out.write_text(json.dumps({"validation": {"i111": {"applied": {
        "score": score, "threshold": threshold, "percentile": 95,
        "calibration": {"family": "temperature", "params": [0.0]}}}}}))
    p = {"settled": settled, "out": out, "new_predictions": preds, "rule_labels": rule_path, "release_calibration": cal}
    return p, {"ids": ids, "raw": raw, "rule": np.array(rule), "settled": settled_answers}


def test_newtrials_refuses_without_settled_csv(tmp_path):
    p = {k: tmp_path / "missing" / k for k in ("settled", "out", "new_predictions", "rule_labels",
                                                "release_calibration")}
    with pytest.raises(SystemExit) as e:
        A.newtrials(p)
    assert "settled.csv" in str(e.value) or "settled" in str(e.value)
    assert not (tmp_path / "missing").exists()                          # nothing written, nothing else opened


def test_newtrials_end_to_end(tmp_path):
    p, d = made_up_new_trials(tmp_path)
    r = A.newtrials(p)
    data = json.loads(p["out"].read_text())
    assert "validation" in data and data["new_trials"]["prompts"] == 60
    conf, ans = d["raw"].max(1), d["raw"].argmax(1)                     # I-111's calibration (T = 1) gives the raw ones
    acc = conf >= 0.9
    has_rule = np.array([k != 5 for k in range(60)])
    rule = r["i111"]["against_rule_labels"]
    assert rule["prompts"] == 59 and rule["accepted"] == int((acc & has_rule).sum())
    assert rule["errors"] == int(((ans != d["rule"]) & acc & has_rule).sum())
    lo, hi = A.exact_interval(rule["errors"], rule["accepted"])
    assert rule["interval_95"] == {"low": lo, "high": hi} and rule["reading"] == A.target_reading(lo, hi)
    settled_idx = np.array([A.ANSWERS.index(a) if a in A.ANSWERS else -1 for a in d["settled"]])
    sample = (settled_idx >= 0) & has_rule[:20]                         # prompt 5, left out at step 5, leaves the sample
    s = r["i111"]["against_settled_answers"]
    assert s["prompts"] == int(sample.sum()) == 16 and r["sample_cant_tell"] == int((settled_idx < 0).sum()) == 3
    assert r["sample_left_out_at_step_5"] == 1 and r["sample_with_settled_answer"] == 16
    assert s["accepted"] == int((acc[:20] & sample).sum())
    assert s["errors"] == int(((ans[:20] != settled_idx) & acc[:20] & sample).sum())
    g = r["i56"]["groups"]["rule label: significantly increased"]
    assert g["prompts"] == int(((d["rule"] == 0) & has_rule).sum()) and "handoff_rate" in g
    assert any("cannot occur" in n for n in r["i56"]["notes"])


def test_newtrials_not_built_or_no_threshold(tmp_path):
    p, _ = made_up_new_trials(tmp_path / "a", score="negative_mutual_information")
    r = A.newtrials(p)
    assert r["i111"]["not_built"].startswith("NOT BUILT") and "three runs" in r["i111"]["not_built"]
    assert r["i56"]["groups"]["rule label: significantly increased"]["handoff"].startswith("NOT BUILT")
    p, _ = made_up_new_trials(tmp_path / "b", threshold=None)
    r = A.newtrials(p)
    assert r["i111"]["result"].startswith("no threshold")


def test_no_dashes_or_barred_words_in_the_files():
    barred = [chr(0x2013), chr(0x2014), chr(0x2212)]
    words = ["lock" + "ed", "fish" + "ing"]
    for f in (ROOT / "src" / "eval" / "acceptance_session11.py", ROOT / "src" / "eval" / "contamination_session11.py",
              Path(__file__)):
        text = f.read_text(encoding="utf-8")
        assert not any(c in text for c in barred), f.name
        assert not any(w in text.lower() for w in words), f.name


# ==============================================================================================================
# Session 11's tests of the extractor check, the usage check from whole articles, the report's figure check and the pod
# driver (docs/prompt_session11.md, step 2), with made-up inputs only: no network, no GPU, no model, no file of the pool.
#
# Covered, as step 2 asks: the parse of model outputs (valid, fenced in a code block, invalid, not an array, elements left
# out); the cut to the token budget with a made-up tokenizer; the matching rule (the assignment, the 0.5 threshold on each
# of the three scores, stop words removed); recall and the matched share; the pass criterion at its edges; the usage
# check's verdict rules at their edges; the figure check's PASS, MISMATCH and NO SOURCE; the pod script passing bash -n and
# every stage after prepare refusing to run without osf_filed.txt (the script run in a temporary folder through
# EDDM_S11_ROOT, so that nothing real is touched). Also, since these run on a paid pod or on Johann's Mac: the text the
# extractor reads and its input files; extract's generate part with stand-ins for torch and transformers (a stop part way,
# the run that continues, the records) and its timing part; match and score end to end; the usage check's records and its
# compare; the Mac script end to end with stand-ins for uv, shasum and the release (once only, an attempt that stopped kept,
# a release that differs refused); the pod's stages off the pod with a stand-in release and nvidia-smi (chunks, a chunk
# that stops and the stage run again, the CSVs, the timing files, base_order's command, the extractor stage's wiring,
# package's zip and manifest), one stage at a time, upload_list and the CSV conversion.
#
# src/tasks/evidence_inference.py and src/eval/metrics.py are the repository's own modules. When this file is tested apart
# from the repository (as in the cloud workspace, where only the session's new files sit beside it), they are read from the
# repository's read-only copy that EDDM_REPO_COPY names (default /mnt/user-data/uploads/ed-decision-model).
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "eval"))
if not (ROOT / "src" / "tasks" / "evidence_inference.py").exists():
    COPY = Path(os.environ.get("EDDM_REPO_COPY", "/mnt/user-data/uploads/ed-decision-model"))
    sys.path.append(str(COPY / "src" / "tasks"))
    sys.path.append(str(COPY / "src" / "eval"))

import check_session11_figures as F  # noqa: E402
import extractor_session11 as X  # noqa: E402
import usage_check_whole_v0_5 as U  # noqa: E402

POD = ROOT / "scripts" / "pod_session11.sh"
USAGE_SH = ROOT / "scripts" / "usage_check_whole_v0_5.sh"
AFTER_PREPARE = ("new_trials", "ei_checks", "pubmedqa_title", "base_order", "extractor", "package")
EI_OPTIONS = ("significantly increased", "significantly decreased", "no significant difference")


LINE_SEPARATOR, NEXT_LINE = chr(0x2028), chr(0x85)  # characters str.splitlines would split a JSON Lines record at


def write_jsonl_c(path, rows):
    """JSON Lines as the project writes them (ensure_ascii False), so that U+2028 and U+0085 stay as characters."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


# ---------------------------------------------------------------- the parse of the extractor's outputs

GOOD = [{"intervention": "Drug A", "comparator": "Placebo", "outcome": "Pain at 6 weeks"},
        {"intervention": "Drug A", "comparator": "Placebo", "outcome": "Nausea"}]


def test_parse_valid_json():
    p = X.parse_output("  " + json.dumps(GOOD) + "\n")
    assert p["status"] == "json" and p["value"] == GOOD and p["error"] is None
    prompts, left, shape = X.prompts_from(p["value"])
    assert shape == "array" and not left
    assert [q["item_index"] for q in prompts] == [0, 1] and prompts[1]["outcome"] == "Nausea"


@pytest.mark.parametrize("text", [
    "```json\n" + json.dumps(GOOD) + "\n```",
    "Here are the comparisons:\n```\n" + json.dumps(GOOD, indent=2) + "\n```\nThat is all.",
    "```JSON\n" + json.dumps(GOOD) + "\n```\n```json\n[]\n```",          # the first fenced block is the one read
])
def test_parse_fenced_in_a_code_block(text):
    p = X.parse_output(text)
    assert p["status"] == "fenced" and p["value"] == GOOD


@pytest.mark.parametrize("text", [
    "I could not find any comparison.",
    json.dumps(GOOD)[:-5],                                               # cut short at the 1,024-token limit
    "```json\n" + json.dumps(GOOD)[:-5] + "\n```",                       # a fenced block that is not valid JSON
    "```json\n" + json.dumps(GOOD),                                      # a fence never closed
    "",
])
def test_parse_invalid_gives_no_prompts(text):
    p = X.parse_output(text)
    assert p["status"] == "not parsed" and p["value"] is None and p["error"]


def test_parsed_but_not_an_array_gives_no_prompts():
    p = X.parse_output(json.dumps({"comparisons": GOOD}))
    assert p["status"] == "json"
    prompts, left, shape = X.prompts_from(p["value"])
    assert prompts == [] and left == [] and shape == "not an array"


def test_elements_left_out_with_their_reasons():
    items = [GOOD[0], "Drug A vs placebo", {"intervention": "A", "comparator": "B"},
             {"intervention": "A", "comparator": 3, "outcome": "C"}, {"intervention": " ", "comparator": "B", "outcome": "C"},
             dict(GOOD[1], extra="ignored")]
    prompts, left, shape = X.prompts_from(items)
    assert [q["item_index"] for q in prompts] == [0, 5] and "extra" not in prompts[1]
    assert [x["item_index"] for x in left] == [1, 2, 3, 4]
    assert left[0]["reason"] == "not an object"
    assert left[1]["reason"].endswith("outcome") and left[2]["reason"].endswith("comparator")
    assert left[3]["reason"] == "a key empty: intervention"
    assert prompts[0]["intervention"] == "Drug A"                       # the texts exactly as written


def test_extracted_records_ids_and_whole_articles():
    outs = [{"pmcid": "PMC20", "prompts": [dict(GOOD[0], k=1, item_index=0), dict(GOOD[1], k=2, item_index=2)]},
            {"pmcid": "PMC3", "prompts": []}]
    wholes = [{"pmcid": "PMC3", "text": "TITLE: three\n"}, {"pmcid": "PMC20", "text": "TITLE: twenty\n"}]
    recs = X.extracted_records(outs, wholes)
    assert [r["id"] for r in recs] == ["ex11-PMC20-1", "ex11-PMC20-2"]
    assert recs[0]["qid"] == "evidence_effect" and recs[0]["state"]["article"] == "TITLE: twenty\n"
    assert set(recs[0]["state"]) == {"intervention", "comparator", "outcome", "article"} and "label" not in recs[0]
    with pytest.raises(SystemExit):
        X.extracted_records(outs[:1], wholes)                            # an article with no output yet


# ---------------------------------------------------------------- the cut to the token budget

class WordTokenizer:
    """A made-up tokenizer: one token for each run of characters between spaces; its chat template wraps the message."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert tokenize is False and add_generation_prompt is True and len(messages) == 1
        return "<|im_start|>user\n" + messages[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n"

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        assert add_special_tokens is False
        return {"input_ids": text.split()}


def test_cut_to_budget_with_a_made_up_tokenizer():
    tok = WordTokenizer()
    overhead = X.input_tokens(tok, "")
    assert overhead == len(X.INSTRUCTION.split()) + 3                 # the instruction and the template's three tokens
    text = " ".join(f"w{i}" for i in range(500))
    kept, n, cut = X.cut_to_budget(text, lambda t: X.input_tokens(tok, t), budget=overhead + 100)
    assert cut and text.startswith(kept) and n == X.input_tokens(tok, kept) <= overhead + 100
    assert X.input_tokens(tok, text[:len(kept) + 1]) > overhead + 100   # the longest prefix that fits
    # the template glues the text's last word to its end-of-turn mark, as a real template can: the whole input is counted
    kept2, n2, cut2 = X.cut_to_budget(text, lambda t: X.input_tokens(tok, t), budget=overhead + 500)
    assert (kept2, cut2) == (text, False) and n2 == X.input_tokens(tok, text) <= overhead + 500   # it fits: not cut
    with pytest.raises(ValueError):
        X.cut_to_budget(text, lambda t: X.input_tokens(tok, t), budget=overhead - 1)


def test_build_input_puts_the_instruction_first():
    tok = WordTokenizer()
    rendered, kept, n, cut = X.build_input(tok, "TITLE: a trial\n\nABSTRACT:\nIt worked.", budget=8192)
    assert not cut and kept.startswith("TITLE:")
    assert rendered == ("<|im_start|>user\n" + X.INSTRUCTION + "\n\nTITLE: a trial\n\nABSTRACT:\nIt worked."
                        "<|im_end|>\n<|im_start|>assistant\n")
    assert X.INSTRUCTION.startswith("List every comparison this article reports between groups of a randomized trial.")
    assert X.INSTRUCTION.endswith("Answer with JSON only: a list of objects with the keys intervention, comparator and outcome.")


# ---------------------------------------------------------------- extract's generate and timing parts, with stand-ins

class FakeTensor:
    """Just enough of a tensor for generate(): a batch of one row of token IDs."""

    def __init__(self, row):
        self.row = list(row)

    @property
    def shape(self):
        return (1, len(self.row))

    def to(self, device):
        return self

    def __getitem__(self, key):
        return FakeTensor(self.row[key[1]])

    def tolist(self):
        return list(self.row)


class FakeTransformers:
    """Stand-ins for torch and transformers: a word tokenizer whose vocabulary also holds each made-up output as one token,
    and a model that answers each article with the next made-up output, then its end-of-turn token."""

    EOS = 0

    def __init__(self, outputs, stop_at=None):
        self.outputs, self.stop_at, self.calls, self.loads = list(outputs), stop_at, [], 0
        self.vocab, self.inv = {"<|im_end|>": self.EOS}, {self.EOS: "<|im_end|>"}
        fake = self

        class Tok(WordTokenizer):
            eos_token_id, pad_token_id = fake.EOS, None

            def __call__(self, text, add_special_tokens=False, return_tensors=None):
                ids = [fake.token(w) for w in text.split()]
                return {"input_ids": FakeTensor(ids) if return_tensors == "pt" else ids}

            def decode(self, ids, skip_special_tokens=True):
                return " ".join(fake.inv[i] for i in ids if not (skip_special_tokens and i == fake.EOS))

        class Model:
            def __init__(self):
                self.generation_config = type("GC", (), {"eos_token_id": [fake.EOS], "pad_token_id": None,
                                                         "do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                                                         "num_beams": 1})()

            def to(self, device):
                return self

            def eval(self):
                return self

            def generate(self, input_ids, **kw):
                fake.calls.append(kw)
                if fake.stop_at is not None and len(fake.calls) == fake.stop_at:
                    fake.stop_at = None
                    raise RuntimeError("a made-up stop in the middle of the run")
                text = fake.outputs.pop(0)
                return FakeTensor(input_ids.row + [fake.token(text, whole=True), fake.EOS])

        class Auto:
            @staticmethod
            def from_pretrained(path, **kw):
                fake.loads += 1
                return Model()

        self.torch = type(sys)("torch")
        self.torch.bfloat16 = "bfloat16"
        self.torch.no_grad = lambda: __import__("contextlib").nullcontext()
        self.torch.ones_like = lambda t: FakeTensor([1] * len(t.row))
        self.torch.cuda = type("cuda", (), {"synchronize": staticmethod(lambda: None),
                                            "is_available": staticmethod(lambda: False)})
        self.transformers = type(sys)("transformers")
        self.transformers.AutoTokenizer = type("AutoTokenizer", (), {"from_pretrained": staticmethod(lambda p, **k: Tok())})
        self.transformers.AutoModelForCausalLM = Auto

    def token(self, text, whole=False):
        if text not in self.vocab:
            self.vocab[text] = len(self.vocab)
            self.inv[self.vocab[text]] = text
        return self.vocab[text]


def generate_layout(root):
    arts = [{"pmcid": f"PMC{k}", "text": f"TITLE: Trial {k}\n\nABSTRACT:\nIt worked {k}."} for k in (1, 2, 3)]
    write_jsonl_c(root / X.ARTICLES, arts)
    write_jsonl_c(root / X.WHOLE, [{"pmcid": a["pmcid"], "text": a["text"] + "\n\nBODY.RESULTS:\nThe whole text."} for a in arts])
    model = root / "hf" / "qwen3_4b_instruct_2507"
    model.mkdir(parents=True)
    (model / "REVISION.txt").write_text(f"revision {X.MODEL_REVISION}\nrepository {X.MODEL_REPO}\n")
    return model


def test_generate_resumes_and_writes_the_records(tmp_path, monkeypatch):
    model = generate_layout(tmp_path)
    fenced = "```json\n" + json.dumps(GOOD[:1]) + "\n```"
    fake = FakeTransformers([json.dumps(GOOD), fenced, "There are no comparisons here."], stop_at=2)
    monkeypatch.setitem(sys.modules, "torch", fake.torch)
    monkeypatch.setitem(sys.modules, "transformers", fake.transformers)
    with pytest.raises(RuntimeError):
        X.generate(model, tmp_path, device="cpu")                         # a stop at the second article
    assert [o["pmcid"] for o in X.read_jsonl(tmp_path / X.OUTPUTS)] == ["PMC1"]
    summary = X.generate(model, tmp_path, device="cpu")                    # run again: it continues at the second
    outs = X.read_jsonl(tmp_path / X.OUTPUTS)
    assert [o["pmcid"] for o in outs] == ["PMC1", "PMC2", "PMC3"]
    assert [o["parse"] for o in outs] == ["json", "fenced", "not parsed"] and outs[2]["prompts"] == []
    assert all(o["ended_by"] == "end of turn" and not o["cut"] and o["seconds"] >= o["generate_seconds"] for o in outs)
    assert all(c["do_sample"] is False and c["num_beams"] == 1 and c["max_new_tokens"] == 1024 for c in fake.calls)
    recs = X.read_jsonl(tmp_path / X.EXTRACTED)
    assert [r["id"] for r in recs] == ["ex11-PMC1-1", "ex11-PMC1-2", "ex11-PMC2-1"]
    assert recs[2]["state"]["article"].endswith("The whole text.") and recs[1]["state"]["outcome"] == "Nausea"
    assert summary["not_parsed"] == 1 and summary["parsed_from_a_fenced_block"] == 1 and summary["prompts"] == 3
    loads = fake.loads
    X.generate(model, tmp_path, device="cpu")                              # every article done: no model is loaded
    assert fake.loads == loads
    chunks = write_jsonl_c(tmp_path / "chunks.jsonl", [
        {"chunk": "records_0001.jsonl", "records": 3, "seconds": 9.0, "exit_status": 1},
        {"chunk": "records_0001.jsonl", "records": 3, "seconds": 6.0, "exit_status": 0}])
    t = X.write_timing(tmp_path, chunks)
    assert t["v0_5"]["prompts"] == 3 and t["v0_5"]["seconds_per_extracted_prompt"] == 2.0   # the run that finished
    assert t["extractor"]["articles"] == 3 and t["extractor"]["counts"]["not_parsed"] == 1
    assert set(t["inputs_sha256"]) == {X.ARTICLES, X.WHOLE, X.EXTRACTED}
    (model / "REVISION.txt").write_text("revision 0000\n")
    with pytest.raises(SystemExit):
        X.generate(model, tmp_path, device="cpu")                          # the pinned revision is checked first


# ---------------------------------------------------------------- the text the extractor reads

ARTICLE = ("TITLE: A made-up trial\n\nABSTRACT.BACKGROUND:\nWhy we did it.\n\nBODY.METHODS:\nWe randomized 30 people.\n\n"
           "BODY.RESULTS:\nPain fell.\n\nNausea rose.\n\nBODY.DISCUSSION:\nIt worked.\n\nBODY.ADVERSE EVENTS:\nNone serious.")


def test_extractor_text_is_title_abstract_then_results_passages():
    text, counts = X.extractor_text(ARTICLE)
    assert text == ("TITLE: A made-up trial\n\nABSTRACT.BACKGROUND:\nWhy we did it.\n\nBODY.RESULTS:\nPain fell.\n\n"
                    "Nausea rose.\n\nBODY.ADVERSE EVENTS:\nNone serious.")
    assert counts == {"passages": 5, "results_passages": 3, "chars": len(text)}
    plain, c = X.extractor_text("TITLE: No body\n\nABSTRACT:\nOnly an abstract.")
    assert plain == "TITLE: No body\n\nABSTRACT:\nOnly an abstract." and c["results_passages"] == 0


def made_up_records(root):
    recs = []
    for k, (pid, pmcid, iv, cp, out, lab) in enumerate([
            ("11", "20", "Drug A", "Placebo", "Pain", 1), ("12", "20", "Drug A", "Placebo", "Nausea", 0),
            ("13", "3", "Exercise", "Usual care", "Weight", 2)]):
        recs.append({"id": f"evidence-{pid}", "qid": "evidence_effect", "label": lab,
                     "state": {"intervention": iv, "comparator": cp, "outcome": out, "article": "cut text"},
                     "group": {"source": "evidence_inference_v2", "pmcid": pmcid, "flag": "none"}})
    return write_jsonl_c(root / X.TEST_RECORDS, recs)


def test_build_inputs_on_made_up_files(tmp_path):
    made_up_records(tmp_path)
    raw = tmp_path / X.RAW_TXT
    raw.mkdir(parents=True)
    (raw / "PMC20.txt").write_text(ARTICLE, encoding="utf-8")
    (raw / "PMC3.txt").write_text("TITLE: Three\n\nABSTRACT:\nShort.", encoding="utf-8")
    summary = X.build_inputs(tmp_path, expected_sha256=None, expected=(3, 2))
    arts = X.read_jsonl(tmp_path / X.ARTICLES)
    wholes = X.read_jsonl(tmp_path / X.WHOLE)
    assert [a["pmcid"] for a in arts] == ["PMC3", "PMC20"] == [w["pmcid"] for w in wholes]   # numeric order
    assert wholes[1]["text"] == ARTICLE and arts[1]["text"].endswith("None serious.")
    assert summary["without_a_results_passage"] == 1
    with pytest.raises(SystemExit):
        X.build_inputs(tmp_path, expected_sha256="0" * 64)              # FIXED INPUTS' SHA-256 is checked first


# ---------------------------------------------------------------- the matching rule

def test_words_lowercased_without_stop_words():
    assert X.words("The Placebo group of patients") == ["placebo"]
    assert X.words("Vitamin D 1000 IU versus placebo") == ["vitamin", "d", "1000", "iu", "placebo"]
    assert X.word_f1("placebo group", "Placebo") == 1.0
    assert X.word_f1("the patients", "a group") == 1.0                  # both without words
    assert X.word_f1("placebo", "patients") == 0.0                      # one without words
    assert X.word_f1("blood pressure systolic", "blood") == 0.5         # precision 1/3, recall 1
    assert X.word_f1("pain pain", "pain") == pytest.approx(2 / 3)       # words counted as bags


def prompt(i, iv, cp, out):
    return {"id": i, "intervention": iv, "comparator": cp, "outcome": out}


def test_assignment_one_to_one_on_the_mean():
    annotated = [prompt("evidence-1", "Drug A", "Placebo", "Pain score"), prompt("evidence-2", "Drug A", "Placebo", "Nausea")]
    extracted = [prompt("ex11-PMC1-1", "drug A", "placebo group", "nausea"),
                 prompt("ex11-PMC1-2", "Drug A", "the placebo", "pain score at week 6"),
                 prompt("ex11-PMC1-3", "Surgery", "Waiting list", "Mortality")]
    pairs = X.match_article(extracted, annotated)
    got = {p["extracted_id"]: p["annotated_id"] for p in pairs}
    assert got == {"ex11-PMC1-1": "evidence-2", "ex11-PMC1-2": "evidence-1"}    # one to one; the third is left over
    assert all(p["matched"] for p in pairs)
    first = [p for p in pairs if p["extracted_id"] == "ex11-PMC1-1"][0]
    assert first["f1"] == {"intervention": 1.0, "comparator": 1.0, "outcome": 1.0} and first["mean_f1"] == 1.0
    assert X.match_article([], annotated) == [] and X.match_article(extracted, []) == []


def test_threshold_on_each_of_the_three():
    annotated = [prompt("a1", "Drug A", "Placebo", "blood")]
    at_edge = X.match_article([prompt("e1", "Drug A", "Placebo", "blood pressure systolic")], annotated)
    assert at_edge[0]["f1"]["outcome"] == 0.5 and at_edge[0]["matched"]            # 0.5 counts
    below = X.match_article([prompt("e2", "Drug A", "Placebo", "blood pressure systolic diastolic")], annotated)
    assert below[0]["f1"]["outcome"] == 0.4 and not below[0]["matched"]                # one score below 0.5
    assert below[0]["mean_f1"] == pytest.approx(0.8)                                   # though the mean is high


def test_assigned_on_the_mean_then_the_threshold():
    """The plan assigns on the mean and then applies the threshold: a pair assigned with one score below 0.5 is not
    matched, and its prompts are not offered to another pair."""
    annotated = [prompt("a1", "aspirin", "placebo", "stroke"), prompt("a2", "aspirin", "placebo", "bleeding stroke x y")]
    extracted = [prompt("e1", "aspirin", "placebo", "stroke bleeding w z q r")]
    pairs = X.match_article(extracted, annotated)
    assert len(pairs) == 1 and pairs[0]["annotated_id"] == "a2" and not pairs[0]["matched"]
    alone = X.match_article(extracted, annotated[:1])
    assert alone[0]["f1"]["outcome"] < 0.5                                         # e1 with a1 would not match either


def test_recall_and_the_matched_share():
    pairs = [{"pmcid": "PMC1", "extracted_id": "e1", "annotated_id": "a1", "matched": True},
             {"pmcid": "PMC1", "extracted_id": "e2", "annotated_id": "a2", "matched": False},
             {"pmcid": "PMC2", "extracted_id": "e3", "annotated_id": "a3", "matched": True},
             {"pmcid": "PMC3", "extracted_id": "e4", "annotated_id": "a4", "matched": True}]
    rs = X.recall_and_share(pairs, n_annotated=10, n_extracted=8)
    assert rs["recall"] == {"matched_annotated": 3, "annotated": 10, "value": 0.3}
    assert rs["matched_share"]["matched_extracted"] == 3 and rs["matched_share"]["value"] == 3 / 8
    assert "not a precision" in rs["matched_share"]["note"]
    assert X.recall_and_share([], 1218, 0)["matched_share"]["value"] is None


@pytest.mark.parametrize("matched,f1_ex,f1_ann,verdict", [
    (609, 0.75, 0.70, "PASS"),       # recall exactly 0.50; a difference of 0.05 (0.050000000000000044 in floating point)
    (609, 0.80, 0.75, "PASS"),
    (609, 0.70, 0.75, "PASS"),       # within 0.05 on either side
    (608, 0.75, 0.75, "FAIL"),       # recall just below 0.50
    (609, 0.6999, 0.75, "FAIL"),     # 0.0501 lower
    (609, 0.8101, 0.75, "FAIL"),     # 0.0601 higher: "within" is read on both sides
    (1218, None, None, "FAIL"),      # no matched prompt: no macro-F1
    (0, 0.75, 0.75, "FAIL"),
])
def test_pass_criterion_at_its_edges(matched, f1_ex, f1_ann, verdict):
    c = X.pass_criterion(matched, 1218, f1_ex, f1_ann)
    assert c["verdict"] == verdict
    assert c["recall_at_least_0_50"] is (matched >= 609)


def test_match_and_score_end_to_end(tmp_path):
    made_up_records(tmp_path)
    write_jsonl_c(tmp_path / X.EXTRACTED, [
        {"id": "ex11-PMC20-1", "qid": "evidence_effect", "group": {"pmcid": "PMC20", "k": 1},
         "state": {"intervention": "drug A", "comparator": "placebo", "outcome": "pain", "article": "whole"}},
        {"id": "ex11-PMC20-2", "qid": "evidence_effect", "group": {"pmcid": "PMC20", "k": 2},
         "state": {"intervention": "drug A", "comparator": "placebo", "outcome": "headache", "article": "whole"}},
        {"id": "ex11-PMC3-1", "qid": "evidence_effect", "group": {"pmcid": "PMC3", "k": 1},
         "state": {"intervention": "exercise", "comparator": "usual care", "outcome": "body weight", "article": "whole"}}])
    m = X.run_match(tmp_path, expected_sha256=None, n_annotated=3)
    assert m["matched_pairs"] == 2 and m["recall"]["matched_annotated"] == 2 and m["matched_share"]["extracted"] == 3
    rows = X.from_table(m["pairs"])
    assert {r["extracted_id"]: r["annotated_id"] for r in rows if r["matched"]} == {"ex11-PMC20-1": "evidence-11",
                                                                                  "ex11-PMC3-1": "evidence-13"}
    csv_ex = tmp_path / X.EXTRACTED_CSV
    csv_ex.parent.mkdir(parents=True, exist_ok=True)
    csv_ex.write_text("id,label,p0,p1,p2\nex11-PMC20-1,-1,0.1,0.8,0.1\nex11-PMC20-2,-1,0.3,0.3,0.4\n"
                      "ex11-PMC3-1,-1,0.2,0.2,0.6\n")
    csv_ev = tmp_path / X.EVALUATED_CSV
    csv_ev.parent.mkdir(parents=True, exist_ok=True)
    csv_ev.write_text("id,label,p0,p1,p2\nevidence-11,1,0.1,0.7,0.2\nevidence-12,0,0.6,0.2,0.2\nevidence-13,2,0.5,0.1,0.4\n")
    s = X.run_score(tmp_path, expected_sha256=None)
    fig = s["v0_5_on_the_matched_prompts"]
    assert fig["n"] == 2 and fig["extractor_wording"]["macro_f1"] == 1.0
    assert fig["extractor_wording"]["log_loss"] == pytest.approx(-(math.log(0.8) + math.log(0.6)) / 2)
    assert fig["annotators_wording"]["macro_f1"] == pytest.approx(1 / 3)        # 1 right of 2: F1 1, 0 and 0 over three answers
    assert s["pass_criterion"]["verdict"] == "FAIL" and s["pass_criterion"]["recall_at_least_0_50"]
    saved = json.loads((tmp_path / X.RESULT).read_text())
    assert set(saved) == {"plan", "match", "score"}
    X.run_match(tmp_path, expected_sha256=None, n_annotated=3)                 # match again: the old score is removed
    assert "score" not in json.loads((tmp_path / X.RESULT).read_text())


# ---------------------------------------------------------------- the usage check's verdict rules

def answer(probs):
    return {"id": None, "qid": "evidence_effect", "probabilities": dict(zip(EI_OPTIONS, probs))}


def compare(evaluated, released):
    ids = [f"evidence-{k}" for k in range(len(evaluated))]
    ev = {i: (0, p) for i, p in zip(ids, evaluated)}
    ans = {i: dict(answer(p), id=i) if p is not None else None for i, p in zip(ids, released)}
    return U.compare_question("evidence_effect", ids, ev, {k: v for k, v in ans.items() if v is not None})


def test_usage_top_probability_at_least_0_6_keeps_its_top_answer():
    at = compare([[0.6, 0.39, 0.01]], [[0.39, 0.6, 0.01]])                  # 0.6 exactly counts: its top changed
    assert at["criterion_a"] == "FAIL" and at["verdict"] == "FAIL"
    assert len(at["top_answer_changed_at_0_6_or_more"]) == 1 and at["below_0_6_count"] == 0
    below = compare([[0.5999, 0.3901, 0.01]], [[0.3901, 0.5999, 0.01]])     # just below 0.6: listed, not counted in (a)
    assert below["criterion_a"] == "PASS" and below["below_0_6_count"] == 1 and below["below_0_6_top_changed"] == 1
    tie = compare([[0.45, 0.44, 0.11]], [[0.44, 0.45, 0.11]])               # a near tie below 0.6 that changes: passes
    assert tie["criterion_a"] == "PASS" and tie["criterion_b"] == "PASS" and tie["verdict"] == "PASS"


def test_usage_mean_absolute_difference_at_most_0_02():
    edge = compare([[0.607, 0.343, 0.05]], [[0.577, 0.373, 0.05]])          # a mean of exactly 0.02
    assert edge["mean_absolute_difference"] == 0.02 and edge["criterion_b"] == "PASS" and edge["verdict"] == "PASS"
    over = compare([[0.607, 0.343, 0.05]], [[0.576, 0.374, 0.05]])          # a little more
    assert over["mean_absolute_difference"] > 0.02 and over["criterion_b"] == "FAIL" and over["verdict"] == "FAIL"


def test_usage_failures_fail_the_question():
    ids = ["evidence-0", "evidence-1"]
    ev = {i: (0, [0.9, 0.05, 0.05]) for i in ids}
    ok = {"evidence-0": dict(answer([0.9, 0.05, 0.05]), id="evidence-0")}
    missing = U.compare_question("evidence_effect", ids, ev, ok)
    assert missing["verdict"] == "FAIL" and missing["failures"] == [{"id": "evidence-1", "reason": "not answered"}]
    errored = U.compare_question("evidence_effect", ids, ev, dict(ok, **{"evidence-1": {"id": "evidence-1", "error": "x"}}))
    assert errored["verdict"] == "FAIL" and "error" in errored["failures"][0]["reason"]


def usage_layout(root, n=3, probs=(0.8, 0.1, 0.1)):
    """A made-up project: session 10's ids.json and records, EI's raw texts with download_progress.json, the evaluated file."""
    root = Path(root)
    ids = [f"evidence-{k}" for k in range(n)]
    recs = [{"id": i, "qid": "evidence_effect", "state": {"intervention": "A", "comparator": "B", "outcome": f"O{k}",
                                                          "article": "the cut text"},
             "label": 0, "group": {"pmcid": str(100 + k), "flag": "none"}} for k, i in enumerate(ids)]
    src = write_jsonl_c(root / "data/processed/session10/usage_check_evidence_effect_records.jsonl", recs)
    ev = root / "results/fiorillo_v0_5/predictions/s9_ei_wavg_evidence_effect_test.csv"
    ev.parent.mkdir(parents=True, exist_ok=True)
    ev.write_text("id,label,p0,p1,p2\n" + "".join(f"{i},0,{probs[0]},{probs[1]},{probs[2]}\n" for i in ids))
    files = {}
    for k in range(n):
        rel = f"annotations/txt_files/PMC{100 + k}.txt"
        p = root / U.RAW / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"TITLE: Trial {k}\n\nABSTRACT:\nWhole text {k}.\n\nBODY.RESULTS:\nIt\u2028worked.\n".encode("utf-8"))
        files[rel] = {"sha256": U.sha256_file(p), "bytes": p.stat().st_size}
    (root / U.RAW / U.RAW_PROGRESS).write_text(json.dumps({"files": files}))
    first = {"questions": {"evidence_effect": {"ids": ids, "records_file": "data/processed/session10/usage_check_evidence_effect_records.jsonl",
                                               "records_file_sha256": U.sha256_file(src),
                                               "evaluated": "results/fiorillo_v0_5/predictions/s9_ei_wavg_evidence_effect_test.csv",
                                               "evaluated_sha256": U.sha256_file(ev)}}}
    (root / U.FIRST_IDS).parent.mkdir(parents=True, exist_ok=True)
    (root / U.FIRST_IDS).write_text(json.dumps(first))
    return ids


def test_usage_records_with_whole_articles(tmp_path):
    ids = usage_layout(tmp_path)
    facts = U.build(tmp_path, n=3)
    recs = [json.loads(line) for line in (tmp_path / U.RECORDS).read_text(encoding="utf-8").split("\n") if line.strip()]
    assert [r["id"] for r in recs] == ids and facts["ids"] == ids
    assert recs[0]["state"]["article"] == "TITLE: Trial 0\n\nABSTRACT:\nWhole text 0.\n\nBODY.RESULTS:\nIt\u2028worked.\n"
    assert recs[0]["state"]["outcome"] == "O0" and recs[0]["label"] == 0 and recs[0]["group"]["pmcid"] == "100"
    assert U.check_records(tmp_path) == 0
    assert U.build(tmp_path, n=3)["records_file_sha256"] == facts["records_file_sha256"]   # built again: the same
    (tmp_path / U.RECORDS).write_text("{}\n")
    assert U.check_records(tmp_path) == 1
    raw = tmp_path / U.RAW / "annotations/txt_files/PMC101.txt"
    raw.write_text("changed")
    with pytest.raises(SystemExit):
        U.build(tmp_path, n=3)                                            # a raw file that differs from EI's record


def test_usage_compare_writes_the_verdict(tmp_path):
    ids = usage_layout(tmp_path)
    U.build(tmp_path, n=3)
    out = tmp_path / U.OUT_DIR
    write_jsonl_c(out / "answers_evidence_effect.jsonl", [dict(answer([0.79, 0.11, 0.1]), id=i) for i in ids])
    (out / "run_evidence_effect.log").write_text(
        "usage_check question: evidence_effect\nusage_check device_requested: auto\nusage_check device_resolved: mps\n"
        "usage_check start_utc: 2026-10-21T10:00:00Z\nsome output\nusage_check end_utc: 2026-10-21T10:03:00Z\n"
        "usage_check exit_status: 0\n")
    r = U.compare(tmp_path)
    assert r["verdict"] == "PASS" and r["questions"]["evidence_effect"]["run"]["seconds_per_record"] == 60.0
    assert json.loads((out / "usage_check.json").read_text())["verdict"] == "PASS"


STAND_IN_SHASUM = """#!/bin/sh
# a stand-in for the Mac's shasum: the FIXED INPUTS' digests for the two release files it is asked about, and -c passes
if [ "$3" = "-c" ]; then echo "$4: OK"; exit 0; fi
case "$3" in
  *SHA256SUMS.txt) echo "SUMS  $3" ;;
  *predict_v0_5.py) echo "PREDICT  $3" ;;
  *) echo "0000  $3" ;;
esac
""".replace("SUMS ", U.SUMS_SHA256 + " ").replace("PREDICT ", U.PREDICT_SHA256 + " ")

STAND_IN_UV = """#!/bin/sh
# a stand-in for uv: "uv run [--with <package>]... python <arguments>" runs python3 with the arguments
[ "$1" = run ] || exit 2
shift
while [ "$1" = --with ]; do shift 2; done
[ "$1" = python ] || exit 2
shift
exec python3 "$@"
"""


def mac_layout(tmp_path):
    """The Mac script in a made-up project, with stand-ins for uv, shasum and the release (nothing real is read)."""
    proj = tmp_path / "project"
    ids = usage_layout(proj, n=U.N_EI, probs=(0.5, 0.3, 0.2))                 # session 10's 60 prompts, made up
    (proj / "pyproject.toml").write_text("[project]\nname = 'made-up'\n")
    for rel, text in (("scripts/usage_check_whole_v0_5.sh", USAGE_SH.read_text()),
                      ("src/eval/usage_check_whole_v0_5.py", (ROOT / "src/eval/usage_check_whole_v0_5.py").read_text()),
                      ("models/fiorillo_v0_5/release/predict_v0_5.py", STAND_IN_RELEASE),
                      ("models/fiorillo_v0_5/release/SHA256SUMS.txt", "made-up\n")):
        (proj / rel).parent.mkdir(parents=True, exist_ok=True)
        (proj / rel).write_text(text)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, text in (("shasum", STAND_IN_SHASUM), ("uv", STAND_IN_UV)):
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    env = {"PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}", "HOME": str(tmp_path), "LANG": "C.UTF-8",
           "PYTHONDONTWRITEBYTECODE": "1", "STUB_CALLS": str(tmp_path / "calls.jsonl"),
           "STUB_FAILED_ONCE": str(tmp_path / "failed_once")}
    return proj, ids, env


def run_mac(proj, env):
    return subprocess.run(["bash", str(proj / "scripts/usage_check_whole_v0_5.sh")], env=env, capture_output=True,
                          text=True, timeout=120)


def test_mac_script_runs_the_check_once(tmp_path):
    proj, ids, env = mac_layout(tmp_path)
    out = run_mac(proj, env)
    assert out.returncode == 0, out.stdout + out.stderr
    res = proj / U.OUT_DIR
    verdict = json.loads((res / "usage_check.json").read_text())
    assert verdict["verdict"] == "PASS" and verdict["questions"]["evidence_effect"]["answered"] == 60
    log = (res / "run_evidence_effect.log").read_text()
    assert "usage_check mode: whole articles" in log and "usage_check exit_status: 0" in log
    calls = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().split("\n") if x.strip()]
    assert len(calls) == 1 and calls[0]["device"] == "auto" and calls[0]["records"] == U.RECORDS
    whole = [json.loads(x) for x in (proj / U.RECORDS).read_text(encoding="utf-8").split("\n") if x.strip()]
    assert [r["id"] for r in whole] == ids and whole[0]["state"]["article"].startswith("TITLE: Trial 0")
    again = run_mac(proj, env)
    assert again.returncode == 1 and "written once" in again.stderr


def test_mac_script_keeps_an_attempt_that_stopped(tmp_path):
    proj, ids, env = mac_layout(tmp_path)
    res = proj / U.OUT_DIR
    res.mkdir(parents=True)
    (res / "run_evidence_effect.log").write_text("usage_check start_utc: 2026-10-21T10:00:00Z\n(the Mac went to sleep)\n")
    (res / "answers_evidence_effect.jsonl").write_text("")
    out = run_mac(proj, env)
    assert out.returncode == 0, out.stdout + out.stderr
    kept = list(res.glob("attempt_*/run_evidence_effect.log"))
    assert len(kept) == 1 and "went to sleep" in kept[0].read_text()
    assert json.loads((res / "usage_check.json").read_text())["verdict"] == "PASS"


def test_mac_script_stops_on_a_release_that_differs(tmp_path):
    proj, ids, env = mac_layout(tmp_path)
    (tmp_path / "bin/shasum").write_text("#!/bin/sh\necho \"0000  $3\"\n")
    out = run_mac(proj, env)
    assert out.returncode == 1 and "(FIXED INPUTS)" in out.stderr and not (tmp_path / "calls.jsonl").exists()


# ---------------------------------------------------------------- the report's figure check

DOC = """# Fiorillo v0.5 on new trials
Study: ed-decision-model   Prepared: 21 October 2026

## Results

v0.5's log loss was 0.512 (0.41 to 0.55) on 521 prompts (H1; see `results/session11/claims.json`), under v0.5 and I-94.

| Input | Macro-F1 |
|---|---|
| Full | 0.700 |
"""


def figure_layout(root, sources):
    root = Path(root)
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / F.DOC).write_text(DOC, encoding="utf-8")
    (root / "results/session11").mkdir(parents=True, exist_ok=True)
    (root / "results/session11/claims.json").write_text(json.dumps(
        {"H1": {"estimate": 0.5121, "low": 0.43, "high": 0.5498}, "full": {"macro_f1": 0.69999}}))
    (root / F.SOURCES).write_text(json.dumps(sources))


def entry(where, printed, key, digits=3):
    return {"where": where, "printed": printed, "file": "results/session11/claims.json", "key": key, "digits": digits}


def test_figure_check_pass_mismatch_and_no_source(tmp_path):
    sources = {"entries": [entry("section:Results", "0.512", "H1.estimate"), entry("section:Results", "0.41", "H1.low", 2),
                           entry("section:Results", "0.55", "H1.high", 2), entry("section:Results", "0.700", "full.macro_f1")],
               "origins": [{"where": ["preamble"], "printed": "21 October 2026", "origin": "the day the report was written"}]}
    figure_layout(tmp_path, sources)
    rows, facts = F.check(tmp_path)
    status = {r[2]: r[3] for r in rows}
    assert status == {"21 October 2026": "NO SOURCE", "0.512": "PASS", "0.41": "MISMATCH", "0.55": "PASS",
                      "521": "NO SOURCE", "0.700": "PASS"}                  # H1, v0.5, I-94 and the path are not numbers
    by = {r[2]: r for r in rows}
    assert by["21 October 2026"][4] == "origin: the day the report was written" and by["521"][4] == ""
    assert by["0.41"][5] == 0.43
    passes, n = F.verdict(rows)
    assert not passes and n["MISMATCH"] == 1 and n["NO SOURCE without an origin"] == 1
    assert F.run(tmp_path) == 1


def test_figure_check_passes_with_no_mismatch_and_every_origin(tmp_path):
    sources = {"entries": [entry("section:Results", "0.512", "H1.estimate"), entry("section:Results", "0.43", "H1.low", 2),
                           entry("section:Results", "0.55", "H1.high", 2), entry("section:Results", "0.700", "full.macro_f1"),
                           entry("section:Results", "0.999", "full.macro_f1")],
               "origins": [{"where": ["preamble"], "printed": "21 October 2026", "origin": "the day the report was written"},
                           {"where": ["section:Results"], "printed": "521", "origin": "results/session11/new_trials/manifest.json"},
                           {"where": ["section:Results"], "printed": "0.41", "origin": "a made-up origin"}]}
    figure_layout(tmp_path, sources)
    rows, facts = F.check(tmp_path)
    passes, n = F.verdict(rows)
    assert passes and n["MISMATCH"] == 0 and n["PASS"] == 3 and n["NO SOURCE"] == 3
    assert ("section:Results", "0.43") in facts["unread"]                     # registered but not in the text
    assert F.run(tmp_path) == 0


def test_figure_check_reads_dates_derived_values_and_skips(tmp_path):
    root = tmp_path
    (root / "docs").mkdir()
    (root / F.DOC).write_text("## Data\n\nThe snapshot finished on 8 October 2026 at 22:00:24 UTC; 2 rows; 0.25 apart; "
                              "Qwen3-4B-Base in session 11, step 5, under CC BY 4.0, (7), with a 95 percent interval "
                              "(Table 2 and Figure 1), in October 2026.\n")
    (root / "results").mkdir()
    (root / "results/a.json").write_text(json.dumps({"t": "2026-10-08 22:00:24", "x": 0.75, "y": 0.5}))
    (root / "results/b.csv").write_text("id,kind\n1,a\n2,b\n3,a\n")
    (root / F.SOURCES).parent.mkdir(parents=True, exist_ok=True)
    (root / F.SOURCES).write_text(json.dumps({
        "entries": [{"where": "section:Data", "printed": "2", "derived": "rows of results/b.csv whose kind is a", "digits": 0},
                    {"where": "section:Data", "printed": "0.25", "derived": "results/a.json x minus results/a.json y",
                     "digits": 2}],
        "dates": [{"where": "section:Data", "printed": "8 October 2026", "file": "results/a.json", "key": "t", "format": "date"},
                  {"where": "section:Data", "printed": "22:00:24 UTC", "file": "results/a.json", "key": "t",
                   "format": "time_seconds"},
                  {"where": "section:Data", "printed": "October 2026", "file": "results/a.json", "key": "t",
                   "format": "month_year"}]}))
    rows, _ = F.check(root)
    assert [(r[2], r[3]) for r in rows] == [("8 October 2026", "PASS"), ("22:00:24 UTC", "PASS"), ("2", "PASS"),
                                            ("0.25", "PASS"), ("October 2026", "PASS")]


# ---------------------------------------------------------------- the pod script

def pod_env(base, detached=True):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(base), "LANG": "C.UTF-8", "EDDM_S11_ROOT": str(base)}
    if detached:
        env["EDDM_DETACHED"] = "1"
    return env


def drive(base, *args, detached=True, timeout=60):
    return subprocess.run(["bash", str(POD), *args], env=pod_env(base, detached), capture_output=True, text=True,
                          timeout=timeout)


@pytest.mark.parametrize("script", [POD, USAGE_SH])
def test_scripts_pass_bash_n(script):
    out = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr


@pytest.mark.parametrize("stage", AFTER_PREPARE)
def test_every_stage_after_prepare_refuses_without_osf_filed(tmp_path, stage):
    base = tmp_path / "eddm_s11"
    out = drive(base, stage)
    assert out.returncode == 5, out.stdout + out.stderr
    assert "osf_filed.txt is missing" in out.stdout and f"stage {stage} does not run" in out.stdout
    assert not (base / "stage_done" / f"{stage}.txt").exists() and not (base / "repo").exists()
    assert f"{stage}  stopped (exit status 5" in (base / "logs" / "console.log").read_text()


@pytest.mark.parametrize("text", ["link https://osf.io/made-up\n", "filed_utc 2026-10-12T14:00:00Z\n",
                                  "link\nfiled_utc\n", ""])
def test_osf_filed_needs_both_lines(tmp_path, text):
    base = tmp_path / "eddm_s11"
    base.mkdir()
    (base / "osf_filed.txt").write_text(text)
    out = drive(base, "new_trials")
    assert out.returncode == 5 and "needs the lines" in out.stdout, out.stdout + out.stderr


def test_with_osf_filed_a_stage_still_waits_for_prepare(tmp_path):
    base = tmp_path / "eddm_s11"
    base.mkdir()
    (base / "osf_filed.txt").write_text("link https://osf.io/made-up\nfiled_utc 2026-10-12T14:00:00Z\n")
    out = drive(base, "extractor")
    assert out.returncode == 1, out.stdout + out.stderr
    assert "the registration: https://osf.io/made-up, filed 2026-10-12T14:00:00Z" in out.stdout
    assert "prepare has not finished" in out.stdout


def test_a_stage_detaches_and_logs_its_refusal(tmp_path):
    base = tmp_path / "eddm_s11"
    out = drive(base, "ei_checks", detached=False)
    assert out.returncode == 0 and out.stdout.startswith("started ei_checks (process ")
    log, t0 = base / "logs" / "ei_checks.log", time.time()
    while "does not run" not in (log.read_text() if log.exists() else ""):
        assert time.time() - t0 < 30, "the detached stage wrote no refusal"
        time.sleep(0.2)
    assert "osf_filed.txt is missing" in log.read_text()


def test_one_stage_at_a_time(tmp_path):
    base = tmp_path / "eddm_s11"
    (base / "locks").mkdir(parents=True)
    with open(base / "locks" / "stage.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)                     # another stage holds the lock
        out = drive(base, "pubmedqa_title")
    assert out.returncode == 1 and "one stage runs at a time" in out.stdout, out.stdout + out.stderr


def test_unknown_stage_and_usage(tmp_path):
    out = drive(tmp_path / "eddm_s11", "all")
    assert out.returncode == 1 and "unknown stage all" in out.stdout and "Stages:" in out.stdout


STAND_IN_RELEASE = r'''"""A stand-in for predict_v0_5.py in a test of scripts/pod_session11.sh: the release's command line and output form."""
import argparse, json, os, sys
p = argparse.ArgumentParser()
for a in ("--records", "--release", "--base", "--device", "--out"):
    p.add_argument(a)
a = p.parse_args()
with open(os.environ["STUB_CALLS"], "a") as f:
    f.write(json.dumps({"records": a.records, "base": a.base, "device": a.device, "release": a.release}) + "\n")
recs = [json.loads(x) for x in open(a.records, encoding="utf-8") if x.strip()]
fail = os.environ.get("STUB_FAIL_ON")
if fail and any(r["id"] == fail for r in recs) and not os.path.exists(os.environ["STUB_FAILED_ONCE"]):
    open(os.environ["STUB_FAILED_ONCE"], "w").close()
    sys.exit("a made-up failure in the middle of a chunk")
opts = {"evidence_effect": ["significantly increased", "significantly decreased", "no significant difference"],
        "pubmedqa_answer": ["yes", "no", "maybe"]}
out = []
for r in recs:
    if "error" in r["id"]:
        out.append({"id": r["id"], "qid": r["qid"], "error": "the prompt alone does not fit 6,144 tokens"})
        continue
    o = opts[r["qid"]]
    out.append({"id": r["id"], "qid": r["qid"], "system": "stand-in", "probabilities": dict(zip(o, (0.5, 0.3, 0.2))),
                "answer": o[0], "passes": 1, "notes": []})
open(a.out, "w", encoding="utf-8").write("".join(json.dumps(x) + "\n" for x in out))
'''

STAND_IN_ORDER = r'''import json, sys
args = sys.argv[1:]
assert args[:2] == ["order", "likelihoods"] and "--base" in args and "--device" in args, args
open("results/session11/pod/order_likelihoods.json", "w").write(json.dumps({"made_up": True}) + "\n")
'''


class StandInPod:
    """scripts/pod_session11.sh run off the pod: a made-up repository under EDDM_S11_ROOT, a stand-in release and
    nvidia-smi, osf_filed.txt and prepare's marker written as Claude and prepare would write them."""

    def __init__(self, tmp_path):
        self.base = tmp_path / "eddm_s11"
        self.repo = self.base / "repo"
        self.data = self.repo / "data/processed/session11"
        rel = self.repo / "models/fiorillo_v0_5/release"
        rel.mkdir(parents=True)
        (rel / "predict_v0_5.py").write_text(STAND_IN_RELEASE)
        (self.repo / "src/eval").mkdir(parents=True)
        (self.repo / "src/eval/contamination_session11.py").write_text(STAND_IN_ORDER)
        self.bin = tmp_path / "bin"
        self.bin.mkdir()
        smi = self.bin / "nvidia-smi"
        smi.write_text('#!/bin/sh\ncase "$*" in *memory.used*) echo 0 ;; *name*) echo "Stand-in GPU" ;; *) echo stand-in ;; esac\n')
        smi.chmod(0o755)
        (self.base / "stage_done").mkdir(parents=True)
        (self.base / "stage_done" / "prepare.txt").write_text("2026-10-21T10:00:00Z\n")
        (self.base / "osf_filed.txt").write_text("link https://osf.io/made-up\nfiled_utc 2026-10-21T09:00:00Z\n")
        self.calls, self.failed_once = tmp_path / "calls.jsonl", tmp_path / "failed_once"
        self.env = dict(pod_env(self.base), PATH=f"{self.bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                        STUB_CALLS=str(self.calls), STUB_FAILED_ONCE=str(self.failed_once), EDDM_CHUNK="4")

    def records(self, rel, n, qid="evidence_effect", labels=False, errors=()):
        rows = []
        for k in range(n):
            r = {"id": f"{Path(rel).stem}-{k:03d}" + ("-error" if k in errors else ""), "qid": qid,
                 "state": {"article": f"a{LINE_SEPARATOR}b{NEXT_LINE}c"}}
            if labels:
                r["label"] = k % 3
            rows.append(r)
        return write_jsonl_c(self.data / rel, rows)

    def drive(self, stage, **env):
        return subprocess.run(["bash", str(POD), stage], env=dict(self.env, **env), capture_output=True, text=True,
                              timeout=120)

    def calls_made(self):
        return [json.loads(x) for x in self.calls.read_text().split("\n") if x.strip()] if self.calls.exists() else []


def test_new_trials_off_the_pod_in_chunks_resuming_after_a_stop(tmp_path):
    pod = StandInPod(tmp_path)
    pod.records("new_trials_full.jsonl", 10, errors=(7,))
    for name in ("new_trials_title.jsonl", "new_trials_none.jsonl", "new_trials_abstract.jsonl", "abstract_arm.jsonl"):
        pod.records(name, 3)
    out = pod.drive("new_trials", STUB_FAIL_ON="new_trials_full-005")       # chunk 2 of 3 stops part way
    assert out.returncode == 1 and "the release stopped on chunk 0002" in out.stdout, out.stdout + out.stderr
    assert not (pod.base / "stage_done" / "new_trials.txt").exists()
    first = pod.calls_made()
    assert len(first) == 2 and all(c["device"] == "cuda" and c["base"] == str(pod.base / "hf/qwen3_4b_base") for c in first)
    out = pod.drive("new_trials", STUB_FAIL_ON="new_trials_full-005")       # run again: chunk 1 is not run again
    assert out.returncode == 0, out.stdout + out.stderr
    again = pod.calls_made()[2:]
    assert [Path(c["records"]).name for c in again[:2]] == ["records_0002.jsonl", "records_0003.jsonl"]
    res = pod.repo / "results/session11"
    csv_text = (res / "predictions/s9_ei_wavg_full_evidence_effect_newtrials.csv").read_text().split("\n")
    assert csv_text[0] == "id,label,p0,p1,p2" and len([x for x in csv_text[1:] if x]) == 9     # the error has no row
    assert csv_text[1] == "new_trials_full-000,-1,0.5,0.3,0.2"
    answers = (res / "pod/answers/s9_ei_wavg_full_evidence_effect_newtrials.jsonl").read_text().split("\n")
    assert len([x for x in answers if x]) == 10
    for name in ("full", "title", "none", "abstract", "abstractarm"):
        assert (res / f"predictions/s9_ei_wavg_{name}_evidence_effect_newtrials.csv").exists()
    timing = json.loads((res / "pod/new_trials_timing.json").read_text())
    full = timing["runs"]["s9_ei_wavg_full_evidence_effect_newtrials"]
    assert full["records"] == 10 and full["split"]["chunks"] == 3 and full["conversion"]["answered_with_an_error"] == 1
    assert [c["exit_status"] for c in full["chunk_runs"]] == [0, 1, 0, 0] and len(timing["attempts_utc"]) == 2
    assert timing["gpu"] == "Stand-in GPU" and (pod.base / "stage_done/new_trials.txt").exists()
    console = (pod.base / "logs/console.log").read_text()
    assert "new_trials  stopped (exit status 1" in console and console.rstrip().endswith("new_trials  finished")


def test_checks_order_and_package_off_the_pod(tmp_path):
    pod = StandInPod(tmp_path)
    for name in ("reversal", "pmcid", "doi", "abstract", "lower", "noparen"):
        pod.records(f"checks/{name}/evidence_effect_test.jsonl", 2, labels=True)
    for name in ("deletion", "deletioncontrol"):
        pod.records(f"checks/{name}/evidence_effect_validation.jsonl", 2, labels=True)
    pod.records("checks/question/pubmedqa_answer_test.jsonl", 5, qid="pubmedqa_answer", labels=True)
    for stage in ("ei_checks", "pubmedqa_title", "base_order"):
        out = pod.drive(stage)
        assert out.returncode == 0, stage + out.stdout + out.stderr
    res = pod.repo / "results/session11"
    assert (res / "predictions/s9_ei_wavg_deletioncontrol_evidence_effect_validation.csv").read_text().split("\n")[2] \
        == "evidence_effect_validation-001,1,0.5,0.3,0.2"
    assert (res / "predictions/s7_b3_question_pubmedqa_answer_test.csv").read_text().split("\n")[1] \
        == "pubmedqa_answer_test-000,0,0.5,0.3,0.2"
    assert json.loads((res / "pod/order_likelihoods.json").read_text()) == {"made_up": True}
    assert [s["name"] for s in json.loads((res / "pod/base_order_timing.json").read_text())["steps"]] == ["likelihoods"]
    (pod.base / "logs/ei_checks.log").write_text("a made-up stage log (a detached stage writes its own)\n")
    out = pod.drive("package")
    assert out.returncode == 0 and "PACKAGE CHECK PASSED" in out.stdout, out.stdout + out.stderr
    assert "PARTIAL PACKAGE: these stages have not finished: new_trials, extractor" in out.stdout
    import zipfile
    sums = (pod.base / "outputs/SHA256SUMS.txt").read_text().split()
    assert sums[2] == "session11_pod_results.zip"
    with zipfile.ZipFile(pod.base / "outputs/session11_pod_results.zip") as z:
        names = set(z.namelist())
        manifest = json.loads(z.read("results/session11/pod/package_manifest.json"))
    assert "results/session11/pod/logs/ei_checks.log" in names and "results/session11/pod/console.log" in names
    assert "results/session11/pod/package_timing.json" in names
    assert set(manifest["files"]) | {"results/session11/pod/package_manifest.json"} == names


STAND_IN_EXTRACTOR = r'''import json, sys
from pathlib import Path
args = sys.argv[1:]
pod = Path("results/session11/pod")
assert args[:3] == ["extract", "--part", args[2]] and args[args.index("--model") + 1].endswith("hf/qwen3_4b_instruct_2507")
if args[2] == "generate":
    assert args[args.index("--device") + 1] == "cuda"
    recs = [{"id": f"ex11-PMC{k}-1", "qid": "evidence_effect", "group": {"pmcid": f"PMC{k}", "k": 1},
             "state": {"intervention": "A", "comparator": "B", "outcome": "C", "article": "whole"}} for k in (1, 2, 3)]
    (pod / "extracted_prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (pod / "extractor_outputs.jsonl").write_text("")
else:
    chunks = Path(args[args.index("--release-chunks") + 1])
    n = sum(1 for x in chunks.read_text().split("\n") if x.strip())
    (pod / "extracted_timing.json").write_text(json.dumps({"chunks_read": n}) + "\n")
'''


def test_extractor_stage_off_the_pod(tmp_path):
    pod = StandInPod(tmp_path)
    (pod.repo / "src/eval/extractor_session11.py").write_text(STAND_IN_EXTRACTOR)
    out = pod.drive("extractor")
    assert out.returncode == 0, out.stdout + out.stderr
    res = pod.repo / "results/session11"
    assert (res / "predictions/s9_ei_wavg_extracted_evidence_effect_test.csv").read_text().split("\n")[1:4] == [
        "ex11-PMC1-1,-1,0.5,0.3,0.2", "ex11-PMC2-1,-1,0.5,0.3,0.2", "ex11-PMC3-1,-1,0.5,0.3,0.2"]
    assert json.loads((res / "pod/extracted_timing.json").read_text()) == {"chunks_read": 1}
    timing = json.loads((res / "pod/extractor_timing.json").read_text())
    assert [s["name"] for s in timing["steps"]] == ["extract", "timing"]
    assert list(timing["runs"]) == ["s9_ei_wavg_extracted_evidence_effect_test"]


def test_upload_list_names_what_the_pod_reads(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/pod_session11.sh").write_text(POD.read_text())
    files = ["src/eval/extractor_session11.py", "src/tasks/evidence_inference.py", "src/tests/test_x.py",
             "src/eval/__pycache__/x.cpython-310.pyc", "models/fiorillo_v0_5/release/predict_v0_5.py",
             "models/fiorillo_v0_5/release/evidence_effect/calibration.json", "results/fiorillo_v0_5/fixed_versions.json",
             "results/session11/new_trials/manifest.json", "data/processed/session11/new_trials_full.jsonl",
             "data/processed/session11/new_trials_title.jsonl", "data/processed/session11/new_trials_none.jsonl",
             "data/processed/session11/new_trials_abstract.jsonl", "data/processed/session11/abstract_arm.jsonl",
             "data/processed/session11/checks/manifest.json", "data/processed/session11/checks/doi/evidence_effect_test.jsonl",
             "data/processed/session11/order/shards.json", "data/processed/session11/extractor/articles.jsonl",
             "data/processed/session11/extractor/whole_articles.jsonl", "data/processed/session11/ctgov_snapshot.json.gz",
             "results/session11/blinded_sample/sample.csv"]
    for f in files:
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        (repo / f).write_text("x")
    (repo / "models/fiorillo_v0_5/release/SHA256SUMS.txt").write_text(
        "0" * 64 + "  predict_v0_5.py\n" + "1" * 64 + "  evidence_effect/calibration.json\n")
    out = subprocess.run(["bash", str(repo / "scripts/pod_session11.sh"), "upload_list"], capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 0, out.stderr
    listed = out.stdout.split()
    assert len(listed) == len(set(listed)) and "scripts/pod_session11.sh" in listed
    for f in files:
        wanted = not (f.startswith(("src/tests/", "results/session11/blinded_sample/")) or "__pycache__" in f
                      or f.endswith("ctgov_snapshot.json.gz"))
        assert (f in listed) is wanted, f
    assert "models/fiorillo_v0_5/release/SHA256SUMS.txt" in listed
    (repo / "data/processed/session11/order/shards.json").rename(repo / "data/processed/session11/order/moved.json")
    out = subprocess.run(["bash", str(repo / "scripts/pod_session11.sh"), "upload_list"], capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 1 and "data/processed/session11/order/shards.json does not exist here" in out.stderr


def test_convert_writes_the_prediction_csv(tmp_path):
    recs = write_jsonl_c(tmp_path / "records.jsonl", [
        {"id": "ct11-NCT1-1-1", "qid": "evidence_effect", "state": {"intervention": "A", "comparator": "B", "outcome": "C",
                                                                   "article": "x\u2028y"}},
        {"id": "evidence-5", "qid": "evidence_effect", "label": 1, "state": {}},
        {"id": "evidence-6", "qid": "evidence_effect", "label": 2, "state": {}}])
    answers = write_jsonl_c(tmp_path / "answers.jsonl", [
        {"id": "ct11-NCT1-1-1", "qid": "evidence_effect", "system": "s9_ei_wavg", "answer": "no significant difference",
         "probabilities": {"no significant difference": 0.5, "significantly decreased": 0.3, "significantly increased": 0.2}},
        {"id": "evidence-5", "qid": "evidence_effect", "error": "the prompt alone does not fit 6,144 tokens"},
        {"id": "evidence-6", "qid": "evidence_effect", "system": "s9_ei_wavg", "answer": "no significant difference",
         "probabilities": {"significantly increased": 0.123456789123, "significantly decreased": 0.2, "no significant difference": 0.676543210877}}])
    out = subprocess.run(["bash", str(POD), "convert", str(recs), str(answers), str(tmp_path / "p.csv"), str(tmp_path / "s.json")],
                         capture_output=True, text=True, timeout=60, env=pod_env(tmp_path / "eddm_s11"))
    assert out.returncode == 0, out.stdout + out.stderr
    assert (tmp_path / "p.csv").read_text() == ("id,label,p0,p1,p2\nct11-NCT1-1-1,-1,0.2,0.3,0.5\n"
                                               "evidence-6,2,0.123456789,0.2,0.676543211\n")    # "%.9g", the options' order
    s = json.loads((tmp_path / "s.json").read_text())
    assert s["rows"] == 2 and s["answered_with_an_error"] == 1 and s["errors"][0]["id"] == "evidence-5"
    pqa = write_jsonl_c(tmp_path / "pqa.jsonl", [{"id": "pubmedqa-1", "qid": "pubmedqa_answer", "label": 2, "state": {}}])
    pqa_ans = write_jsonl_c(tmp_path / "pqa_answers.jsonl", [{"id": "pubmedqa-1", "qid": "pubmedqa_answer",
                                                            "probabilities": {"yes": 0.1, "no": 0.2, "maybe": 0.7}}])
    out = subprocess.run(["bash", str(POD), "convert", str(pqa), str(pqa_ans), str(tmp_path / "q.csv")],
                         capture_output=True, text=True, timeout=60, env=pod_env(tmp_path / "eddm_s11"))
    assert out.returncode == 0 and (tmp_path / "q.csv").read_text() == "id,label,p0,p1,p2\npubmedqa-1,2,0.1,0.2,0.7\n"
    short = write_jsonl_c(tmp_path / "short.jsonl", [{"id": "ct11-NCT1-1-1", "qid": "evidence_effect"}])
    out = subprocess.run(["bash", str(POD), "convert", str(recs), str(short), str(tmp_path / "r.csv")],
                         capture_output=True, text=True, timeout=60, env=pod_env(tmp_path / "eddm_s11"))
    assert out.returncode != 0 and "without an answer" in out.stderr and not (tmp_path / "r.csv").exists()
