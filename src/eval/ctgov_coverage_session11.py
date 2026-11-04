"""Count the trials session 11's new-trials test (I-94) could use, for its plan (the roadmap after session 10: "open
full-text coverage counted" before session 11's plan is written).

Counts only what is present: no label, effect direction or p-value is computed or read. The p-value and interval fields
of the posted analyses are tested for presence and nothing else.

Pool: ClinicalTrials.gov studies that are interventional and randomized, with results first posted on or after
29 April 2025, the day after Qwen3-4B-Base's repository was created on Hugging Face (28 April 2025; rule 2 of the
roadmap after session 10). Linked articles: the study record's references of type RESULT or DERIVED with a PMID; an
article counts when PubMed's sort date is on or after 29 April 2025, its publication types include no protocol, and
PubMed gives it a PMC ID. Open access and license: Europe PMC's search (isOpenAccess, license) for each PMC ID.

Run from the cloud workspace (it needs ClinicalTrials.gov's API v2, NCBI's E-utilities and Europe PMC's REST API):
    python3 ctgov_coverage_session11.py OUT.json
Raw downloads are kept beside OUT.json as ctgov_raw.json, pubmed_raw.json and europepmc_raw.json; they are public data
and are not committed.
"""
import collections
import datetime
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request

CUTOFF_CTGOV = "2025-04-29"
CUTOFF_PUBMED = "2025/04/29"
UA = {"User-Agent": "fiorillo-session11-planning/1.0"}
CTGOV_FILTER = (f"AREA[ResultsFirstPostDate]RANGE[{CUTOFF_CTGOV},MAX] AND AREA[DesignAllocation]RANDOMIZED "
                "AND AREA[StudyType]INTERVENTIONAL")
CTGOV_FIELDS = ("NCTId,ResultsFirstPostDate,ReferencePMID,ReferenceType,OutcomeMeasureType,OutcomeAnalysisPValue,"
                "OutcomeAnalysisCILowerLimit,OutcomeAnalysisNonInferiorityType,OutcomeAnalysisGroupId")
SUPERIORITY_OR_OTHER = {"SUPERIORITY", "OTHER", "SUPERIORITY_OR_OTHER", "SUPERIORITY_OR_OTHER_LEGACY", None}


def fetch(url, data=None, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=UA), timeout=120) as r:
                return json.load(r)
        except Exception as e:  # rate limits and timeouts: wait and retry
            print(f"retry {i + 1} after {e}", file=sys.stderr)
            time.sleep(3 * (i + 1))
    raise SystemExit(f"failed: {url[:120]}")


def main(out_path):
    out = pathlib.Path(out_path)
    started = datetime.datetime.now(datetime.timezone.utc)

    # 1. ClinicalTrials.gov
    studies, token = [], None
    while True:
        q = {"filter.advanced": CTGOV_FILTER, "pageSize": "1000", "fields": CTGOV_FIELDS}
        if token:
            q["pageToken"] = token
        d = fetch("https://clinicaltrials.gov/api/v2/studies?" + urllib.parse.urlencode(q))
        studies += d.get("studies", [])
        token = d.get("nextPageToken")
        if not token:
            break
    (out.parent / "ctgov_raw.json").write_text(json.dumps(studies))
    ctgov_done = datetime.datetime.now(datetime.timezone.utc)

    # 2. PubMed summaries of the linked articles
    refs = {}
    for s in studies:
        ps = s.get("protocolSection", {})
        nct = ps["identificationModule"]["nctId"]
        refs[nct] = [r["pmid"] for r in ps.get("referencesModule", {}).get("references", []) or []
                     if r.get("pmid") and r.get("type") in ("RESULT", "DERIVED")]
    pmids = sorted({p for v in refs.values() for p in v})
    pubmed = {}
    for i in range(0, len(pmids), 200):
        data = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(pmids[i:i + 200]), "retmode": "json",
                                       "tool": "fiorillo-session11-planning"}).encode()
        res = fetch("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi", data=data).get("result", {})
        for u in res.get("uids", []):
            x = res[u]
            pubmed[u] = {"sortpubdate": x.get("sortpubdate"), "pubtype": x.get("pubtype", []),
                         "pmc": next((a["value"] for a in x.get("articleids", []) if a.get("idtype") == "pmc"), None)}
        time.sleep(0.5)
    (out.parent / "pubmed_raw.json").write_text(json.dumps(pubmed))

    def usable(pmid):
        x = pubmed.get(pmid)
        return bool(x and (x.get("sortpubdate") or "")[:10] >= CUTOFF_PUBMED
                    and not any("Protocol" in t for t in x["pubtype"]) and x["pmc"])

    # 3. Per trial: posted analyses and usable articles
    c = collections.Counter()
    analysis_type = collections.Counter()
    trial_pmc, analyses_of = {}, {}
    for s in studies:
        ps, rs = s.get("protocolSection", {}), s.get("resultsSection", {})
        nct = ps["identificationModule"]["nctId"]
        an = [(om.get("type"), a) for om in rs.get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
              for a in (om.get("analyses") or []) if a.get("pValue") or a.get("ciLowerLimit")]
        for _, a in an:
            analysis_type[str(a.get("nonInferiorityType"))] += 1
        c["studies"] += 1
        c["studies_with_posted_analysis"] += bool(an)
        c["studies_with_primary_posted_analysis"] += any(t == "PRIMARY" for t, _ in an)
        c["posted_analyses"] += len(an)
        c["studies_with_result_or_derived_pmid"] += bool(refs[nct])
        good = sorted({pubmed[p]["pmc"] for p in refs[nct] if usable(p)})
        if good:
            c["studies_with_post_cutoff_pmc_article"] += 1
            if an:
                c["studies_with_post_cutoff_pmc_article_and_posted_analysis"] += 1
                trial_pmc[nct], analyses_of[nct] = good, an

    # 4. Europe PMC: open access and license of those articles
    pmcids = sorted({p for v in trial_pmc.values() for p in v})
    epmc = {}
    for i in range(0, len(pmcids), 50):
        q = " OR ".join(f"PMCID:{x}" for x in pmcids[i:i + 50])
        d = fetch("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
            {"query": q, "format": "json", "resultType": "core", "pageSize": "100"}))
        for x in d.get("resultList", {}).get("result", []):
            if x.get("pmcid"):
                epmc[x["pmcid"]] = {"oa": x.get("isOpenAccess"), "license": (x.get("license") or "").lower() or None}
        time.sleep(0.5)
    (out.parent / "europepmc_raw.json").write_text(json.dumps(epmc))

    def lic_class(pmcid):
        v = epmc.get(pmcid)
        if not v:
            return "not_found_in_europe_pmc"
        if v["oa"] != "Y":
            return "in_pmc_not_open_access"
        return "cc_by_or_cc0" if v["license"] in ("cc by", "cc0") else "other_open_access"

    order = ["cc_by_or_cc0", "other_open_access", "in_pmc_not_open_access", "not_found_in_europe_pmc"]
    trials_by_class = collections.Counter()
    analyses_by_class = collections.defaultdict(collections.Counter)
    for nct, ps in trial_pmc.items():
        best = order[min(order.index(lic_class(p)) for p in ps)]
        trials_by_class[best] += 1
        for t, a in analyses_of[nct]:
            two = len(a.get("groupIds") or []) == 2
            kind = "superiority_or_other" if a.get("nonInferiorityType") in SUPERIORITY_OR_OTHER else "noninferiority_or_equivalence"
            analyses_by_class[best][f"{'two_group' if two else 'more_groups'}|{kind}|{t}"] += 1
    two_group_sup = {k: sum(n for key, n in v.items() if key.startswith("two_group|superiority_or_other"))
                     for k, v in analyses_by_class.items()}

    summary = {
        "purpose": "session 11 planning: coverage of I-94's pool; counts only, no labels, directions or p-values read",
        "started_utc": started.strftime("%Y-%m-%d %H:%M:%S"),
        "ctgov_fetched_utc": ctgov_done.strftime("%Y-%m-%d %H:%M:%S"),
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "ctgov_filter": CTGOV_FILTER,
        "article_rule": f"reference type RESULT or DERIVED with a PMID; PubMed sortpubdate >= {CUTOFF_PUBMED}; no "
                        "protocol publication type; a PMC ID in PubMed; open access and license from Europe PMC",
        "counts": dict(c),
        "posted_analyses_by_type": dict(analysis_type),
        "distinct_linked_pmids": len(pmids),
        "pmcids_checked_in_europe_pmc": len(pmcids),
        "pmcids_found_in_europe_pmc": len(epmc),
        "trials_by_best_article_license": dict(trials_by_class),
        "posted_analyses_by_best_article_license": {k: dict(v) for k, v in analyses_by_class.items()},
        "two_group_superiority_or_other_analyses_by_best_article_license": two_group_sup,
    }
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["counts"], indent=1))
    print("trials by license:", dict(trials_by_class))
    print("two-group superiority or other analyses:", two_group_sup)


if __name__ == "__main__":
    main(sys.argv[1])
