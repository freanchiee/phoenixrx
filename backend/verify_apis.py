"""
Prove the evidence tools hit live APIs. Run this before any demo.

    python verify_apis.py

Needs no GPU, no API key and no model: it calls Europe PMC, ClinicalTrials.gov,
Open Targets and ChEMBL directly and prints identifiers you can open in a
browser. If this passes, the dossier's citations are real records.
"""

from __future__ import annotations

import sys

from evidence import query_opentargets_chembl, search_clinical_trials, search_europe_pmc, trial_whitespace

failures: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        failures.append(name)


def main() -> int:
    lit = search_europe_pmc('"lenalidomide" AND "multiple myeloma" AND cereblon', limit=5)
    pmids = [r["pmid"] for r in lit.get("results", []) if r.get("pmid")]
    check("Europe PMC", bool(pmids), f"{lit.get('hit_count', 0)} hits; PMIDs {pmids}")
    for r in lit.get("results", [])[:3]:
        print(f"        https://pubmed.ncbi.nlm.nih.gov/{r['pmid']}/  {(r['title'] or '')[:70]}")

    ct = search_clinical_trials("lenalidomide", "multiple myeloma", limit=5)
    ncts = [s["nct_id"] for s in ct.get("studies", [])]
    check("ClinicalTrials.gov", bool(ncts), f"{ct.get('total_count', 0)} studies; {ncts}")
    for s in ct.get("studies", [])[:3]:
        print(f"        https://clinicaltrials.gov/study/{s['nct_id']}  {s['status']} {s['phases']}")

    ot = query_opentargets_chembl("thalidomide")
    chembl_id = (ot.get("chembl") or {}).get("chembl_id")
    check("ChEMBL", bool(chembl_id), f"resolved {chembl_id}")
    otd = ot.get("open_targets") or {}
    check(
        "Open Targets",
        bool(otd.get("name") or otd.get("chembl_id")),
        f"{otd.get('name')} · stage={otd.get('max_clinical_stage')} · "
        f"withdrawn={otd.get('has_been_withdrawn')} · "
        f"warning_types={otd.get('warning_types')} · "
        f"{len(otd.get('mechanisms_of_action', []))} mechanisms"
        + (f" · DEGRADED {otd['partial_failures']}" if otd.get("partial_failures") else "")
        + (f" · ERROR {otd['error']}" if otd.get("error") else ""),
    )
    warnings = [w.get("warning_class") for w in (ot.get("chembl") or {}).get("drug_warnings", [])]
    if warnings:
        print(f"        regulatory warnings on record: {warnings[:5]}")

    ws = trial_whitespace("ripasudil", "idiopathic pulmonary fibrosis")
    check(
        "Whitespace check",
        ws.get("verdict") != "UNKNOWN_API_ERROR",
        f"{ws.get('verdict')} — {ws.get('trials_for_pair')} trials for the pair, "
        f"{ws.get('trials_for_drug_any_indication')} for the drug overall",
    )

    print()
    if failures:
        print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
        return 1
    print("All four evidence APIs answered with real records.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
