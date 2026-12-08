"""
Deterministic evidence tools for the PhoenixRx agent.

Every function here talks to a real public biomedical API and returns only
fields the API actually sent, each stamped with a resolvable identifier
(PMID / DOI / PMCID / NCT ID / ChEMBL ID). Nothing is inferred and nothing is
filled in when an API returns no rows -- the caller sees an empty list and must
say so.

APIs used
    Europe PMC REST      https://www.ebi.ac.uk/europepmc/webservices/rest/search
    ClinicalTrials.gov   https://clinicaltrials.gov/api/v2/studies
    Open Targets GraphQL https://api.platform.opentargets.org/api/v4/graphql
    ChEMBL REST          https://www.ebi.ac.uk/chembl/api/data
"""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

log = logging.getLogger("phoenixrx.evidence")

EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
CTGOV = "https://clinicaltrials.gov/api/v2/studies"
OPENTARGETS = "https://api.platform.opentargets.org/api/v4/graphql"
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"

TIMEOUT = httpx.Timeout(45.0, connect=15.0)
HEADERS = {"User-Agent": "PhoenixRx/1.0 (research triage prototype)", "Accept": "application/json"}

# Terms that make an abstract worth flagging as a safety / failure signal.
RISK_TERMS = [
    "adverse event", "adverse events", "toxicity", "toxic", "hepatotoxicity",
    "cardiotoxicity", "nephrotoxicity", "neurotoxicity", "myelosuppression",
    "serious adverse", "black box", "boxed warning", "withdrawn", "withdrawal",
    "contraindicated", "mortality", "death", "teratogen", "teratogenicity",
    "QT prolongation", "discontinued", "terminated", "failed to meet",
    "no significant difference", "did not improve", "lack of efficacy",
]

MECHANISM_TERMS = [
    "mechanism", "inhibitor", "agonist", "antagonist", "inhibition",
    "activation", "downstream", "signalling", "signaling", "pathway",
    "binds", "target", "upregulat", "downregulat", "knockdown",
]


def _client() -> httpx.Client:
    return httpx.Client(timeout=TIMEOUT, headers=HEADERS, follow_redirects=True)


def _matched_terms(text: str, terms: list[str]) -> list[str]:
    low = (text or "").lower()
    return sorted({t for t in terms if t.lower() in low})


# --------------------------------------------------------------------------- #
# 1. Europe PMC
# --------------------------------------------------------------------------- #
def search_europe_pmc(query: str, limit: int = 8) -> dict[str, Any]:
    """Search Europe PMC (covers PubMed/MEDLINE + PMC) and return real records."""
    params = {
        "query": query,
        "format": "json",
        "pageSize": str(max(1, min(limit, 25))),
        "resultType": "core",
        "sort": "CITED desc",
    }
    try:
        with _client() as c:
            r = c.get(EUROPE_PMC, params=params)
            r.raise_for_status()
            data = r.json()
    except Exception as exc:
        log.warning("europe_pmc failed: %s", exc)
        return {"tool": "search_europe_pmc", "query": query, "error": f"{type(exc).__name__}: {exc}",
                "hit_count": 0, "results": []}

    body = data.get("resultList", {}).get("result", []) or []
    out = []
    for rec in body:
        abstract = rec.get("abstractText") or ""
        clean = re.sub(r"<[^>]+>", "", abstract)
        out.append(
            {
                "pmid": rec.get("pmid"),
                "pmcid": rec.get("pmcid"),
                "doi": rec.get("doi"),
                "title": rec.get("title"),
                "journal": (rec.get("journalInfo") or {}).get("journal", {}).get("title"),
                "year": rec.get("pubYear"),
                "citations": rec.get("citedByCount"),
                "is_open_access": rec.get("isOpenAccess") == "Y",
                "publication_types": rec.get("pubTypeList", {}).get("pubType", []),
                "abstract_excerpt": clean[:900] or None,
                "risk_terms_found": _matched_terms(f"{rec.get('title','')} {clean}", RISK_TERMS),
                "mechanism_terms_found": _matched_terms(f"{rec.get('title','')} {clean}", MECHANISM_TERMS),
                "url": (
                    f"https://europepmc.org/article/MED/{rec.get('pmid')}"
                    if rec.get("pmid")
                    else (f"https://doi.org/{rec.get('doi')}" if rec.get("doi") else None)
                ),
            }
        )
    return {
        "tool": "search_europe_pmc",
        "query": query,
        "hit_count": data.get("hitCount", 0),
        "returned": len(out),
        "results": out,
    }


# --------------------------------------------------------------------------- #
# 2. ClinicalTrials.gov v2
# --------------------------------------------------------------------------- #
def search_clinical_trials(intervention: str, condition: str = "", limit: int = 15) -> dict[str, Any]:
    """Query ClinicalTrials.gov v2 for phase, status, termination reasons, NCT IDs."""
    params: dict[str, str] = {
        "query.intr": intervention,
        "pageSize": str(max(1, min(limit, 50))),
        "fields": ",".join(
            [
                "protocolSection.identificationModule.nctId",
                "protocolSection.identificationModule.briefTitle",
                "protocolSection.statusModule.overallStatus",
                "protocolSection.statusModule.whyStopped",
                "protocolSection.statusModule.startDateStruct",
                "protocolSection.statusModule.primaryCompletionDateStruct",
                "protocolSection.designModule.phases",
                "protocolSection.designModule.enrollmentInfo",
                "protocolSection.conditionsModule.conditions",
                "protocolSection.armsInterventionsModule.interventions",
                "protocolSection.sponsorCollaboratorsModule.leadSponsor",
            ]
        ),
    }
    if condition:
        params["query.cond"] = condition
    try:
        with _client() as c:
            r = c.get(CTGOV, params=params)
            r.raise_for_status()
            data = r.json()
    except Exception as exc:
        log.warning("clinicaltrials failed: %s", exc)
        return {"tool": "search_clinical_trials", "intervention": intervention, "condition": condition,
                "error": f"{type(exc).__name__}: {exc}", "total_count": 0, "studies": []}

    studies = []
    for s in data.get("studies", []) or []:
        p = s.get("protocolSection", {})
        ident = p.get("identificationModule", {})
        status = p.get("statusModule", {})
        design = p.get("designModule", {})
        nct = ident.get("nctId")
        studies.append(
            {
                "nct_id": nct,
                "title": ident.get("briefTitle"),
                "status": status.get("overallStatus"),
                "why_stopped": status.get("whyStopped"),
                "phases": design.get("phases", []),
                "enrollment": (design.get("enrollmentInfo") or {}).get("count"),
                "start_date": (status.get("startDateStruct") or {}).get("date"),
                "primary_completion": (status.get("primaryCompletionDateStruct") or {}).get("date"),
                "conditions": p.get("conditionsModule", {}).get("conditions", []),
                "interventions": [
                    {"type": i.get("type"), "name": i.get("name")}
                    for i in (p.get("armsInterventionsModule", {}).get("interventions") or [])
                ],
                "lead_sponsor": (p.get("sponsorCollaboratorsModule", {}).get("leadSponsor") or {}).get("name"),
                "url": f"https://clinicaltrials.gov/study/{nct}" if nct else None,
            }
        )

    terminated = [s for s in studies if s["status"] in {"TERMINATED", "WITHDRAWN", "SUSPENDED"}]
    phases = sorted({ph for s in studies for ph in s["phases"]})
    return {
        "tool": "search_clinical_trials",
        "intervention": intervention,
        "condition": condition or None,
        "total_count": data.get("totalCount", len(studies)),
        "returned": len(studies),
        "phases_seen": phases,
        "terminated_or_withdrawn": [
            {"nct_id": s["nct_id"], "status": s["status"], "why_stopped": s["why_stopped"]}
            for s in terminated
        ],
        "studies": studies,
    }


def trial_whitespace(intervention: str, condition: str) -> dict[str, Any]:
    """Is this compound-indication pair already in the clinic? Two real queries."""
    with_cond = search_clinical_trials(intervention, condition, limit=25)
    drug_only = search_clinical_trials(intervention, "", limit=25)
    n_pair = with_cond.get("total_count", 0)
    if with_cond.get("error") or drug_only.get("error"):
        verdict = "UNKNOWN_API_ERROR"
    elif n_pair == 0:
        verdict = "OPEN_WHITESPACE"
    elif n_pair <= 2:
        verdict = "SPARSE_PRIOR_ART"
    else:
        verdict = "CROWDED"
    return {
        "tool": "trial_whitespace",
        "intervention": intervention,
        "condition": condition,
        "trials_for_pair": n_pair,
        "trials_for_drug_any_indication": drug_only.get("total_count", 0),
        "verdict": verdict,
        "pair_nct_ids": [s["nct_id"] for s in with_cond.get("studies", [])][:10],
        "drug_phases_seen": drug_only.get("phases_seen", []),
        "terminated_or_withdrawn": drug_only.get("terminated_or_withdrawn", []),
    }


# --------------------------------------------------------------------------- #
# 3. Open Targets + ChEMBL
# --------------------------------------------------------------------------- #
_OT_DRUG_QUERY = """
query DrugInfo($q: String!) {
  search(queryString: $q, entityNames: ["drug"], page: {index: 0, size: 1}) {
    hits { id name entity }
  }
}
"""

_OT_DRUG_DETAIL = """
query Drug($id: String!) {
  drug(chemblId: $id) {
    id
    name
    tradeNames
    synonyms
    drugType
    maximumClinicalTrialPhase
    isApproved
    hasBeenWithdrawn
    blackBoxWarning
    description
    mechanismsOfAction {
      rows { mechanismOfAction actionType targetName
             targets { id approvedSymbol }
             references { source ids urls } }
    }
    indications { count rows { maxPhaseForIndication disease { id name } } }
    adverseEvents { count rows { name count logLR } }
  }
}
"""

_OT_TARGET_QUERY = """
query Target($q: String!) {
  search(queryString: $q, entityNames: ["target"], page: {index: 0, size: 1}) {
    hits { id name }
  }
}
"""


def _graphql(query: str, variables: dict[str, Any]) -> dict[str, Any]:
    with _client() as c:
        r = c.post(OPENTARGETS, json={"query": query, "variables": variables})
        r.raise_for_status()
        payload = r.json()
    if payload.get("errors"):
        raise RuntimeError(str(payload["errors"])[:400])
    return payload.get("data") or {}


def _chembl_lookup(name_or_id: str) -> dict[str, Any]:
    """Resolve a compound in ChEMBL and pull mechanism + drug warnings."""
    out: dict[str, Any] = {"chembl_id": None, "pref_name": None, "max_phase": None,
                           "mechanisms": [], "drug_warnings": [], "molecule_properties": {},
                           "smiles": None, "first_approval": None}
    try:
        with _client() as c:
            if re.fullmatch(r"CHEMBL\d+", name_or_id.strip(), re.I):
                r = c.get(f"{CHEMBL}/molecule/{name_or_id.strip().upper()}.json")
                r.raise_for_status()
                mols = [r.json()]
            else:
                r = c.get(f"{CHEMBL}/molecule/search.json",
                          params={"q": name_or_id, "limit": "1"})
                r.raise_for_status()
                mols = r.json().get("molecules", []) or []
            if not mols:
                out["note"] = "No ChEMBL molecule matched this query."
                return out
            mol = mols[0]
            cid = mol.get("molecule_chembl_id")
            struct = mol.get("molecule_structures") or {}
            out.update(
                {
                    "chembl_id": cid,
                    "pref_name": mol.get("pref_name"),
                    "max_phase": mol.get("max_phase"),
                    "first_approval": mol.get("first_approval"),
                    "withdrawn_flag": mol.get("withdrawn_flag"),
                    "oral": mol.get("oral"),
                    "parenteral": mol.get("parenteral"),
                    "smiles": struct.get("canonical_smiles"),
                    "inchi_key": struct.get("standard_inchi_key"),
                    "molecule_properties": {
                        k: (mol.get("molecule_properties") or {}).get(k)
                        for k in ("full_mwt", "alogp", "hba", "hbd", "psa", "ro5_violations", "cx_logp")
                    },
                    "url": f"https://www.ebi.ac.uk/chembl/compound_report_card/{cid}/" if cid else None,
                }
            )
            if cid:
                m = c.get(f"{CHEMBL}/mechanism.json",
                          params={"molecule_chembl_id": cid, "limit": "20"})
                if m.status_code == 200:
                    out["mechanisms"] = [
                        {
                            "mechanism_of_action": x.get("mechanism_of_action"),
                            "action_type": x.get("action_type"),
                            "target_chembl_id": x.get("target_chembl_id"),
                            "max_phase": x.get("max_phase"),
                            "mechanism_refs": [
                                {"type": rf.get("ref_type"), "id": rf.get("ref_id"), "url": rf.get("ref_url")}
                                for rf in (x.get("mechanism_refs") or [])
                            ][:5],
                        }
                        for x in m.json().get("mechanisms", []) or []
                    ]
                w = c.get(f"{CHEMBL}/drug_warning.json",
                          params={"molecule_chembl_id": cid, "limit": "20"})
                if w.status_code == 200:
                    out["drug_warnings"] = [
                        {
                            "warning_type": x.get("warning_type"),
                            "warning_class": x.get("warning_class"),
                            "description": x.get("warning_description"),
                            "country": x.get("warning_country"),
                            "year": x.get("warning_year"),
                            "refs": [
                                {"type": rf.get("ref_type"), "id": rf.get("ref_id"), "url": rf.get("ref_url")}
                                for rf in (x.get("warning_refs") or [])
                            ][:5],
                        }
                        for x in w.json().get("drug_warnings", []) or []
                    ]
    except Exception as exc:
        log.warning("chembl failed: %s", exc)
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def query_opentargets_chembl(compound_or_target: str) -> dict[str, Any]:
    """Known targets, approved indications, mechanism of action, safety warnings."""
    result: dict[str, Any] = {
        "tool": "query_opentargets_chembl",
        "query": compound_or_target,
        "open_targets": {},
        "chembl": {},
    }
    chembl = _chembl_lookup(compound_or_target)
    result["chembl"] = chembl

    ot_id = chembl.get("chembl_id")
    try:
        if not ot_id:
            hits = (_graphql(_OT_DRUG_QUERY, {"q": compound_or_target})
                    .get("search", {}) or {}).get("hits", [])
            ot_id = hits[0]["id"] if hits else None
        if ot_id:
            drug = (_graphql(_OT_DRUG_DETAIL, {"id": ot_id}) or {}).get("drug")
            if drug:
                moa = (drug.get("mechanismsOfAction") or {}).get("rows", []) or []
                ind = (drug.get("indications") or {})
                aes = (drug.get("adverseEvents") or {})
                result["open_targets"] = {
                    "chembl_id": drug.get("id"),
                    "name": drug.get("name"),
                    "drug_type": drug.get("drugType"),
                    "max_clinical_trial_phase": drug.get("maximumClinicalTrialPhase"),
                    "is_approved": drug.get("isApproved"),
                    "has_been_withdrawn": drug.get("hasBeenWithdrawn"),
                    "black_box_warning": drug.get("blackBoxWarning"),
                    "trade_names": drug.get("tradeNames", [])[:6],
                    "description": drug.get("description"),
                    "mechanisms_of_action": [
                        {
                            "mechanism": m.get("mechanismOfAction"),
                            "action_type": m.get("actionType"),
                            "target_name": m.get("targetName"),
                            "target_symbols": [t.get("approvedSymbol") for t in (m.get("targets") or [])],
                            "ensembl_ids": [t.get("id") for t in (m.get("targets") or [])],
                            "references": [
                                {"source": r.get("source"), "ids": (r.get("ids") or [])[:3],
                                 "urls": (r.get("urls") or [])[:3]}
                                for r in (m.get("references") or [])
                            ][:4],
                        }
                        for m in moa
                    ],
                    "approved_or_trialled_indications": [
                        {"disease": (row.get("disease") or {}).get("name"),
                         "efo_id": (row.get("disease") or {}).get("id"),
                         "max_phase": row.get("maxPhaseForIndication")}
                        for row in (ind.get("rows") or [])
                    ][:40],
                    "indication_count": ind.get("count"),
                    "top_adverse_events": [
                        {"event": r.get("name"), "reports": r.get("count"),
                         "log_likelihood_ratio": r.get("logLR")}
                        for r in (aes.get("rows") or [])
                    ][:15],
                    "adverse_event_count": aes.get("count"),
                    "url": f"https://platform.opentargets.org/drug/{drug.get('id')}",
                }
        if not result["open_targets"]:
            hits = (_graphql(_OT_TARGET_QUERY, {"q": compound_or_target})
                    .get("search", {}) or {}).get("hits", [])
            if hits:
                result["open_targets"] = {
                    "resolved_as": "target",
                    "ensembl_id": hits[0]["id"],
                    "name": hits[0]["name"],
                    "url": f"https://platform.opentargets.org/target/{hits[0]['id']}",
                }
    except Exception as exc:
        log.warning("opentargets failed: %s", exc)
        result["open_targets"] = {"error": f"{type(exc).__name__}: {exc}"}

    return result


# --------------------------------------------------------------------------- #
# Tool registry shared with the agent layer
# --------------------------------------------------------------------------- #
TOOL_FUNCTIONS = {
    "search_europe_pmc": search_europe_pmc,
    "search_clinical_trials": search_clinical_trials,
    "trial_whitespace": trial_whitespace,
    "query_opentargets_chembl": query_opentargets_chembl,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "search_europe_pmc",
        "description": (
            "Search Europe PMC (PubMed/MEDLINE + PMC full text) for peer-reviewed "
            "literature. Returns real PMIDs, DOIs, journals, years, citation counts "
            "and abstract excerpts, plus which safety/mechanism keywords each abstract "
            "contains. Use focused boolean queries, e.g. "
            '\'"ripasudil" AND (fibrosis OR "ROCK inhibitor")\'. Returns an empty '
            "results list when nothing matches -- that is a real finding, not an error."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Europe PMC boolean query string."},
                "limit": {"type": "integer", "description": "Max records, 1-25. Default 8."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_clinical_trials",
        "description": (
            "Query ClinicalTrials.gov API v2 for interventional studies. Returns NCT IDs, "
            "phases, overall status, enrollment, sponsors, conditions, and whyStopped text "
            "for terminated/withdrawn studies. Use this to find prior clinical experience "
            "and past failures for a compound."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "intervention": {"type": "string", "description": "Drug or intervention name."},
                "condition": {"type": "string", "description": "Disease/condition. Empty for all indications."},
                "limit": {"type": "integer", "description": "Max studies, 1-50. Default 15."},
            },
            "required": ["intervention"],
        },
    },
    {
        "name": "trial_whitespace",
        "description": (
            "Assess IP / clinical whitespace for a compound-indication pair by running two "
            "real ClinicalTrials.gov counts: trials for the pair, and trials for the drug in "
            "any indication. Returns a verdict of OPEN_WHITESPACE, SPARSE_PRIOR_ART or CROWDED."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "intervention": {"type": "string"},
                "condition": {"type": "string"},
            },
            "required": ["intervention", "condition"],
        },
    },
    {
        "name": "query_opentargets_chembl",
        "description": (
            "Resolve a compound (or target) in ChEMBL and the Open Targets Platform. Returns "
            "ChEMBL ID, SMILES, max clinical phase, first approval, mechanism of action with "
            "target symbols, approved/trialled indications, regulatory drug warnings "
            "(withdrawals, boxed warnings) and top pharmacovigilance adverse events."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "compound_or_target": {"type": "string", "description": "Drug name, ChEMBL ID, or gene symbol."},
            },
            "required": ["compound_or_target"],
        },
    },
]
