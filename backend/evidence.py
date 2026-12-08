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

# Open Targets v4 moved several Drug fields (schema checked 8 Dec 2026):
#   maximumClinicalTrialPhase -> maximumClinicalStage (a String)
#   isApproved / hasBeenWithdrawn / blackBoxWarning   -> gone; withdrawal now
#                                                        comes from drugWarnings
#   tradeNames / synonyms      -> [DrugLabelAndSource] objects, not [String]
#   indications rows           -> maxClinicalStage, not maxPhaseForIndication
#   adverseEvents              -> takes page: Pagination
# The query is split so that one part going stale degrades that part only
# instead of 400-ing the whole call.
_OT_DRUG_CORE = """
query DrugCore($id: String!) {
  drug(chemblId: $id) {
    id
    name
    drugType
    description
    maximumClinicalStage
    tradeNames { label source }
    drugWarnings { warningType toxicityClass description country year efoTerm }
  }
}
"""

_OT_DRUG_MOA = """
query DrugMoa($id: String!) {
  drug(chemblId: $id) {
    mechanismsOfAction {
      uniqueActionTypes
      rows {
        mechanismOfAction
        actionType
        targetName
        targets { id approvedSymbol }
        references { source ids urls }
      }
    }
  }
}
"""

_OT_DRUG_INDICATIONS = """
query DrugIndications($id: String!) {
  drug(chemblId: $id) {
    indications {
      count
      rows { id maxClinicalStage disease { id name } }
    }
  }
}
"""

_OT_DRUG_ADVERSE = """
query DrugAdverse($id: String!) {
  drug(chemblId: $id) {
    adverseEvents(page: {index: 0, size: 15}) {
      count
      criticalValue
      rows { name count logLR meddraCode }
    }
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
    """POST a GraphQL query. A schema mismatch answers 400 with the reason in
    the body, so read the body before raising -- otherwise the real cause
    ("Cannot query field X") is lost behind a bare status code."""
    with _client() as c:
        r = c.post(OPENTARGETS, json={"query": query, "variables": variables})
        if r.status_code >= 400:
            detail = ""
            try:
                errs = r.json().get("errors") or []
                detail = "; ".join(str(e.get("message", e))[:200] for e in errs[:3])
            except Exception:
                detail = r.text[:300]
            raise RuntimeError(f"HTTP {r.status_code} from Open Targets: {detail}")
        payload = r.json()
    if payload.get("errors"):
        raise RuntimeError(str(payload["errors"])[:400])
    return payload.get("data") or {}


def _ot_part(query: str, ot_id: str, label: str, notes: list[str]) -> dict[str, Any]:
    """One slice of the drug record. A failure is recorded and returns {}, so a
    stale field in one slice cannot blank out the rest of the answer."""
    try:
        return (_graphql(query, {"id": ot_id}) or {}).get("drug") or {}
    except Exception as exc:
        log.warning("open targets %s failed: %s", label, exc)
        notes.append(f"{label}: {type(exc).__name__}: {exc}")
        return {}


def _chembl_best_match(c: "httpx.Client", name: str) -> list[dict[str, Any]]:
    """Resolve a drug name to the right ChEMBL molecule.

    ChEMBL's free-text `search.json` is relevance-ranked over a corpus that
    includes salts, analogues and research compounds, so taking its first hit
    returns things like CHEMBL426123 for "thalidomide" -- a molecule Open
    Targets has no drug record for, which silently blanked the safety arm.
    Prefer an exact preferred-name match, then an exact synonym, then the
    most clinically advanced hit.
    """
    wanted = name.strip().lower()

    r = c.get(f"{CHEMBL}/molecule.json",
              params={"pref_name__iexact": name.strip(), "limit": "5"})
    if r.status_code == 200:
        exact = r.json().get("molecules", []) or []
        if exact:
            return _chembl_prefer_parent(exact)

    r = c.get(f"{CHEMBL}/molecule/search.json", params={"q": name, "limit": "25"})
    if r.status_code != 200:
        return []
    hits = r.json().get("molecules", []) or []
    if not hits:
        return []

    by_pref = [m for m in hits if (m.get("pref_name") or "").strip().lower() == wanted]
    if by_pref:
        return _chembl_prefer_parent(by_pref)

    def has_synonym(m: dict[str, Any]) -> bool:
        return any((s.get("molecule_synonym") or "").strip().lower() == wanted
                   for s in (m.get("molecule_synonyms") or []))

    by_syn = [m for m in hits if has_synonym(m)]
    if by_syn:
        return _chembl_prefer_parent(by_syn)

    return _chembl_prefer_parent(hits)


def _chembl_prefer_parent(mols: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Among equally-named molecules, the parent drug at the highest clinical
    phase is the one Open Targets indexes; a salt or a child rarely is."""
    def rank(m: dict[str, Any]) -> tuple[int, float]:
        hierarchy = m.get("molecule_hierarchy") or {}
        is_parent = hierarchy.get("parent_chembl_id") in (None, m.get("molecule_chembl_id"))
        try:
            phase = float(m.get("max_phase") or 0)
        except (TypeError, ValueError):
            phase = 0.0
        return (1 if is_parent else 0, phase)

    return sorted(mols, key=rank, reverse=True)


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
                mols = _chembl_best_match(c, name_or_id)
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
    notes: list[str] = []
    try:
        if not ot_id:
            hits = (_graphql(_OT_DRUG_QUERY, {"q": compound_or_target})
                    .get("search", {}) or {}).get("hits", [])
            ot_id = hits[0]["id"] if hits else None
        if ot_id:
            core = _ot_part(_OT_DRUG_CORE, ot_id, "core", notes)
            if not core and not notes:
                # The query was valid and Open Targets simply has no drug record
                # for this id -- usually a salt or research compound picked by a
                # fuzzy name search. Say so rather than quietly returning nothing.
                notes.append(
                    f"core: Open Targets has no drug record for {ot_id}; "
                    "the compound may have resolved to the wrong ChEMBL molecule."
                )
            if core:
                moa_part = _ot_part(_OT_DRUG_MOA, ot_id, "mechanisms", notes)
                ind_part = _ot_part(_OT_DRUG_INDICATIONS, ot_id, "indications", notes)
                ae_part = _ot_part(_OT_DRUG_ADVERSE, ot_id, "adverse_events", notes)
                moa = (moa_part.get("mechanismsOfAction") or {}).get("rows", []) or []
                ind = ind_part.get("indications") or {}
                aes = ae_part.get("adverseEvents") or {}
                warnings = core.get("drugWarnings") or []
                withdrawn = [w for w in warnings
                             if (w.get("warningType") or "").lower() == "withdrawn"]
                result["open_targets"] = {
                    "chembl_id": core.get("id"),
                    "name": core.get("name"),
                    "drug_type": core.get("drugType"),
                    "max_clinical_stage": core.get("maximumClinicalStage"),
                    # Open Targets no longer exposes isApproved / hasBeenWithdrawn /
                    # blackBoxWarning. These are derived, and say so.
                    "has_been_withdrawn": bool(withdrawn),
                    "withdrawn_warnings": [
                        {"toxicity_class": w.get("toxicityClass"),
                         "country": w.get("country"),
                         "year": w.get("year"),
                         "description": w.get("description")}
                        for w in withdrawn
                    ][:6],
                    "black_box_warnings": [
                        {"toxicity_class": w.get("toxicityClass"),
                         "efo_term": w.get("efoTerm"),
                         "country": w.get("country"),
                         "year": w.get("year"),
                         "description": w.get("description")}
                        for w in warnings
                        if (w.get("warningType") or "").lower() in ("black box warning", "boxed warning")
                    ][:6],
                    "warning_types": sorted({w.get("warningType") for w in warnings if w.get("warningType")}),
                    "trade_names": [t.get("label") for t in (core.get("tradeNames") or [])][:6],
                    "description": core.get("description"),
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
                         "max_clinical_stage": row.get("maxClinicalStage")}
                        for row in (ind.get("rows") or [])
                    ][:40],
                    "indication_count": ind.get("count"),
                    "top_adverse_events": [
                        {"event": r.get("name"), "reports": r.get("count"),
                         "log_likelihood_ratio": r.get("logLR"),
                         "meddra_code": r.get("meddraCode")}
                        for r in (aes.get("rows") or [])
                    ][:15],
                    "adverse_event_count": aes.get("count"),
                    "adverse_event_critical_value": aes.get("criticalValue"),
                    "url": f"https://platform.opentargets.org/drug/{core.get('id')}",
                }
                if notes:
                    # Degraded, and the dossier must be able to see that it is.
                    result["open_targets"]["partial_failures"] = notes
        if not result["open_targets"]:
            hits = (_graphql(_OT_TARGET_QUERY, {"q": compound_or_target})
                    .get("search", {}) or {}).get("hits", [])
            if hits:
                result["open_targets"] = {
                    "resolved_as": "target",
                    "note": "No drug record matched, so this resolved as a target.",
                    "partial_failures": notes or None,
                    "ensembl_id": hits[0]["id"],
                    "name": hits[0]["name"],
                    "url": f"https://platform.opentargets.org/target/{hits[0]['id']}",
                }
        if not result["open_targets"] and ot_id and notes:
            result["open_targets"] = {"error": "; ".join(notes)}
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
