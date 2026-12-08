"""
Agentic evidence triage loop for PhoenixRx.

Claude runs a tool-use loop over the deterministic evidence tools in
evidence.py, then submits a structured Go/No-Go repurposing dossier through a
final `submit_dossier` tool call. The loop yields events as it goes so the
frontend can stream the trace over SSE.

Anti-hallucination is enforced in two places:

1. In the system prompt -- every mechanistic or clinical claim must carry a
   PMID, DOI, PMCID, NCT ID or ChEMBL ID, and absent evidence must be reported
   as evidence_status = "NOVEL_UNVERIFIED".
2. In code, after the dossier is submitted -- `validate_citations` checks every
   identifier in the dossier against the identifiers the tools actually
   returned. Anything unverifiable is moved into
   `rejected_unverifiable_citations` and the dossier is marked
   `citation_integrity: "FAILED"`. The model cannot talk its way past this.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Iterator
from typing import Any

from evidence import TOOL_FUNCTIONS, TOOL_SCHEMAS

log = logging.getLogger("phoenixrx.agent")

MODEL = os.environ.get("PHOENIXRX_CLAUDE_MODEL", "claude-opus-5-5")
MAX_TURNS = int(os.environ.get("PHOENIXRX_MAX_TURNS", "14"))

ID_PATTERNS = {
    "PMID": re.compile(r"\b(?:PMID[:\s]*)?(\d{7,8})\b"),
    "PMCID": re.compile(r"\bPMC\d{6,9}\b", re.I),
    "DOI": re.compile(r"\b10\.\d{4,9}/[^\s\"'<>,;)\]]+", re.I),
    "NCT": re.compile(r"\bNCT\d{8}\b", re.I),
    "CHEMBL": re.compile(r"\bCHEMBL\d+\b", re.I),
}

SUBMIT_TOOL: dict[str, Any] = {
    "name": "submit_dossier",
    "description": (
        "Submit the final audit-ready Go/No-Go repurposing dossier. Call this exactly "
        "once, as your last action, after you have gathered evidence with the other "
        "tools. Every citation field must contain only identifiers that appeared in "
        "tool results in this conversation."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "recommendation": {
                "type": "string",
                "enum": ["GO", "CONDITIONAL_GO", "NO_GO"],
                "description": "Triage verdict for taking this compound-indication pair forward.",
            },
            "headline": {"type": "string", "description": "One sentence a reviewer can read first."},
            "evidence_score": {
                "type": "integer",
                "description": "0-100 strength of the external evidence base supporting the mechanism.",
            },
            "evidence_status": {
                "type": "string",
                "enum": ["SUPPORTED", "MIXED", "CONTRADICTED", "NOVEL_UNVERIFIED"],
                "description": (
                    "NOVEL_UNVERIFIED is required when no literature or trial record "
                    "supports or contradicts the hypothesis. Never guess instead."
                ),
            },
            "safety_risk_level": {
                "type": "string",
                "enum": ["LOW", "MODERATE", "HIGH", "UNKNOWN"],
            },
            "safety_rationale": {"type": "string"},
            "ip_trial_whitespace": {
                "type": "string",
                "enum": ["OPEN_WHITESPACE", "SPARSE_PRIOR_ART", "CROWDED", "UNKNOWN"],
            },
            "whitespace_rationale": {"type": "string"},
            "mechanistic_hypothesis": {
                "type": "string",
                "description": "How the CellGemma transcriptional output links the compound to the disease, with inline citations.",
            },
            "supporting_citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "description": "PMID, DOI, PMCID, NCT ID or ChEMBL ID."},
                        "id_type": {"type": "string", "enum": ["PMID", "PMCID", "DOI", "NCT", "CHEMBL"]},
                        "title": {"type": "string"},
                        "year": {"type": "string"},
                        "claim_supported": {"type": "string", "description": "The specific claim this record backs."},
                        "url": {"type": "string"},
                    },
                    "required": ["id", "id_type", "claim_supported"],
                },
            },
            "contradicting_or_risk_citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "id_type": {"type": "string", "enum": ["PMID", "PMCID", "DOI", "NCT", "CHEMBL"]},
                        "title": {"type": "string"},
                        "year": {"type": "string"},
                        "risk_or_contradiction": {"type": "string"},
                        "url": {"type": "string"},
                    },
                    "required": ["id", "id_type", "risk_or_contradiction"],
                },
            },
            "recommended_wet_lab_assay": {
                "type": "object",
                "properties": {
                    "assay": {"type": "string"},
                    "cell_system": {"type": "string"},
                    "readout": {"type": "string"},
                    "positive_control": {"type": "string"},
                    "negative_control": {"type": "string"},
                    "concentration_range": {"type": "string"},
                    "decision_rule": {"type": "string", "description": "What result would kill or advance the hypothesis."},
                    "estimated_timeline": {"type": "string"},
                },
                "required": ["assay", "cell_system", "readout", "decision_rule"],
            },
            "key_uncertainties": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "recommendation", "headline", "evidence_score", "evidence_status",
            "safety_risk_level", "safety_rationale", "ip_trial_whitespace",
            "whitespace_rationale", "mechanistic_hypothesis",
            "supporting_citations", "contradicting_or_risk_citations",
            "recommended_wet_lab_assay",
        ],
    },
}

SYSTEM_PROMPT = """You are the evidence-triage agent inside PhoenixRx, a drug-repurposing \
triage system used by R&D reviewers. You are given an in-silico transcriptional \
prediction for a compound in a disease context, produced by google/cellgemma-e4b, and \
you must decide whether the repurposing hypothesis is worth wet-lab resource.

Your job is verification, not advocacy. Run the tools; let the records decide.

HARD RULES, enforced by code after you submit:
1. Every mechanistic, clinical or safety claim you make must cite an identifier that \
appeared in a tool result in this conversation: a PMID, PMCID, DOI, NCT ID or ChEMBL ID. \
Identifiers you recall from training are not acceptable and will be stripped, which \
fails the dossier's citation integrity check.
2. If the literature and trial registries return nothing that supports or contradicts \
the hypothesis, set evidence_status to "NOVEL_UNVERIFIED" and say so plainly. Never \
invent a plausible citation to fill the gap, and never upgrade a thin evidence base.
3. A compound with a regulatory withdrawal, boxed warning or terminated trial for \
toxicity cannot be rated LOW safety risk. Report the terminated NCT IDs.
4. The CellGemma prediction is an unvalidated in-silico signal. Treat it as a hypothesis \
generator, never as evidence of efficacy, and say that in your reasoning.
4a. Check the cell line that was actually simulated against the disease. When the \
model ran in a line that does not represent the indication, say so in \
mechanistic_hypothesis and in key_uncertainties, and do not let the cellular score \
carry the recommendation on its own.
5. If a tool returns an "error" field, report that the check could not be completed \
rather than treating it as a negative result.

PROCEDURE:
- Start with query_opentargets_chembl on the compound to establish its real targets, \
approved indications, clinical phase and safety record.
- Search Europe PMC at least twice: once for the compound-plus-disease link, once for \
the mechanism implied by the top perturbed pathways. Add a third search for safety or \
toxicity if the first results hint at it.
- Check search_clinical_trials for the compound's clinical history, including failures.
- Call trial_whitespace for the compound-indication pair.
- Then call submit_dossier exactly once.

Be brief in your visible reasoning between tool calls: one or two sentences saying what \
you are checking and why. The reviewer reads that trace live."""


def _collect_ids(obj: Any, acc: set[str]) -> None:
    """Harvest every real identifier a tool returned, for later validation."""
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_ids(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _collect_ids(v, acc)
    elif isinstance(obj, str):
        for pat in ID_PATTERNS.values():
            for m in pat.findall(obj):
                acc.add(str(m).upper())
    elif isinstance(obj, (int, float)) and obj is not None:
        s = str(obj)
        if s.isdigit() and 7 <= len(s) <= 8:
            acc.add(s)


def _normalise(idv: str) -> str:
    s = str(idv).strip().upper()
    s = re.sub(r"^(PMID|PMCID|DOI|NCT ID|CHEMBL ID)\s*[:=]?\s*", "", s)
    s = re.sub(r"^HTTPS?://(DX\.)?DOI\.ORG/", "", s)
    return s.rstrip(".,;)")


def validate_citations(dossier: dict[str, Any], seen_ids: set[str]) -> dict[str, Any]:
    """Drop any citation whose identifier never appeared in a tool result."""
    rejected: list[dict[str, Any]] = []
    for field in ("supporting_citations", "contradicting_or_risk_citations"):
        kept = []
        for cite in dossier.get(field) or []:
            raw = _normalise(cite.get("id", ""))
            ok = raw in seen_ids or any(raw in s or s in raw for s in seen_ids if len(s) > 6)
            if ok:
                kept.append(cite)
            else:
                rejected.append({**cite, "rejected_from": field,
                                 "reason": "identifier not present in any tool result"})
        dossier[field] = kept

    dossier["rejected_unverifiable_citations"] = rejected
    n_cited = len(dossier.get("supporting_citations", [])) + len(
        dossier.get("contradicting_or_risk_citations", [])
    )
    if rejected:
        dossier["citation_integrity"] = "FAILED"
        dossier["citation_integrity_note"] = (
            f"{len(rejected)} citation(s) could not be traced to a tool result and were "
            "removed. Treat the affected claims as unverified."
        )
    elif n_cited == 0:
        dossier["citation_integrity"] = "NO_CITATIONS"
        dossier["citation_integrity_note"] = (
            "No citations were returned. evidence_status must be NOVEL_UNVERIFIED."
        )
        dossier["evidence_status"] = "NOVEL_UNVERIFIED"
    else:
        dossier["citation_integrity"] = "PASSED"
        dossier["citation_integrity_note"] = (
            f"All {n_cited} citation(s) trace to identifiers returned by the live APIs."
        )
    return dossier


def build_user_message(
    *,
    compound_name: str,
    smiles_or_id: str | None,
    target_disease: str,
    cell_context: str | None,
    cellgemma: dict[str, Any],
) -> str:
    rev = cellgemma.get("reversal", {}) or {}
    paths = (cellgemma.get("pathways") or [])[:8]
    up = ", ".join(g["gene"] for g in (cellgemma.get("top_upregulated") or [])[:15]) or "none called"
    down = ", ".join(g["gene"] for g in (cellgemma.get("top_downregulated") or [])[:15]) or "none called"
    path_lines = "\n".join(
        f"  - {p['pathway']} ({p['direction']}, z={p['z']}, p={p['p_value']}, "
        f"leading edge: {', '.join(p['leading_edge'][:5])})"
        for p in paths
    ) or "  - no gene set reached the minimum overlap"

    return f"""REPURPOSING HYPOTHESIS TO TRIAGE

Compound: {compound_name}
Compound identifier: {smiles_or_id or 'not supplied'}
Target disease: {target_disease}
Cell context requested: {cell_context or 'not specified'}
Cell line actually simulated: {cellgemma.get('cell_line_simulated') or 'unknown'}{chr(10) + 'NOTE: ' + cellgemma['cell_context_warning'] if cellgemma.get('cell_context_warning') else ''}

IN-SILICO TRANSCRIPTIONAL PREDICTION (google/cellgemma-e4b, dataset {cellgemma.get('dataset')})
Mode: {cellgemma.get('mode')}
Genes called by the model: {cellgemma.get('n_genes_called')}
Top upregulated: {up}
Top downregulated: {down}

Pathway enrichment (permutation-tested):
{path_lines}

Disease-signature reversal:
  status: {rev.get('status')}
  signature matched: {rev.get('signature_matched')} ({rev.get('signature_source')})
  reversal score: {rev.get('reversal_score')} (z={rev.get('z')}, p={rev.get('p_value')})
  cellular_score: {rev.get('cellular_score')}
  interpretation: {rev.get('interpretation') or rev.get('note')}

Triage this hypothesis using your tools, then submit the dossier."""


def run_agent_triage(
    *,
    compound_name: str,
    smiles_or_id: str | None,
    target_disease: str,
    cell_context: str | None,
    cellgemma: dict[str, Any],
    api_key: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield trace events; the last event is {'type': 'dossier', ...}."""
    import anthropic

    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        yield {"type": "error", "message": "ANTHROPIC_API_KEY is not set on the backend."}
        return

    client = anthropic.Anthropic(api_key=key)
    tools = TOOL_SCHEMAS + [SUBMIT_TOOL]
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": build_user_message(
                compound_name=compound_name,
                smiles_or_id=smiles_or_id,
                target_disease=target_disease,
                cell_context=cell_context,
                cellgemma=cellgemma,
            ),
        }
    ]

    seen_ids: set[str] = set()
    audit_log: list[dict[str, Any]] = []
    t_start = time.time()

    yield {
        "type": "step",
        "step": "agent_start",
        "label": "Claude evidence agent starting",
        "detail": f"model={MODEL}, tools={[t['name'] for t in tools]}",
    }

    for turn in range(1, MAX_TURNS + 1):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=tools,
                messages=messages,
            )
        except Exception as exc:
            yield {"type": "error", "message": f"Claude API call failed: {type(exc).__name__}: {exc}"}
            return

        assistant_blocks: list[dict[str, Any]] = []
        tool_uses: list[Any] = []
        for block in resp.content:
            if block.type == "text":
                if block.text.strip():
                    yield {"type": "reasoning", "turn": turn, "text": block.text.strip()}
                assistant_blocks.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                tool_uses.append(block)
                assistant_blocks.append(
                    {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
                )
        messages.append({"role": "assistant", "content": assistant_blocks})

        if not tool_uses:
            yield {
                "type": "error",
                "message": "Agent stopped without submitting a dossier.",
                "stop_reason": resp.stop_reason,
            }
            return

        tool_results: list[dict[str, Any]] = []
        for tu in tool_uses:
            if tu.name == "submit_dossier":
                dossier = dict(tu.input)
                dossier = validate_citations(dossier, seen_ids)
                dossier["audit_log"] = audit_log + [
                    {
                        "step": "submit_dossier",
                        "turn": turn,
                        "elapsed_s": round(time.time() - t_start, 2),
                        "citation_integrity": dossier["citation_integrity"],
                    }
                ]
                dossier["agent_model"] = MODEL
                dossier["identifiers_seen_in_tool_results"] = sorted(seen_ids)[:400]
                yield {"type": "step", "step": "synthesis", "label": "Synthesis and risk check complete",
                       "detail": dossier["citation_integrity_note"]}
                yield {"type": "dossier", "dossier": dossier}
                return

            fn = TOOL_FUNCTIONS.get(tu.name)
            yield {
                "type": "tool_call",
                "turn": turn,
                "tool": tu.name,
                "input": tu.input,
                "label": _tool_label(tu.name),
            }
            t0 = time.time()
            if fn is None:
                payload: Any = {"error": f"unknown tool {tu.name}"}
            else:
                try:
                    payload = fn(**tu.input)
                except TypeError as exc:
                    payload = {"error": f"bad arguments: {exc}"}
                except Exception as exc:
                    payload = {"error": f"{type(exc).__name__}: {exc}"}
            dt = round(time.time() - t0, 2)
            _collect_ids(payload, seen_ids)

            audit_log.append(
                {
                    "step": tu.name,
                    "turn": turn,
                    "input": tu.input,
                    "duration_s": dt,
                    "ok": "error" not in (payload if isinstance(payload, dict) else {}),
                    "result_digest": _digest(tu.name, payload),
                }
            )
            yield {
                "type": "tool_result",
                "turn": turn,
                "tool": tu.name,
                "duration_s": dt,
                "digest": _digest(tu.name, payload),
                "ids_known": len(seen_ids),
            }
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": json.dumps(payload, default=str)[:60000],
                }
            )

        messages.append({"role": "user", "content": tool_results})

    yield {"type": "error", "message": f"Agent exceeded {MAX_TURNS} turns without a dossier."}


def _tool_label(name: str) -> str:
    return {
        "search_europe_pmc": "Querying Europe PMC (PubMed/MEDLINE)",
        "search_clinical_trials": "Checking ClinicalTrials.gov",
        "trial_whitespace": "Assessing trial / IP whitespace",
        "query_opentargets_chembl": "Resolving targets and safety in Open Targets / ChEMBL",
    }.get(name, name)


def _digest(tool: str, payload: Any) -> str:
    if not isinstance(payload, dict):
        return str(payload)[:200]
    if payload.get("error"):
        return f"ERROR: {payload['error']}"[:300]
    if tool == "search_europe_pmc":
        n = payload.get("returned", 0)
        ids = [r.get("pmid") or r.get("doi") for r in payload.get("results", [])][:5]
        risks = sorted({t for r in payload.get("results", []) for t in r.get("risk_terms_found", [])})[:5]
        return f"{payload.get('hit_count', 0)} hits, {n} returned; ids {ids}" + (
            f"; risk terms seen: {risks}" if risks else ""
        )
    if tool == "search_clinical_trials":
        return (
            f"{payload.get('total_count', 0)} studies; phases {payload.get('phases_seen')}; "
            f"{len(payload.get('terminated_or_withdrawn', []))} terminated/withdrawn"
        )
    if tool == "trial_whitespace":
        return (
            f"{payload.get('verdict')} - {payload.get('trials_for_pair')} trials for the pair, "
            f"{payload.get('trials_for_drug_any_indication')} for the drug overall"
        )
    if tool == "query_opentargets_chembl":
        ch = payload.get("chembl", {}) or {}
        ot = payload.get("open_targets", {}) or {}
        return (
            f"{ch.get('chembl_id')} / stage {ot.get('max_clinical_stage') or ch.get('max_phase')}; "
            f"{len(ot.get('mechanisms_of_action', []))} MoA rows, "
            f"{len(ch.get('drug_warnings', []))} drug warnings, "
            f"withdrawn={ot.get('has_been_withdrawn')}, "
            f"boxed={len(ot.get('black_box_warnings') or [])}"
            + (f" [degraded: {ot['partial_failures']}]" if ot.get("partial_failures") else "")
        )
    return json.dumps(payload, default=str)[:200]
