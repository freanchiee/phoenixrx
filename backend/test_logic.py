"""
Offline tests for the parts of PhoenixRx that do not need a GPU or network.

    python -m pytest test_logic.py -q      (or just: python test_logic.py)

Covers: pathway enrichment, disease-signature reversal, CellGemma output
parsing, decoder feature assembly, and the citation-integrity gate.
"""

from __future__ import annotations

import numpy as np

from agent import _collect_ids, validate_citations
from cellgemma import CellGemmaEngine
from pathways import PATHWAYS, reversal_score, score_pathways

GENES = sorted({g for p in PATHWAYS.values() for g in p["genes"]} | {f"FILLER{i}" for i in range(400)})
IDX = {g: i for i, g in enumerate(GENES)}


def _lfc_pushing(up: list[str], down: list[str], magnitude: float = 3.0) -> np.ndarray:
    rng = np.random.default_rng(7)
    lfc = rng.normal(0, 0.05, size=len(GENES)).astype(np.float32)
    for g in up:
        if g in IDX:
            lfc[IDX[g]] = magnitude
    for g in down:
        if g in IDX:
            lfc[IDX[g]] = -magnitude
    return lfc


def test_pathway_enrichment_finds_the_planted_set():
    target = "ROCK / actin cytoskeleton contractility"
    lfc = _lfc_pushing(PATHWAYS[target]["genes"], [])
    res = score_pathways(lfc, GENES, n_permutations=500)
    assert res, "no pathway reached minimum overlap"
    assert res[0]["pathway"] == target, res[0]["pathway"]
    assert res[0]["direction"] == "up"
    assert res[0]["p_value"] <= 0.01
    assert res[0]["source"]
    print(f"  enrichment: {res[0]['pathway']} z={res[0]['z']} p={res[0]['p_value']}")


def test_reversal_positive_when_disease_signature_is_opposed():
    sig = __import__("pathways").DISEASE_SIGNATURES["idiopathic pulmonary fibrosis"]
    # Compound pushes disease-up genes down and disease-down genes up.
    lfc = _lfc_pushing(up=sig["down"], down=sig["up"])
    r = reversal_score(lfc, GENES, "idiopathic pulmonary fibrosis", n_permutations=500)
    assert r["status"] == "SCORED"
    assert r["reversal_score"] > 0, r
    assert r["cellular_score"] > 50
    assert r["p_value"] <= 0.05
    print(f"  reversal: {r['reversal_score']} z={r['z']} score={r['cellular_score']}")


def test_reversal_negative_when_signature_is_reinforced():
    sig = __import__("pathways").DISEASE_SIGNATURES["idiopathic pulmonary fibrosis"]
    lfc = _lfc_pushing(up=sig["up"], down=sig["down"])
    r = reversal_score(lfc, GENES, "idiopathic pulmonary fibrosis", n_permutations=500)
    assert r["reversal_score"] < 0, r
    assert "sensitisation" in r["interpretation"]
    print(f"  sensitisation: {r['reversal_score']} z={r['z']}")


def test_unknown_disease_withholds_a_score_instead_of_guessing():
    lfc = _lfc_pushing(["ROCK1"], ["RHOA"])
    r = reversal_score(lfc, GENES, "a disease nobody has curated", n_permutations=200)
    assert r["status"] == "NO_SIGNATURE"
    assert r["cellular_score"] is None
    print("  unknown disease -> NO_SIGNATURE, score withheld")


def test_parse_genes_keeps_signs_and_drops_unknown_symbols():
    text = "+ROCK1 -RHOA +MYL9 +NOT_A_REAL_GENE -cfl1 noise"
    up, down = CellGemmaEngine.parse_genes(text, IDX)
    assert up == ["ROCK1", "MYL9"], up
    assert down == ["RHOA", "CFL1"], down
    print(f"  parsed up={up} down={down}")


def _fake_decoder_state(input_dim: int = 13, hidden=(32, 16, 8)):
    """A state dict shaped like a released decoder: shared BatchNorm + Linears."""
    import torch

    state = {
        "bn0.weight": torch.ones(input_dim),
        "bn0.bias": torch.zeros(input_dim),
        "bn0.running_mean": torch.zeros(input_dim),
        "bn0.running_var": torch.ones(input_dim),
        "bn0.num_batches_tracked": torch.tensor(0),
        "mlp.0.weight": torch.ones(input_dim),
        "mlp.0.bias": torch.zeros(input_dim),
        "mlp.0.running_mean": torch.zeros(input_dim),
        "mlp.0.running_var": torch.ones(input_dim),
        "mlp.0.num_batches_tracked": torch.tensor(0),
    }
    prev, idx = input_dim, 1
    for h in (*hidden, 1):
        state[f"mlp.{idx}.weight"] = torch.zeros(h, prev)
        state[f"mlp.{idx}.bias"] = torch.zeros(h)
        prev, idx = h, idx + 2
    return state


def test_decoder_is_built_from_the_checkpoint_shapes():
    """The released decoders carry their own widths; never assume ours."""
    from cellgemma import _build_decoder_module

    state = _fake_decoder_state()
    module, input_dim = _build_decoder_module(state)
    assert input_dim == 13, input_dim
    module.load_state_dict(state, strict=True)       # raises if a shape is wrong
    assert module.bn0 is module.mlp[0], "bn0 must be the same module as mlp[0]"
    names = [type(m).__name__ for m in module.mlp]
    assert names[0] == "BatchNorm1d" and names.count("Linear") == 4, names
    print(f"  decoder: input_dim={input_dim} layers={names}")


def test_decoder_features_are_built_without_a_gpu():
    import torch.nn as nn

    from cellgemma import DecoderBundle, _build_decoder_module

    state = _fake_decoder_state()
    module, input_dim = _build_decoder_module(state)
    module.load_state_dict(state, strict=True)
    bundle = DecoderBundle(
        module=module.eval(),
        genes=GENES,
        gene_index=IDX,
        mean_delta_global=np.zeros(len(GENES), dtype=np.float32),
        input_dim=input_dim,
    )
    for m in bundle.module.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.eval()
    baseline = np.full(len(GENES), 2.0, dtype=np.float32)
    control = baseline.copy()
    expr, lfc = CellGemmaEngine().reconstruct(
        up=["ROCK1", "MYL9"], down=["RHOA"], baseline=baseline, control_expr=control, bundle=bundle
    )
    assert expr.shape == lfc.shape == baseline.shape
    assert (expr >= 0).all(), "predicted expression must stay non-negative"
    touched = {IDX["ROCK1"], IDX["MYL9"], IDX["RHOA"]}
    untouched = [i for i in range(len(GENES)) if i not in touched]
    assert np.allclose(lfc[untouched], 0.0), "genes the model did not call must not move"
    print(f"  reconstruct: 3 genes moved, {len(untouched)} untouched")


def test_controls_lookup_survives_key_spelling():
    """controls_sample.json's dataset keys vary; the lookup must not be brittle."""
    from cellgemma import CellGemmaEngine

    entry = {"genes": ["ROCK1", "RHOA"], "cells": [{"expression": [1.0, 2.0]}]}

    for shape, label in [
        ({"l1000": entry}, "exact"),
        ({"L1000": entry}, "case"),
        ({"lincs_l1000": entry}, "substring"),
        ({"datasets": {"l1000": entry}}, "nested"),
        (entry, "single-dataset file"),
    ]:
        eng = CellGemmaEngine()
        eng.controls = shape
        assert eng.controls_for("l1000")["genes"] == ["ROCK1", "RHOA"], label
        expr, meta = eng.control_cell("l1000")
        assert list(expr) == [1.0, 2.0], label

    eng = CellGemmaEngine()
    eng.controls = {"tahoe": entry, "sciplex": entry}
    try:
        eng.controls_for("l1000")
    except KeyError as exc:
        assert "tahoe" in str(exc) and "sciplex" in str(exc), exc
        print("  missing dataset error names the available keys")
    else:
        raise AssertionError("expected a KeyError naming the available datasets")


def test_mean_delta_is_read_whatever_shape_the_file_has():
    """mean_delta_global.json ships in several shapes; all must align to genes."""
    from cellgemma import _resolve_mean_delta

    genes = ["ROCK1", "RHOA", "MYL9"]

    assert list(_resolve_mean_delta([1.0, 2.0, 3.0], genes)) == [1.0, 2.0, 3.0]
    assert list(_resolve_mean_delta({"mean_delta_global": [1.0, 2.0, 3.0]}, genes)) == [1.0, 2.0, 3.0]
    assert list(_resolve_mean_delta({"values": [1.0, 2.0, 3.0]}, genes)) == [1.0, 2.0, 3.0]

    # gene -> value, with one gene absent and one gene we do not carry
    vec = _resolve_mean_delta({"rock1": 0.5, "MYL9": -0.25, "NOTOURS": 9.0}, genes)
    assert list(vec) == [0.5, 0.0, -0.25], list(vec)

    for bad, why in [([1.0, 2.0], "wrong length"), ({"ZZZ1": 1.0}, "no overlap")]:
        try:
            _resolve_mean_delta(bad, genes)
        except (ValueError, KeyError):
            pass
        else:
            raise AssertionError(f"expected a failure for {why}")
    print("  mean_delta: list, wrapped, and gene-keyed forms all align")


def test_control_cell_returns_the_models_own_prompt_sentence():
    """The shipped control cells carry the ranked gene list the model expects."""
    from cellgemma import CellGemmaEngine

    eng = CellGemmaEngine()
    eng.controls = {
        "tahoe": {
            "cell_line": "A549",
            "cell_line_id": "CVCL_0023",
            "genes": ["ROCK1", "RHOA"],
            "cells": [{"cell_id": "c1", "prompt_sentence": "SERPINE1 NDRG1 GAPDH",
                       "expression": [1.0, 2.0]}],
        }
    }
    expr, meta = eng.control_cell("tahoe")
    assert list(expr) == [1.0, 2.0]
    assert meta["prompt_sentence"] == "SERPINE1 NDRG1 GAPDH"
    assert meta["cell_id"] == "c1"

    prompt = CellGemmaEngine.build_prompt(
        eng, compound_name="Lenalidomide", smiles=None, concentration="1.0 uM",
        control_expr=expr, baseline=expr, genes=["ROCK1", "RHOA"],
        cell_context="A549", source_sentence=meta["prompt_sentence"],
    )
    assert "Source: SERPINE1 NDRG1 GAPDH" in prompt, prompt[:400]
    print("  prompt uses the shipped source sentence verbatim")


def test_citation_gate_strips_identifiers_no_tool_ever_returned():
    tool_payload = {
        "results": [{"pmid": "31234567", "doi": "10.1016/j.cell.2020.01.001"}],
        "studies": [{"nct_id": "NCT01234567"}],
        "chembl": {"chembl_id": "CHEMBL848"},
    }
    seen: set[str] = set()
    _collect_ids(tool_payload, seen)
    assert "31234567" in seen and "NCT01234567" in seen and "CHEMBL848" in seen

    dossier = {
        "supporting_citations": [
            {"id": "PMID: 31234567", "id_type": "PMID", "claim_supported": "real"},
            {"id": "99999999", "id_type": "PMID", "claim_supported": "invented"},
        ],
        "contradicting_or_risk_citations": [
            {"id": "NCT01234567", "id_type": "NCT", "risk_or_contradiction": "real"},
        ],
        "evidence_status": "SUPPORTED",
    }
    out = validate_citations(dossier, seen)
    assert out["citation_integrity"] == "FAILED"
    assert len(out["supporting_citations"]) == 1
    assert out["rejected_unverifiable_citations"][0]["id"] == "99999999"
    print(f"  citation gate: {out['citation_integrity_note']}")


def test_zero_citations_forces_novel_unverified():
    out = validate_citations(
        {"supporting_citations": [], "contradicting_or_risk_citations": [],
         "evidence_status": "SUPPORTED"},
        set(),
    )
    assert out["evidence_status"] == "NOVEL_UNVERIFIED"
    assert out["citation_integrity"] == "NO_CITATIONS"
    print("  no citations -> evidence_status forced to NOVEL_UNVERIFIED")


def test_opentargets_degrades_one_slice_at_a_time():
    """A stale field in one slice of the drug record must not blank the rest."""
    import evidence

    calls = []

    def fake_graphql(query, variables):
        calls.append(query)
        if "DrugIndications" in query:
            raise RuntimeError("HTTP 400 from Open Targets: Cannot query field 'count'")
        if "DrugCore" in query:
            return {"drug": {"id": "CHEMBL468", "name": "Thalidomide",
                             "drugType": "Small molecule",
                             "maximumClinicalStage": "Phase IV",
                             "tradeNames": [{"label": "Thalomid", "source": "ChEMBL"}],
                             "drugWarnings": [
                                 {"warningType": "Withdrawn", "toxicityClass": "teratogenicity",
                                  "country": "Germany", "year": 1961, "description": "withdrawn"},
                                 {"warningType": "Black Box Warning", "toxicityClass": "teratogenicity",
                                  "efoTerm": None, "country": "US", "year": 1998,
                                  "description": "boxed"},
                             ]}}
        if "DrugMoa" in query:
            return {"drug": {"mechanismsOfAction": {"rows": [
                {"mechanismOfAction": "Cereblon binder", "actionType": "MODULATOR",
                 "targetName": "CRBN", "targets": [{"id": "ENSG00000113851",
                                                    "approvedSymbol": "CRBN"}],
                 "references": [{"source": "DailyMed", "ids": ["x"], "urls": ["u"]}]}]}}}
        return {"drug": {"adverseEvents": {"count": 2, "criticalValue": 3.1, "rows": [
            {"name": "neuropathy", "count": 10, "logLR": 5.0, "meddraCode": "1"}]}}}

    real_graphql, real_chembl = evidence._graphql, evidence._chembl_lookup
    evidence._graphql = fake_graphql
    evidence._chembl_lookup = lambda q: {"chembl_id": "CHEMBL468", "max_phase": 4,
                                         "drug_warnings": []}
    try:
        out = evidence.query_opentargets_chembl("thalidomide")
    finally:
        evidence._graphql, evidence._chembl_lookup = real_graphql, real_chembl

    ot = out["open_targets"]
    assert ot["name"] == "Thalidomide"
    assert ot["max_clinical_stage"] == "Phase IV"
    # withdrawal is derived from drugWarnings now, not a removed boolean field
    assert ot["has_been_withdrawn"] is True
    assert ot["withdrawn_warnings"][0]["toxicity_class"] == "teratogenicity"
    assert len(ot["black_box_warnings"]) == 1
    assert ot["trade_names"] == ["Thalomid"]
    assert ot["mechanisms_of_action"][0]["target_symbols"] == ["CRBN"]
    assert ot["adverse_event_count"] == 2
    # the slice that failed is empty AND declared
    assert ot["approved_or_trialled_indications"] == []
    assert any("indications" in n for n in ot["partial_failures"])
    print(f"  degraded gracefully: {ot['partial_failures']}")


def test_chembl_resolves_the_exact_drug_not_the_top_relevance_hit():
    """ChEMBL free-text search ranked CHEMBL426123 above thalidomide itself,
    and Open Targets has no drug record for it, which blanked the safety arm."""
    import evidence

    class FakeResponse:
        def __init__(self, payload, status=200):
            self._payload = payload
            self.status_code = status

        def json(self):
            return self._payload

    class FakeClient:
        def get(self, url, params=None):
            params = params or {}
            if "molecule.json" in url and "pref_name__iexact" in params:
                return FakeResponse({"molecules": []})      # exact endpoint misses
            return FakeResponse({"molecules": [
                {"molecule_chembl_id": "CHEMBL426123", "pref_name": "SOME ANALOGUE",
                 "max_phase": None, "molecule_hierarchy": {"parent_chembl_id": "CHEMBL1"}},
                {"molecule_chembl_id": "CHEMBL468", "pref_name": "THALIDOMIDE",
                 "max_phase": 4,
                 "molecule_hierarchy": {"parent_chembl_id": "CHEMBL468"}},
            ]})

    best = evidence._chembl_best_match(FakeClient(), "thalidomide")
    assert best[0]["molecule_chembl_id"] == "CHEMBL468", best[0]
    print(f"  resolved to {best[0]['molecule_chembl_id']}, not the top relevance hit")


def test_missing_open_targets_drug_record_is_declared_not_silent():
    import evidence

    real_graphql, real_chembl = evidence._graphql, evidence._chembl_lookup
    evidence._graphql = lambda q, v: ({"search": {"hits": []}} if "Target" in q
                                      else {"drug": None})
    evidence._chembl_lookup = lambda q: {"chembl_id": "CHEMBL426123"}
    try:
        out = evidence.query_opentargets_chembl("thalidomide")
    finally:
        evidence._graphql, evidence._chembl_lookup = real_graphql, real_chembl

    assert "CHEMBL426123" in out["open_targets"]["error"]
    print(f"  declared: {out['open_targets']['error']}")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            print(f"{t.__name__}:")
            t()
            print("  PASS")
        except Exception as exc:
            failed += 1
            print(f"  FAIL {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
