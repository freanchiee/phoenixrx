"""
Pathway scoring and disease-signature reversal for PhoenixRx.

Two deterministic, auditable computations run on the CellGemma log-fold-change
vector:

1. Pathway enrichment -- a weighted mean-rank score per gene set, with a
   permutation p-value. Gene sets ship as a compact built-in collection; point
   PHOENIXRX_GMT at a real MSigDB/Reactome .gmt file to use full sets instead.

2. Signature reversal -- the classic CMap-style connectivity idea: a compound
   "reverses" a disease signature when it moves the disease's up-genes down and
   its down-genes up. Score is the negative of the normalised connectivity, so
   positive = reversal, negative = sensitisation.

Every built-in gene set and disease signature carries a `source` field and is
reported in the dossier, so nothing in the output is unattributed.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- #
# Built-in compact pathway collection.
# Curated subsets (core members only) of the named public gene sets.
# --------------------------------------------------------------------------- #
PATHWAYS: dict[str, dict[str, Any]] = {
    "ROCK / actin cytoskeleton contractility": {
        "source": "Reactome R-HSA-194315 (RHO GTPase signalling), core members",
        "genes": ["ROCK1", "ROCK2", "RHOA", "MYL9", "MYLK", "LIMK1", "LIMK2",
                  "CFL1", "PPP1R12A", "ARHGEF2", "CDC42", "RAC1", "ACTA2",
                  "TAGLN", "CNN1"],
    },
    "TGF-beta / fibrosis": {
        "source": "Reactome R-HSA-170834 + MSigDB HALLMARK_TGF_BETA_SIGNALING",
        "genes": ["TGFB1", "TGFB2", "TGFBR1", "TGFBR2", "SMAD2", "SMAD3",
                  "SMAD7", "SERPINE1", "CTGF", "CCN2", "FN1", "COL1A1",
                  "COL1A2", "COL3A1", "ACTA2", "THBS1", "SKIL"],
    },
    "NF-kB / inflammatory response": {
        "source": "MSigDB HALLMARK_TNFA_SIGNALING_VIA_NFKB, core members",
        "genes": ["NFKB1", "NFKB2", "RELA", "RELB", "NFKBIA", "TNF", "IL1B",
                  "IL6", "CXCL8", "CCL2", "CXCL1", "CXCL2", "ICAM1", "VCAM1",
                  "PTGS2", "TNFAIP3", "SOD2", "BIRC3"],
    },
    "Interferon response": {
        "source": "MSigDB HALLMARK_INTERFERON_ALPHA_RESPONSE, core members",
        "genes": ["ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "MX2", "OAS1",
                  "OAS2", "OAS3", "STAT1", "STAT2", "IRF7", "IRF9", "BST2",
                  "RSAD2", "CXCL10"],
    },
    "p53 / DNA damage response": {
        "source": "MSigDB HALLMARK_P53_PATHWAY, core members",
        "genes": ["TP53", "CDKN1A", "MDM2", "GADD45A", "BAX", "BBC3", "PMAIP1",
                  "RRM2B", "SESN1", "SESN2", "TP53I3", "FAS", "ZMAT3", "TIGAR"],
    },
    "Cell cycle / E2F targets": {
        "source": "MSigDB HALLMARK_E2F_TARGETS, core members",
        "genes": ["MKI67", "CCNB1", "CCNA2", "CDK1", "CDC20", "PLK1", "BUB1",
                  "AURKA", "AURKB", "TOP2A", "MCM2", "MCM3", "MCM7", "PCNA",
                  "TYMS", "RRM2", "E2F1", "FOXM1"],
    },
    "Apoptosis": {
        "source": "MSigDB HALLMARK_APOPTOSIS, core members",
        "genes": ["CASP3", "CASP7", "CASP8", "CASP9", "BAX", "BAK1", "BID",
                  "BCL2", "BCL2L1", "MCL1", "BIRC5", "APAF1", "DIABLO",
                  "PMAIP1", "BBC3"],
    },
    "Unfolded protein / ER stress": {
        "source": "MSigDB HALLMARK_UNFOLDED_PROTEIN_RESPONSE, core members",
        "genes": ["HSPA5", "DDIT3", "ATF4", "ATF6", "XBP1", "ERN1", "EIF2AK3",
                  "PDIA4", "PDIA6", "HERPUD1", "SEC61A1", "EDEM1", "DNAJB9"],
    },
    "Oxidative phosphorylation": {
        "source": "MSigDB HALLMARK_OXIDATIVE_PHOSPHORYLATION, core members",
        "genes": ["NDUFA4", "NDUFB8", "NDUFS1", "SDHA", "SDHB", "UQCRC1",
                  "UQCRC2", "CYC1", "COX5A", "COX6C", "COX7A2", "ATP5F1A",
                  "ATP5F1B", "ATP5MC1", "MT-CO1", "MT-ND1"],
    },
    "Hypoxia / HIF1A": {
        "source": "MSigDB HALLMARK_HYPOXIA, core members",
        "genes": ["HIF1A", "VEGFA", "SLC2A1", "LDHA", "PGK1", "CA9", "ADM",
                  "ANKRD37", "NDRG1", "BNIP3", "EGLN3", "PDK1", "ALDOA"],
    },
    "Cholesterol / SREBP biosynthesis": {
        "source": "Reactome R-HSA-191273 (cholesterol biosynthesis)",
        "genes": ["HMGCR", "HMGCS1", "SQLE", "LSS", "FDFT1", "IDI1", "MVD",
                  "MVK", "DHCR7", "DHCR24", "INSIG1", "SREBF1", "SREBF2",
                  "LDLR", "MSMO1"],
    },
    "Proteasome / NF-kB degradation": {
        "source": "Reactome R-HSA-68949 (proteasome-mediated degradation)",
        "genes": ["PSMA1", "PSMA3", "PSMB1", "PSMB5", "PSMB7", "PSMC2",
                  "PSMD1", "PSMD4", "UBB", "UBC", "CUL1", "SKP1", "RBX1",
                  "NEDD8", "CRBN"],
    },
    "Epithelial-mesenchymal transition": {
        "source": "MSigDB HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION, core",
        "genes": ["CDH2", "VIM", "FN1", "SNAI1", "SNAI2", "TWIST1", "ZEB1",
                  "ZEB2", "MMP2", "MMP9", "SPARC", "TNC", "POSTN", "LOX"],
    },
    "Angiogenesis": {
        "source": "MSigDB HALLMARK_ANGIOGENESIS, core members",
        "genes": ["VEGFA", "VEGFB", "KDR", "FLT1", "ANGPT1", "ANGPT2", "TEK",
                  "PECAM1", "PGF", "NRP1", "ESM1", "APLN"],
    },
    "Autophagy / lysosome": {
        "source": "Reactome R-HSA-9612973 (autophagy)",
        "genes": ["MAP1LC3B", "SQSTM1", "ATG3", "ATG5", "ATG7", "ATG12",
                  "BECN1", "ULK1", "GABARAPL1", "LAMP1", "LAMP2", "TFEB",
                  "CTSB", "CTSD"],
    },
}


# --------------------------------------------------------------------------- #
# Built-in disease signatures (direction of change in disease vs healthy).
# Compact, literature-anchored sets; each carries its anchor reference.
# --------------------------------------------------------------------------- #
DISEASE_SIGNATURES: dict[str, dict[str, Any]] = {
    "idiopathic pulmonary fibrosis": {
        "source": "Fibrotic-lung transcriptomic consensus (TGF-beta/matrix axis)",
        "up": ["COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2", "CTGF", "CCN2",
               "SERPINE1", "TAGLN", "POSTN", "LOX", "TIMP1", "SPP1", "MMP7",
               "TGFB1", "THBS1"],
        "down": ["CAV1", "PTGER2", "SFTPC", "AGER", "FOXF1", "CDH5", "PECAM1",
                 "ID1", "SMAD7"],
    },
    "glioblastoma": {
        "source": "TCGA GBM mesenchymal/proliferative consensus markers",
        "up": ["EGFR", "VIM", "CHI3L1", "CD44", "TNC", "SERPINE1", "TOP2A",
               "MKI67", "CCNB1", "AURKA", "HIF1A", "VEGFA", "LDHA"],
        "down": ["CDKN1A", "CDKN2A", "GFAP", "MBP", "SYP", "NEFL", "APOE",
                 "PTEN"],
    },
    "multiple myeloma": {
        "source": "Plasma-cell malignancy consensus (IRF4/MYC programme)",
        "up": ["MYC", "IRF4", "CCND1", "XBP1", "PRDM1", "MCL1", "BIRC5",
               "PSMB5", "HSPA5", "TOP2A", "MKI67"],
        "down": ["CDKN1A", "CDKN2A", "BAX", "DDIT3", "PMAIP1", "FAS", "IRF1"],
    },
    "pancreatic ductal adenocarcinoma": {
        "source": "PDAC basal/squamous consensus (EMT + stromal axis)",
        "up": ["KRT17", "KRT5", "S100A2", "VIM", "FN1", "SNAI2", "MMP9",
               "POSTN", "TNC", "LDHA", "SLC2A1", "MKI67", "TOP2A"],
        "down": ["CDH1", "CDKN1A", "GATA6", "TFF1", "MUC1", "SMAD4", "PTEN"],
    },
    "diabetic retinopathy": {
        "source": "Retinal neovascular/inflammatory consensus",
        "up": ["VEGFA", "ANGPT2", "ICAM1", "VCAM1", "IL6", "CXCL8", "CCL2",
               "HIF1A", "EDN1", "SERPINE1", "MMP9"],
        "down": ["PECAM1", "CDH5", "TJP1", "OCLN", "CLDN5", "KDR", "PDGFB"],
    },
    "non-alcoholic steatohepatitis": {
        "source": "NASH fibro-inflammatory consensus",
        "up": ["COL1A1", "COL3A1", "ACTA2", "TIMP1", "SPP1", "CCL2", "TNF",
               "IL1B", "SREBF1", "FASN", "SCD", "CD68"],
        "down": ["PPARA", "CPT1A", "ADIPOR2", "SIRT1", "HNF4A", "APOA1"],
    },
    "amyotrophic lateral sclerosis": {
        "source": "ALS motor-cortex neuroinflammation/proteostasis consensus",
        "up": ["GFAP", "CHI3L1", "C1QB", "TYROBP", "CD68", "SQSTM1", "DDIT3",
               "HSPA5", "ATF4", "IL6"],
        "down": ["NEFL", "NEFM", "SNAP25", "SYP", "STMN2", "MAP2", "UCHL1"],
    },
}

GENERIC_DISEASE = {
    "source": "No curated signature available for this disease",
    "up": [],
    "down": [],
}


def load_external_gmt(path: str) -> dict[str, dict[str, Any]]:
    """Load a .gmt gene-set file (MSigDB/Reactome format)."""
    sets: dict[str, dict[str, Any]] = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name, desc, *genes = parts
            sets[name] = {
                "source": desc or os.path.basename(path),
                "genes": [g.strip().upper() for g in genes if g.strip()],
            }
    return sets


def active_pathways() -> dict[str, dict[str, Any]]:
    gmt = os.environ.get("PHOENIXRX_GMT")
    if gmt and os.path.exists(gmt):
        return load_external_gmt(gmt)
    return PATHWAYS


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score_pathways(
    lfc: np.ndarray,
    genes: list[str],
    *,
    min_overlap: int = 4,
    n_permutations: int = 2000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Signed mean-rank enrichment per gene set, with a permutation p-value."""
    index = {g: i for i, g in enumerate(genes)}
    n = len(genes)
    # Rank genes by lfc; rank 0 = most downregulated, n-1 = most upregulated.
    order = np.argsort(lfc)
    rank = np.empty(n, dtype=np.float64)
    rank[order] = np.arange(n)
    centred = (rank - (n - 1) / 2.0) / ((n - 1) / 2.0)  # in [-1, 1]

    rng = np.random.default_rng(seed)
    results: list[dict[str, Any]] = []

    for name, meta in active_pathways().items():
        idx = [index[g] for g in meta["genes"] if g in index]
        k = len(idx)
        if k < min_overlap:
            continue
        observed = float(centred[idx].mean())
        # Null: random gene sets of the same size.
        draws = rng.integers(0, n, size=(n_permutations, k))
        null = centred[draws].mean(axis=1)
        p = float((np.abs(null) >= abs(observed)).mean())
        sd = float(null.std()) or 1e-9
        results.append(
            {
                "pathway": name,
                "source": meta["source"],
                "direction": "up" if observed > 0 else "down",
                "score": round(observed, 4),
                "z": round(observed / sd, 3),
                "p_value": round(max(p, 1.0 / n_permutations), 5),
                "genes_measured": k,
                "genes_in_set": len(meta["genes"]),
                "leading_edge": [
                    genes[i]
                    for i in sorted(idx, key=lambda i: -abs(float(lfc[i])))[:8]
                ],
            }
        )

    results.sort(key=lambda r: -abs(r["z"]))
    return results


def disease_signature(target_disease: str) -> tuple[str, dict[str, Any]]:
    key = target_disease.strip().lower()
    if key in DISEASE_SIGNATURES:
        return key, DISEASE_SIGNATURES[key]
    for name, sig in DISEASE_SIGNATURES.items():
        if key and (key in name or name in key):
            return name, sig
    return key, GENERIC_DISEASE


def reversal_score(
    lfc: np.ndarray,
    genes: list[str],
    target_disease: str,
    *,
    n_permutations: int = 2000,
    seed: int = 1,
) -> dict[str, Any]:
    """CMap-style connectivity, sign-flipped so positive = signature reversal."""
    name, sig = disease_signature(target_disease)
    index = {g: i for i, g in enumerate(genes)}
    up_idx = [index[g] for g in sig["up"] if g in index]
    down_idx = [index[g] for g in sig["down"] if g in index]

    if len(up_idx) + len(down_idx) < 4:
        return {
            "disease": target_disease,
            "signature_matched": name if sig is not GENERIC_DISEASE else None,
            "signature_source": sig["source"],
            "status": "NO_SIGNATURE",
            "cellular_score": None,
            "note": (
                "No curated disease signature overlapped the measured gene "
                "space; reversal score withheld rather than estimated."
            ),
        }

    n = len(genes)
    order = np.argsort(lfc)
    rank = np.empty(n, dtype=np.float64)
    rank[order] = np.arange(n)
    centred = (rank - (n - 1) / 2.0) / ((n - 1) / 2.0)

    def connectivity(c: np.ndarray) -> float:
        up = c[up_idx].mean() if up_idx else 0.0
        dn = c[down_idx].mean() if down_idx else 0.0
        return float(up - dn) / 2.0

    observed = connectivity(centred)
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        null[i] = connectivity(rng.permutation(centred))
    sd = float(null.std()) or 1e-9
    p = float((np.abs(null) >= abs(observed)).mean())

    reversal = -observed  # positive when the compound opposes the disease
    return {
        "disease": target_disease,
        "signature_matched": name,
        "signature_source": sig["source"],
        "status": "SCORED",
        "genes_up_measured": len(up_idx),
        "genes_down_measured": len(down_idx),
        "connectivity": round(observed, 4),
        "reversal_score": round(reversal, 4),
        "z": round(reversal / sd, 3),
        "p_value": round(max(p, 1.0 / n_permutations), 5),
        # 0-100, clipped; reported alongside the raw score, never instead of it
        "cellular_score": int(round(float(np.clip((reversal + 1) / 2, 0, 1) * 100))),
        "interpretation": (
            "reversal (compound opposes disease signature)"
            if reversal > 0
            else "sensitisation (compound reinforces disease signature)"
        ),
    }
