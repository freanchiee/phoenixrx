"""
PhoenixRx doctor — one command that reports everything, so a failure takes one
round trip instead of five.

    python doctor.py                 # inspect + report, print to stdout
    python doctor.py --push          # also commit the report to the repo

It inspects the real shapes of the model's files (they vary by dataset and do
not always match the model card), runs a prediction end to end, catches any
failure with its traceback, and writes `diagnostics/<timestamp>.md`.

With `--push`, and a GitHub token in `GITHUB_TOKEN` (on Kaggle: Add-ons →
Secrets → `GITHUB_TOKEN`, a fine-grained PAT with Contents: read and write on
this repo), the report is committed and pushed, so whoever is helping can read
it without anything being copied by hand.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import subprocess
import sys
import traceback
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
OUT_DIR = REPO / "diagnostics"

lines: list[str] = []


def say(text: str = "") -> None:
    print(text)
    lines.append(text)


def shape_of(obj: Any, depth: int = 0, max_depth: int = 3) -> str:
    """A compact structural description: types and keys, never bulk values."""
    pad = "  " * depth
    if isinstance(obj, dict):
        keys = list(obj)
        head = f"dict({len(keys)} keys)"
        if depth >= max_depth:
            return f"{head} {keys[:8]}"
        out = [head]
        for k in keys[:6]:
            out.append(f"{pad}  {k!r}: {shape_of(obj[k], depth + 1, max_depth)}")
        if len(keys) > 6:
            out.append(f"{pad}  … {len(keys) - 6} more keys: {keys[6:14]}")
        return "\n".join(out)
    if isinstance(obj, list):
        if not obj:
            return "list(empty)"
        return f"list(len={len(obj)}, first={shape_of(obj[0], depth + 1, max_depth)})"
    if isinstance(obj, (int, float)):
        return f"{type(obj).__name__}({obj})"
    if isinstance(obj, str):
        return f"str({obj[:40]!r}{'…' if len(obj) > 40 else ''})"
    return type(obj).__name__


def section(title: str) -> None:
    say()
    say(f"## {title}")
    say()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-agent", action="store_true",
                    help="do not run the Claude agent stage (saves API tokens)")
    ap.add_argument("--push", action="store_true", help="commit the report to the repo")
    ap.add_argument("--dataset", default=os.environ.get("CELLGEMMA_DATASET", "tahoe"))
    ap.add_argument("--compound", default="Lenalidomide")
    ap.add_argument("--disease", default="multiple myeloma")
    ap.add_argument("--cell", default="MM1S")
    ap.add_argument("--skip-predict", action="store_true", help="inspect files only")
    args = ap.parse_args()

    sys.path.insert(0, str(HERE))
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")

    say(f"# PhoenixRx diagnostics — {stamp}")
    say()
    say(f"dataset requested: `{args.dataset}`")

    section("Environment")
    try:
        import torch

        say(f"- torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info()
            say(f"- GPU {p.name}, {total / 1e9:.1f} GB total, {free / 1e9:.1f} GB free")
    except Exception as exc:
        say(f"- torch unavailable: {type(exc).__name__}: {exc}")
    say(f"- python {sys.version.split()[0]}")
    say(f"- ANTHROPIC_API_KEY set: {bool(os.environ.get('ANTHROPIC_API_KEY'))}")
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        say(f"- repo commit: {head}")
    except Exception:
        pass

    import cellgemma

    engine = cellgemma.CellGemmaEngine(dataset=args.dataset)

    section("controls_sample.json")
    try:
        controls = engine._load_controls()
        say("```")
        say(shape_of(controls))
        say("```")
        entry = engine.controls_for(args.dataset)
        genes = entry.get("genes", [])
        say(f"- resolved `{args.dataset}`: {len(genes)} genes, "
            f"{len(entry.get('cells', []))} control cells")
        say(f"- first genes: {genes[:10]}")
        cell_keys = entry.get("cells", [{}])[0]
        say(f"- first cell: {shape_of(cell_keys, max_depth=1)}")
    except Exception:
        say("```")
        say(traceback.format_exc())
        say("```")

    section("decoder files")
    for fname in ("config.json", "mean_delta_global.json"):
        try:
            payload = engine._hf_json(f"decoders/{args.dataset}/{fname}")
            say(f"**{fname}**")
            say("```")
            say(shape_of(payload))
            say("```")
        except Exception as exc:
            say(f"**{fname}**: {type(exc).__name__}: {exc}")

    try:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        w = load_file(hf_hub_download(engine.model_id, f"decoders/{args.dataset}/model.safetensors"))
        say("**model.safetensors**")
        say("```")
        for k in sorted(w):
            say(f"{k}: {tuple(w[k].shape)} {w[k].dtype}")
        say("```")
    except Exception as exc:
        say(f"**model.safetensors**: {type(exc).__name__}: {exc}")

    section("decoder build")
    try:
        bundle = engine.decoder(args.dataset)
        say(f"- input_dim: {bundle.input_dim}")
        say(f"- layers: {[type(m).__name__ for m in bundle.module.mlp]}")
        say(f"- genes: {len(bundle.genes)}")
        nz = int((bundle.mean_delta_global != 0).sum())
        say(f"- mean_delta_global: {bundle.mean_delta_global.shape}, {nz} non-zero, "
            f"range [{bundle.mean_delta_global.min():.4f}, {bundle.mean_delta_global.max():.4f}]")
        if nz == 0:
            say("- **WARNING** every mean shift is zero; the baseline is the raw control cell")
    except Exception:
        say("```")
        say(traceback.format_exc())
        say("```")

    cellgemma_payload: dict | None = None
    if not args.skip_predict:
        section("prediction")
        try:
            engine.load()
            pred = engine.predict(compound_name=args.compound, smiles=None,
                                  concentration="1.0 uM", cell_context=args.cell)
            say(f"- compound: {args.compound} in {args.cell}")
            say(f"- genes called: {pred['n_genes_called']}")
            say(f"- top up: {[g['gene'] for g in pred['top_upregulated'][:12]]}")
            say(f"- top down: {[g['gene'] for g in pred['top_downregulated'][:12]]}")
            say("- raw model output, first 400 chars:")
            say("```")
            say(pred["raw_model_output_head"][:400])
            say("```")
            if pred["n_genes_called"] == 0:
                say("- **WARNING** the model named no genes we recognise; "
                    "check the prompt format and the gene list")

            from pathways import reversal_score, score_pathways

            paths = score_pathways(pred["lfc"], pred["genes"])
            say(f"- pathways scored: {len(paths)}")
            for p in paths[:5]:
                say(f"  - {p['pathway']}: {p['direction']} z={p['z']} p={p['p_value']}")
            rev = reversal_score(pred["lfc"], pred["genes"], args.disease)
            say(f"- reversal vs {args.disease}: {rev['status']} "
                f"score={rev.get('reversal_score')} cellular={rev.get('cellular_score')}")
            cellgemma_payload = {
                "top_upregulated": pred["top_upregulated"],
                "top_downregulated": pred["top_downregulated"],
                "pathways": paths,
                "reversal": rev,
                "cell_line_simulated": pred.get("cell_line_simulated"),
                "cell_context_warning": pred.get("cell_context_warning"),
                "n_genes_called": pred["n_genes_called"],
                "dataset": engine.dataset,
            }
        except Exception:
            say("```")
            say(traceback.format_exc())
            say("```")

    section("evidence APIs")
    try:
        import evidence

        lit = evidence.search_europe_pmc('"lenalidomide" AND cereblon', limit=3)
        say(f"- Europe PMC: {lit.get('hit_count', 0)} hits, "
            f"PMIDs {[r.get('pmid') for r in lit.get('results', [])]}"
            f"{' ERROR ' + lit['error'] if lit.get('error') else ''}")
        ct = evidence.search_clinical_trials("lenalidomide", "multiple myeloma", limit=3)
        say(f"- ClinicalTrials.gov: {ct.get('total_count', 0)} studies, "
            f"{[s.get('nct_id') for s in ct.get('studies', [])]}"
            f"{' ERROR ' + ct['error'] if ct.get('error') else ''}")
        ot = evidence.query_opentargets_chembl("thalidomide")
        say(f"- ChEMBL/Open Targets: {ot['chembl'].get('chembl_id')}, "
            f"resolved_as={ot['open_targets'].get('resolved_as', 'drug')}, "
            f"stage={ot['open_targets'].get('max_clinical_stage')}, "
            f"withdrawn={ot['open_targets'].get('has_been_withdrawn')}, "
            f"warning_types={ot['open_targets'].get('warning_types')}, "
            f"indications={ot['open_targets'].get('indication_count')}, "
            f"moa={len(ot['open_targets'].get('mechanisms_of_action') or [])}, "
            f"partial_failures={ot['open_targets'].get('partial_failures') or 'none'}, "
            f"error={ot['open_targets'].get('error') or 'none'}")
    except Exception:
        say("```")
        say(traceback.format_exc())
        say("```")

    if not args.skip_agent and cellgemma_payload and os.environ.get("ANTHROPIC_API_KEY"):
        section("full agent triage (Claude + citation gate)")
        try:
            from agent import run_agent_triage

            tool_calls: list[str] = []
            dossier = None
            error = None
            for ev in run_agent_triage(
                compound_name=args.compound,
                smiles_or_id=None,
                target_disease=args.disease,
                cell_context=args.cell,
                cellgemma=cellgemma_payload,
            ):
                if ev["type"] == "tool_call":
                    tool_calls.append(ev.get("name") or ev.get("tool") or "?")
                elif ev["type"] == "dossier":
                    dossier = ev["dossier"]
                elif ev["type"] == "error":
                    error = ev["message"]
            if error:
                say(f"- **ERROR** {error}")
            elif dossier:
                say(f"- tools the agent actually called: {tool_calls}")
                say(f"- recommendation: {dossier.get('recommendation')}")
                say(f"- evidence_status: {dossier.get('evidence_status')}")
                say(f"- citation_integrity: {dossier.get('citation_integrity')}")
                say(f"- cellular_score={dossier.get('cellular_score')} "
                    f"evidence_score={dossier.get('evidence_score')} "
                    f"safety_risk_level={dossier.get('safety_risk_level')}")
                say(f"- supporting citations: "
                    f"{[c.get('id') for c in dossier.get('supporting_citations', [])]}")
                say(f"- risk citations: "
                    f"{[c.get('id') for c in dossier.get('contradicting_or_risk_citations', [])]}")
                say(f"- citations stripped by the gate: "
                    f"{[c.get('id') for c in dossier.get('rejected_unverifiable_citations', [])]}")
                say(f"- assay: {dossier.get('recommended_wet_lab_assay')}")
                say(f"- audit log entries: {len(dossier.get('audit_log') or [])}")
            else:
                say("- the agent finished without submitting a dossier")
        except Exception:
            say("```")
            say(traceback.format_exc())
            say("```")
    elif not args.skip_agent:
        section("full agent triage (Claude + citation gate)")
        say("- skipped: no ANTHROPIC_API_KEY, or no prediction to triage")

    OUT_DIR.mkdir(exist_ok=True)
    report = OUT_DIR / f"{stamp}.md"
    report.write_text("\n".join(lines) + "\n")
    print(f"\nreport written to {report}")

    if args.push:
        token = os.environ.get("GITHUB_TOKEN")
        if not token:
            try:
                from kaggle_secrets import UserSecretsClient

                token = UserSecretsClient().get_secret("GITHUB_TOKEN")
            except Exception:
                token = None
        if not token:
            print("No GITHUB_TOKEN; the report was not pushed. It is on disk above.")
            return 0
        remote = subprocess.run(["git", "-C", str(REPO), "remote", "get-url", "origin"],
                                capture_output=True, text=True).stdout.strip()
        slug = remote.split("github.com/")[-1].removesuffix(".git")
        authed = f"https://x-access-token:{token}@github.com/{slug}.git"
        git = ["git", "-C", str(REPO)]
        ident = ["-c", "user.email=doctor@phoenixrx", "-c", "user.name=PhoenixRx doctor"]

        def run(cmd):
            r = subprocess.run(cmd, capture_output=True, text=True)
            shown = " ".join(c if token not in c else "<repo url>" for c in cmd)
            return r, shown

        for cmd in (git + ["add", str(report)],
                    git + ident + ["commit", "-m", f"diagnostics: {stamp}"]):
            r, shown = run(cmd)
            if r.returncode != 0:
                print(f"push step failed: {shown}\n{r.stderr.strip()[:400]}")
                return 1

        # The clone is usually behind origin (someone pushed a fix while this
        # notebook was running), so rebase onto origin before every attempt.
        for attempt in range(1, 4):
            r, shown = run(git + ["fetch", authed, "main"])
            if r.returncode != 0:
                print(f"fetch failed: {shown}\n{r.stderr.strip()[:400]}")
                return 1
            r, _ = run(git + ident + ["rebase", "FETCH_HEAD"])
            if r.returncode != 0:
                run(git + ["rebase", "--abort"])
                # Nothing to reconcile by hand: the report is a new file, so
                # re-commit it on top of origin instead of merging.
                run(git + ["reset", "--hard", "FETCH_HEAD"])
                report.parent.mkdir(parents=True, exist_ok=True)
                report.write_text("\n".join(lines) + "\n")
                run(git + ["add", str(report)])
                r, shown = run(git + ident + ["commit", "-m", f"diagnostics: {stamp}"])
                if r.returncode != 0:
                    print(f"push step failed: {shown}\n{r.stderr.strip()[:400]}")
                    return 1
            r, shown = run(git + ["push", authed, "HEAD:main"])
            if r.returncode == 0:
                print(f"pushed diagnostics/{report.name} to {slug}")
                break
            print(f"push attempt {attempt} rejected; retrying after a rebase")
        else:
            print(f"push failed after 3 attempts:\n{r.stderr.strip()[:400]}")
            print(f"The report is on disk at {report}.")
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
