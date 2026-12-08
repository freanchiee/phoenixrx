"""
CellGemma wrapper for PhoenixRx.

Loads google/cellgemma-e4b (Apache 2.0, built on Gemma 4 E4B) plus a per-dataset
ExpressionDecoder, and predicts the transcriptional response of a cell to a
small-molecule perturbation.

Prompt layout documented on the model card (google/cellgemma-e4b):

    <preamble>

    Drug name: ...
    Drug SMILES: ...
    Concentration: 0.5 uM

    Source: <top-1000 expressed genes of the baseline cell, ranked>

    Mean Global prediction: <dataset mean-shift prediction, ranked>
    Target:

The model answers with a ranked list of gene symbols prefixed "+" (up) or "-"
(down); the decoder turns that ranked list back into continuous expression and
log-fold-change vectors.

Repo files used:
    controls_sample.json                  -> per-dataset "genes" + "cells"
    decoders/<dataset>/config.json        -> input_dim, hidden_dims
    decoders/<dataset>/model.safetensors  -> decoder weights
    decoders/<dataset>/mean_delta_global.json -> dataset-wide mean shift
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np

log = logging.getLogger("phoenixrx.cellgemma")

MODEL_ID = os.environ.get("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b")
DEFAULT_DATASET = os.environ.get("CELLGEMMA_DATASET", "tahoe")
TOP_K_SOURCE = 1000

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

TURN_TEMPLATE = "<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


# --------------------------------------------------------------------------- #
# Decoder
# --------------------------------------------------------------------------- #
DECODER_ACTIVATION = os.environ.get("CELLGEMMA_DECODER_ACT", "relu").lower()


def _activation():
    import torch.nn as nn

    return {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}.get(DECODER_ACTIVATION, nn.ReLU)()


def _build_decoder_module(state: dict, max_exp_arg: float = 88.0):
    """
    Build the ExpressionDecoder to match the checkpoint, not a guess.

    The released decoders are a BatchNorm1d followed by a stack of Linear
    layers with an activation between them, and the BatchNorm is the same
    module instance as `bn0`, so it appears twice in the state dict (as
    `bn0.*` and as `mlp.0.*`). Deriving the shapes from the tensors means the
    loader works for every per-dataset decoder, whatever width it was trained
    at, and `strict=True` still catches a real mismatch.
    """
    import torch.nn as nn

    idxs = sorted({int(k.split(".")[1]) for k in state if k.startswith("mlp.") and k.split(".")[1].isdigit()})
    if not idxs:
        raise ValueError(f"decoder checkpoint has no mlp.* tensors; keys: {sorted(state)[:12]}")

    modules: dict[int, nn.Module] = {}
    for i in idxs:
        w = state.get(f"mlp.{i}.weight")
        if w is None:
            continue
        if f"mlp.{i}.running_mean" in state:          # BatchNorm1d
            modules[i] = nn.BatchNorm1d(w.shape[0])
        elif w.dim() == 2:                             # Linear(in=shape[1], out=shape[0])
            modules[i] = nn.Linear(w.shape[1], w.shape[0])
        elif w.dim() == 1:                             # LayerNorm
            modules[i] = nn.LayerNorm(w.shape[0])
        else:
            raise ValueError(f"unexpected tensor rank at mlp.{i}: {tuple(w.shape)}")

    layers = [modules.get(i) or _activation() for i in range(max(idxs) + 1)]

    class ExpressionDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.max_exp_arg = max_exp_arg
            self.mlp = nn.Sequential(*layers)
            # Same instance as mlp[0] when that is the normalisation layer, so
            # the duplicated bn0.* keys in the checkpoint land on it.
            first = layers[0]
            if isinstance(first, (nn.BatchNorm1d, nn.LayerNorm)):
                self.bn0 = first
            elif "bn0.weight" in state:
                self.bn0 = nn.BatchNorm1d(state["bn0.weight"].shape[0])

        def forward(self, features, control_expression):
            import torch

            raw = self.mlp(features).squeeze(-1)
            # Keep predicted expression non-negative: a negative delta can at
            # most take the gene down to zero, never below baseline.
            arg = raw.clamp(max=self.max_exp_arg)
            return torch.where(arg >= 0, arg, control_expression * (torch.exp(arg) - 1.0))

    module = ExpressionDecoder()
    expected = int(getattr(layers[0], "num_features", 0) or getattr(layers[0], "in_features", 0))
    log.info("decoder: input_dim=%d layers=%s", expected,
             [type(m).__name__ for m in layers])
    return module, expected


def _resolve_mean_delta(payload: Any, genes: list[str]) -> np.ndarray:
    """
    Turn mean_delta_global.json into a vector aligned to `genes`.

    The released files are not all the same shape: some are a plain list in
    gene order, some wrap one in a key, and some map gene symbol -> value. Any
    gene the file does not mention gets 0.0, which is the right default: no
    mean shift known for that gene.
    """
    if isinstance(payload, list):
        vec = np.asarray(payload, dtype=np.float32)
        if vec.shape[0] != len(genes):
            raise ValueError(
                f"mean_delta_global has {vec.shape[0]} values but the dataset has "
                f"{len(genes)} genes"
            )
        return vec

    if not isinstance(payload, dict):
        raise TypeError(f"mean_delta_global.json is a {type(payload).__name__}")

    for key in ("mean_delta_global", "mean_delta", "delta", "values", "mean", "data"):
        if key in payload:
            return _resolve_mean_delta(payload[key], genes)

    # gene symbol -> value
    numeric = {k.upper(): v for k, v in payload.items() if isinstance(v, (int, float))}
    if numeric:
        vec = np.zeros(len(genes), dtype=np.float32)
        hits = 0
        for i, g in enumerate(genes):
            if g in numeric:
                vec[i] = float(numeric[g])
                hits += 1
        log.info("mean_delta_global: matched %d/%d genes by symbol", hits, len(genes))
        if hits == 0:
            raise KeyError(
                "mean_delta_global.json looks like a gene->value map but none of its "
                f"keys matched the dataset genes. Sample keys: {sorted(numeric)[:8]}"
            )
        return vec

    raise KeyError(
        "Could not read mean_delta_global.json. Top-level keys: "
        f"{sorted(payload)[:12]}"
    )


@dataclass
class DecoderBundle:
    module: Any
    genes: list[str]
    gene_index: dict[str, int]
    mean_delta_global: np.ndarray
    input_dim: int
    cell_line: str | None = None
    cell_line_id: str | None = None


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
@dataclass
class CellGemmaEngine:
    dataset: str = DEFAULT_DATASET
    model_id: str = MODEL_ID
    load_in_4bit: bool = bool(int(os.environ.get("CELLGEMMA_4BIT", "0")))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    tokenizer: Any = None
    model: Any = None
    decoders: dict[str, DecoderBundle] = field(default_factory=dict)
    controls: dict[str, Any] | None = None
    load_error: str | None = None

    # ---------------- lifecycle ---------------- #
    @property
    def ready(self) -> bool:
        return self.model is not None

    def gpu_info(self) -> dict[str, Any]:
        try:
            import torch
        except Exception:
            return {"available": False, "reason": "torch not installed"}
        if not torch.cuda.is_available():
            return {"available": False, "reason": "no CUDA device"}
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        return {
            "available": True,
            "name": props.name,
            "total_gb": round(total / 1e9, 2),
            "free_gb": round(free / 1e9, 2),
            "torch": torch.__version__,
        }

    def load(self) -> None:
        """Load tokenizer + weights. Safe to call repeatedly."""
        with self._lock:
            if self.model is not None:
                return
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer

                kwargs: dict[str, Any] = {"device_map": "auto"}
                if self.load_in_4bit:
                    from transformers import BitsAndBytesConfig

                    kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_quant_type="nf4",
                    )
                else:
                    kwargs["dtype"] = torch.bfloat16

                log.info("loading %s (%s)", self.model_id, "4bit" if self.load_in_4bit else "bf16")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
                self.model.eval()
                self.load_error = None
            except Exception as exc:  # pragma: no cover - environment dependent
                self.load_error = f"{type(exc).__name__}: {exc}"
                log.exception("CellGemma load failed")
                raise

    # ---------------- repo assets ---------------- #
    def _hf_json(self, filename: str) -> Any:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(self.model_id, filename)
        with open(path) as fh:
            return json.load(fh)

    def _load_controls(self) -> Any:
        if self.controls is None:
            self.controls = self._hf_json("controls_sample.json")
            if isinstance(self.controls, dict):
                log.info("controls_sample.json top-level keys: %s", sorted(self.controls)[:30])
        return self.controls

    def controls_for(self, name: str) -> dict[str, Any]:
        """
        Find a dataset's control cells.

        The released controls_sample.json is keyed by dataset, but the exact
        spelling varies ("l1000", "L1000", "lincs_l1000", sometimes nested under
        a wrapper). Resolve it tolerantly, and when nothing matches say what the
        file actually contains rather than raising a bare KeyError.
        """
        data = self._load_controls()
        if not isinstance(data, dict):
            raise TypeError(f"controls_sample.json is a {type(data).__name__}, expected an object")

        def looks_like_entry(v: Any) -> bool:
            return isinstance(v, dict) and "genes" in v and ("cells" in v or "expression" in v)

        if looks_like_entry(data):
            return data                                    # single-dataset file

        want = name.strip().lower().replace("-", "_")
        by_lower = {str(k).strip().lower().replace("-", "_"): v for k, v in data.items()}
        if want in by_lower and looks_like_entry(by_lower[want]):
            return by_lower[want]

        # one level down, e.g. {"datasets": {...}} or {"controls": {...}}
        for key, value in data.items():
            if isinstance(value, dict) and not looks_like_entry(value):
                nested = {str(k).strip().lower().replace("-", "_"): v for k, v in value.items()}
                if want in nested and looks_like_entry(nested[want]):
                    log.info("resolved dataset %r under %r", name, key)
                    return nested[want]

        # substring match, e.g. "l1000" inside "lincs_l1000"
        for key, value in by_lower.items():
            if looks_like_entry(value) and (want in key or key in want):
                log.info("resolved dataset %r as %r", name, key)
                return value

        available = sorted(data)[:40]
        raise KeyError(
            f"No control cells for dataset {name!r} in controls_sample.json. "
            f"Top-level keys present: {available}. "
            f"Set CELLGEMMA_DATASET to one of those, or pass dataset=... ."
        )

    def decoder(self, dataset: str | None = None) -> DecoderBundle:
        name = dataset or self.dataset
        if name in self.decoders:
            return self.decoders[name]

        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        mdg = self._hf_json(f"decoders/{name}/mean_delta_global.json")
        weights = load_file(hf_hub_download(self.model_id, f"decoders/{name}/model.safetensors"))

        module, input_dim = _build_decoder_module(weights)
        module.load_state_dict(weights, strict=True)
        module.eval()
        if torch.cuda.is_available():
            module = module.cuda()

        controls = self.controls_for(name)
        genes = [g.upper() for g in controls["genes"]]
        mean_vec = _resolve_mean_delta(mdg, genes)
        bundle = DecoderBundle(
            module=module,
            genes=genes,
            gene_index={g: i for i, g in enumerate(genes)},
            mean_delta_global=mean_vec,
            input_dim=input_dim,
            cell_line=controls.get("cell_line"),
            cell_line_id=controls.get("cell_line_id"),
        )
        self.decoders[name] = bundle
        return bundle

    def control_cell(
        self, dataset: str | None = None, cell_index: int = 0
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return a control cell's expression vector and its metadata.

        The released control cells carry a `prompt_sentence`: the ranked gene
        list the model was trained to read. Use it verbatim when it is there,
        rather than re-deriving one from the expression vector.
        """
        name = dataset or self.dataset
        controls = self.controls_for(name)
        cells = controls.get("cells")
        if cells is None:                       # single cell stored inline
            return np.asarray(controls["expression"], dtype=np.float32), {}
        cell = cells[cell_index % len(cells)]
        if not isinstance(cell, dict):
            return np.asarray(cell, dtype=np.float32), {}
        meta = {k: v for k, v in cell.items() if k != "expression"}
        return np.asarray(cell["expression"], dtype=np.float32), meta

    # ---------------- prompt ---------------- #
    @staticmethod
    def _rank_sentence(values: np.ndarray, genes: list[str], k: int = TOP_K_SOURCE) -> str:
        order = np.argsort(-values)
        picked = [genes[i] for i in order[:k] if values[i] > 0]
        return " ".join(picked)

    def build_prompt(
        self,
        *,
        compound_name: str,
        smiles: str | None,
        concentration: str,
        control_expr: np.ndarray,
        baseline: np.ndarray,
        genes: list[str],
        cell_context: str | None = None,
        source_sentence: str | None = None,
    ) -> str:
        lines = [f"Drug name: {compound_name}"]
        if smiles:
            lines.append(f"Drug SMILES: {smiles}")
        lines.append(f"Concentration: {concentration}")
        if cell_context:
            lines.append(f"Cell line: {cell_context}")
        perturbation = "\n".join(lines)
        source = source_sentence or self._rank_sentence(control_expr, genes)
        return (
            f"{PREAMBLE}\n\n{perturbation}\n\n"
            f"Source: {source}\n\n"
            f"Mean Global prediction: {self._rank_sentence(baseline, genes)}\n"
            "Target: "
        )

    # ---------------- generation ---------------- #
    def generate(self, prompt: str, max_new_tokens: int = 2048, temperature: float = 0.7) -> str:
        import torch

        text = TURN_TEMPLATE.format(prompt=prompt)
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = self.model.generate(
                **enc,
                do_sample=True,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
            )
        new_tokens = out[0][enc["input_ids"].shape[-1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    @staticmethod
    def parse_genes(text: str, gene_index: dict[str, int]) -> tuple[list[str], list[str]]:
        up: list[str] = []
        down: list[str] = []
        for tok in text.split():
            if tok.startswith("+"):
                sym = tok[1:].upper()
                if sym in gene_index:
                    up.append(sym)
            elif tok.startswith("-"):
                sym = tok[1:].upper()
                if sym in gene_index:
                    down.append(sym)
        return up, down

    def reconstruct(
        self,
        *,
        up: list[str],
        down: list[str],
        baseline: np.ndarray,
        control_expr: np.ndarray,
        bundle: DecoderBundle,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ranked gene list -> continuous expression + log-fold-change."""
        import torch

        ranked = [(g, 1.0) for g in up] + [(g, 0.0) for g in down]
        delta = np.zeros_like(baseline)
        if not ranked:
            return baseline.copy(), np.zeros_like(baseline)

        n_up, n_down = float(len(up)), float(len(down))
        idx = np.array([bundle.gene_index[g] for g, _ in ranked], dtype=np.int64)
        feats = np.zeros((len(ranked), bundle.input_dim), dtype=np.float32)
        for row, (gene, is_up) in enumerate(ranked):
            gi = bundle.gene_index[gene]
            feats[row, 0] = is_up
            feats[row, 1] = float(row)
            feats[row, 2] = n_up
            feats[row, 3] = n_down
            feats[row, 4] = baseline[gi]
            feats[row, -1] = 1.0  # mean_global residual task

        device = next(bundle.module.parameters()).device
        f = torch.as_tensor(feats, device=device)
        ctrl = torch.as_tensor(baseline[idx], device=device)
        with torch.inference_mode():
            pred = bundle.module(f, ctrl).float().cpu().numpy()

        delta[idx] = pred
        expression = np.maximum(baseline + delta, 0.0)
        lfc = expression - control_expr
        return expression, lfc

    # ---------------- public API ---------------- #
    def predict(
        self,
        *,
        compound_name: str,
        smiles: str | None = None,
        concentration: str = "1.0 uM",
        dataset: str | None = None,
        cell_context: str | None = None,
        cell_index: int = 0,
        max_new_tokens: int = 2048,
    ) -> dict[str, Any]:
        if not self.ready:
            self.load()
        bundle = self.decoder(dataset)
        control_expr, cell_meta = self.control_cell(dataset, cell_index)
        baseline = np.maximum(control_expr + bundle.mean_delta_global, 0.0)

        # The control cells that ship with the model fix the cell line. Asking
        # for another context does not change what is simulated, so say so
        # rather than let the caller believe their request was honoured.
        simulated_line = bundle.cell_line
        mismatch = None
        if cell_context and simulated_line and cell_context.strip().upper() != simulated_line.upper():
            mismatch = (
                f"Requested cell context {cell_context!r}, but the control cells shipped "
                f"for dataset {dataset or self.dataset!r} are {simulated_line}. The "
                f"prediction is in {simulated_line}, not {cell_context}."
            )
            log.warning(mismatch)

        prompt = self.build_prompt(
            compound_name=compound_name,
            smiles=smiles,
            concentration=concentration,
            control_expr=control_expr,
            baseline=baseline,
            genes=bundle.genes,
            cell_context=simulated_line or cell_context,
            source_sentence=cell_meta.get("prompt_sentence"),
        )
        raw = self.generate(prompt, max_new_tokens=max_new_tokens)
        up, down = self.parse_genes(raw, bundle.gene_index)
        expression, lfc = self.reconstruct(
            up=up, down=down, baseline=baseline, control_expr=control_expr, bundle=bundle
        )

        order = np.argsort(-lfc)
        top_up = [
            {"gene": bundle.genes[i], "lfc": round(float(lfc[i]), 4)}
            for i in order[:25]
            if lfc[i] > 0
        ]
        top_down = [
            {"gene": bundle.genes[i], "lfc": round(float(lfc[i]), 4)}
            for i in order[::-1][:25]
            if lfc[i] < 0
        ]
        return {
            "model": self.model_id,
            "dataset": dataset or self.dataset,
            "cell_line_simulated": simulated_line,
            "cell_line_id": bundle.cell_line_id,
            "cell_context_requested": cell_context,
            "cell_context_warning": mismatch,
            "control_cell_id": cell_meta.get("cell_id"),
            "used_model_prompt_sentence": bool(cell_meta.get("prompt_sentence")),
            "n_genes_called": len(up) + len(down),
            "raw_model_output_head": raw[:600],
            "top_upregulated": top_up,
            "top_downregulated": top_down,
            "expression": expression,
            "lfc": lfc,
            "genes": bundle.genes,
        }
