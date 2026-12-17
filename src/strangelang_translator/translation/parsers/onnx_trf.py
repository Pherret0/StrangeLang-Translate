"""ONNX Runtime acceleration and lazy caching for spaCy's en_core_web_trf encoder."""

from __future__ import annotations

import gc
import logging
import os
from pathlib import Path
import threading
from typing import Any

from spacy.language import Language

_LOGGER = logging.getLogger("strangelang_translator.onnx_trf")
_EXPORT_LOCK = threading.RLock()

_BACKEND_TO_PROVIDER: dict[str, str] = {
    "onnx_dml": "DmlExecutionProvider",
    "onnx_cuda": "CUDAExecutionProvider",
    "onnx_cpu": "CPUExecutionProvider",
}

_PROVIDER_PRIORITY: tuple[tuple[str, str], ...] = (
    ("DmlExecutionProvider", "onnx_dml"),
    ("CUDAExecutionProvider", "onnx_cuda"),
    ("CPUExecutionProvider", "onnx_cpu"),
)


def default_onnx_cache_dir(cache_dir: Path | None = None) -> Path:
    """Resolve the persistent directory for cached exported ONNX transformer graphs."""
    if cache_dir is not None:
        base = cache_dir
    else:
        env_raw = os.environ.get("STRANGELANG_CACHE_DIR", "").strip()
        base = Path(env_raw).expanduser() if env_raw else (Path.home() / ".cache" / "strangelang")
    return base / "onnx"


def resolve_onnx_provider(backend: str, available_providers: list[str]) -> tuple[str | None, str]:
    """Choose an ORT ExecutionProvider name and normalized backend tag."""
    norm = (backend or "auto").strip().lower()
    if norm == "pytorch":
        return None, "pytorch"
    if norm == "auto":
        for ep, label in _PROVIDER_PRIORITY:
            if ep in available_providers:
                return ep, label
        return None, "pytorch"
    target_ep = _BACKEND_TO_PROVIDER.get(norm)
    if target_ep is not None and target_ep in available_providers:
        return target_ep, norm
    return None, "pytorch"


def export_trf_encoder_onnx(nlp: Language, onnx_path: Path) -> Path:
    """Export spaCy CuratedTransformer last-hidden encoder cleanly to FP32 ONNX."""
    import torch

    class _LastHiddenEncoder(torch.nn.Module):
        def __init__(self, curated_transformer: torch.nn.Module) -> None:
            super().__init__()
            self.trf = curated_transformer

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            out = self.trf(input_ids)
            return out.all_outputs[-1]

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = onnx_path.with_name(f"{onnx_path.name}.tmp.{os.getpid()}")

    trf = nlp.get_pipe("transformer")
    pt_layer = next(n for n in trf.model.walk() if getattr(n, "shims", None))
    encoder = pt_layer.shims[0]._model
    encoder.eval()

    wrapper = _LastHiddenEncoder(encoder)
    wrapper.eval()

    dummy_ids = torch.tensor([[0, 133, 2335, 794, 5, 19863, 4, 2, 1, 1]], dtype=torch.long)
    try:
        torch.onnx.export(
            wrapper,
            (dummy_ids,),
            str(tmp_path),
            input_names=["input_ids"],
            output_names=["last_hidden"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "last_hidden": {0: "batch", 1: "seq"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        os.replace(tmp_path, onnx_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return onnx_path


def accelerate_trf_with_onnx(
    nlp: Language,
    model_name: str,
    backend: str = "auto",
    cache_dir: Path | None = None,
) -> str:
    """Patch a loaded spaCy transformer pipeline to execute via ONNX Runtime when available.

    Returns the active execution backend label: ``onnx_dml``, ``onnx_cuda``,
    ``onnx_cpu``, ``pytorch``, or ``cpu`` (for non-transformer pipelines).
    """
    if "transformer" not in nlp.pipe_names:
        return "cpu"

    norm_backend = (backend or "auto").strip().lower()
    if norm_backend == "pytorch":
        return "pytorch"

    try:
        import numpy as np
        import onnxruntime as ort
        from spacy_curated_transformers.models.output import TransformerModelOutput
    except ImportError as exc:
        _LOGGER.info("ONNX Runtime acceleration unavailable (%s); using PyTorch CPU.", exc)
        return "pytorch"

    avail = list(ort.get_available_providers())
    ep_name, active_label = resolve_onnx_provider(norm_backend, avail)
    if ep_name is None:
        if norm_backend != "auto":
            _LOGGER.warning(
                "Requested trf backend '%s' is unavailable (providers=%s); falling back to PyTorch CPU.",
                norm_backend,
                avail,
            )
        return "pytorch"

    version = str(nlp.meta.get("version", "0.0.0")).strip() or "0.0.0"
    safe_model = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in model_name)
    onnx_path = default_onnx_cache_dir(cache_dir) / f"{safe_model}_{version}_encoder.onnx"

    try:
        with _EXPORT_LOCK:
            if not onnx_path.exists() or onnx_path.stat().st_size == 0:
                export_trf_encoder_onnx(nlp, onnx_path)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        if ep_name == "DmlExecutionProvider":
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=[ep_name])
        loaded_providers = session.get_providers()
        if ep_name not in loaded_providers:
            _LOGGER.warning(
                "ONNX provider '%s' not active after session creation (%s); using PyTorch CPU.",
                ep_name,
                loaded_providers,
            )
            return "pytorch"

        in_name = session.get_inputs()[0].name
        out_name = session.get_outputs()[0].name

        trf = nlp.get_pipe("transformer")
        pt_layer = next(n for n in trf.model.walk() if getattr(n, "shims", None))
        convert_kw = getattr(pt_layer.attrs.get("convert_inputs"), "keywords", {}) or {}
        padding_idx = int(convert_kw.get("padding_idx", 1))
        max_seq_len = int(convert_kw.get("max_model_seq_len", 512))

        def _onnx_forward(model: Any, X: Any, is_train: bool = False):
            if not X:
                return TransformerModelOutput(outputs=[], last_layer_only=True), (lambda _dy: [])
            seq_max = max(int(x.size) for x in X)
            if seq_max > max_seq_len:
                raise ValueError(f"Sequence length {seq_max} exceeds {max_seq_len}")
            xt = np.full((len(X), seq_max), padding_idx, dtype=np.int64)
            for i, span in enumerate(X):
                xt[i, : span.shape[0]] = span
            hidden = session.run([out_name], {in_name: xt})[0]
            outputs = [
                [np.ascontiguousarray(hidden[i, : span.shape[0], :], dtype=np.float32)]
                for i, span in enumerate(X)
            ]
            return TransformerModelOutput(outputs=outputs, last_layer_only=True), (lambda _dy: [])

        pt_layer._func = _onnx_forward
        pt_layer.shims.clear()
        gc.collect()
        return active_label
    except (OSError, RuntimeError, ValueError, ImportError, StopIteration, AttributeError) as exc:
        _LOGGER.warning("Failed to initialise ONNX '%s' backend (%s); using PyTorch CPU.", ep_name, exc)
        return "pytorch"
