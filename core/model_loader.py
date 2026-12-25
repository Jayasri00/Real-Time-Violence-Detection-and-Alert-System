"""Thread-safe VideoMAE model loader.

Key improvements over the original prototype:
1. Points directly to data/models/videomae/ (fixing the silent wrong-path bug).
2. Validates that model.safetensors is a real weights file, not a Git LFS pointer.
3. Auto-selects CUDA GPU (fp16) when available or CPU (fp32) otherwise.
4. Supports an optional clearly labeled Demo Mode so the UI can be tested before
   heavy dependencies or model weights are available.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any, Optional

from config.settings import Settings

logger = logging.getLogger(__name__)

_MODEL_CACHE_LOCK = threading.Lock()
_CACHED_MODEL: Optional["LoadedModel"] = None


@dataclass
class LoadedModel:
    """Container holding the loaded PyTorch model and metadata about its source."""

    model: Any  # VideoMAEForVideoClassification instance (or None in demo mode)
    device: str  # "cuda" or "cpu"
    source: str  # Human-readable source label for UI
    dtype_label: str  # "float16" or "float32" or "mock"
    id2label: dict[int, str]
    is_demo: bool = False
    error_message: str = ""


def _build_default_id2label(settings: Settings) -> dict[int, str]:
    return {
        0: settings.label_non_violence,
        1: settings.label_violence,
    }


def load_videomae_model(
    settings: Settings,
    force_reload: bool = False,
    allow_demo_fallback: bool = False,
) -> LoadedModel:
    """Load the fine-tuned VideoMAE model exactly once and share it across threads.

    Args:
        settings: Application configuration containing model paths & fallback ID.
        force_reload: Bypass the module cache and reload weights from disk.
        allow_demo_fallback: If True and real loading fails, return a mock demo handle
            instead of raising so the dashboard remains testable.
    """
    global _CACHED_MODEL

    with _MODEL_CACHE_LOCK:
        if _CACHED_MODEL is not None and not force_reload:
            return _CACHED_MODEL

        try:
            import torch
            from transformers import VideoMAEForVideoClassification
        except ImportError as exc:
            if allow_demo_fallback:
                _CACHED_MODEL = LoadedModel(
                    model=None,
                    device="cpu",
                    source="Demo Mode (PyTorch/Transformers not installed)",
                    dtype_label="mock",
                    id2label=_build_default_id2label(settings),
                    is_demo=True,
                    error_message=str(exc),
                )
                return _CACHED_MODEL
            raise RuntimeError(
                "PyTorch and transformers are required to run the VideoMAE model. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.float16 if device == "cuda" else torch.float32
        dtype_label = "float16" if device == "cuda" else "float32"

        candidates: list[tuple[str, str]] = []
        if settings.has_local_model:
            candidates.append(
                (str(settings.model_dir), f"Local fine-tuned RWF-2000 ({settings.model_dir.name})")
            )
        else:
            logger.warning(
                "Local fine-tuned weights missing or invalid at %s; will try Hugging Face Hub.",
                settings.model_dir,
            )

        candidates.append(
            (settings.hf_fallback_model_id, f"Hugging Face Hub ({settings.hf_fallback_model_id})")
        )

        last_error: Optional[Exception] = None
        for model_ref, source_label in candidates:
            try:
                logger.info("Loading VideoMAE from %s on %s (%s)...", model_ref, device, dtype_label)
                model = VideoMAEForVideoClassification.from_pretrained(
                    model_ref,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                )
                model.to(device)
                model.eval()

                raw_id2label = getattr(model.config, "id2label", None) or {}
                id2label = (
                    {int(k): str(v) for k, v in raw_id2label.items()}
                    if raw_id2label
                    else _build_default_id2label(settings)
                )

                _CACHED_MODEL = LoadedModel(
                    model=model,
                    device=device,
                    source=source_label,
                    dtype_label=dtype_label,
                    id2label=id2label,
                    is_demo=False,
                )
                logger.info("VideoMAE loaded successfully from %s", source_label)
                return _CACHED_MODEL
            except Exception as exc:
                last_error = exc
                logger.exception("Failed to load VideoMAE from %s: %s", model_ref, exc)

        if allow_demo_fallback:
            _CACHED_MODEL = LoadedModel(
                model=None,
                device=device,
                source="Demo Mode (Model unavailable)",
                dtype_label="mock",
                id2label=_build_default_id2label(settings),
                is_demo=True,
                error_message=str(last_error or "Unknown load failure"),
            )
            return _CACHED_MODEL

        raise RuntimeError(
            f"Unable to load VideoMAE model from local folder ({settings.model_dir}) "
            f"or Hugging Face Hub ({settings.hf_fallback_model_id}). Last error: {last_error}"
        )


def clear_cached_model() -> None:
    """Release cached model reference (useful for tests or manual reloads)."""
    global _CACHED_MODEL
    with _MODEL_CACHE_LOCK:
        _CACHED_MODEL = None
