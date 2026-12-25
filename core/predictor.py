"""Clip-level violence classification using VideoMAE.

Fixes from the original prototype:
- Samples 16 FORWARD-ordered frames evenly across the input buffer (no backwards
  mirror padding that destroys motion direction).
- Uses torch.inference_mode() for lower memory & faster CPU/GPU execution.
- Uses a threading.Lock so multiple live cameras safely share ONE model in memory.
- Returns a structured PredictionResult (label, violence probability, confidence,
  both class scores, and latency in milliseconds).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from config.settings import Settings
from core.model_loader import LoadedModel


@dataclass
class PredictionResult:
    """Structured result for a single 16-frame video clip."""

    label: str
    violence_score: float  # Probability of class 1 (violence) in [0, 1]
    non_violence_score: float  # Probability of class 0 (non_violence) in [0, 1]
    confidence: float  # Probability of the predicted class in [0, 1]
    latency_ms: float
    is_violence: bool
    is_demo: bool = False


def sample_forward_frames(frames: Sequence[np.ndarray], target_count: int = 16) -> list[np.ndarray]:
    """Select ``target_count`` frames in strictly forward chronological order.

    - If more than ``target_count`` frames are provided, evenly spaced indices
      cover the full clip from start to end.
    - If fewer frames are provided (e.g., very end of a short video), repeat
      selected indices in forward order rather than reversing time.
    """
    if not frames:
        raise ValueError("Cannot sample frames from an empty sequence.")

    num_input = len(frames)
    if num_input == target_count:
        return list(frames)

    indices = np.linspace(0, num_input - 1, num=target_count)
    indices = np.round(indices).astype(int)
    indices = np.clip(indices, 0, num_input - 1)
    return [frames[int(i)] for i in indices]


def _resize_shortest_edge_and_center_crop(
    frame_rgb: np.ndarray,
    size: int = 224,
) -> np.ndarray:
    """Resize preserving aspect ratio so shortest edge == ``size``, then center-crop.

    Matches Hugging Face VideoMAEImageProcessor (preprocessor_config.json):
      do_resize=True, size.shortest_edge=224, do_center_crop=True, crop_size=224x224,
      resample=2 (bilinear).
    Avoids squashing portrait phone videos (e.g. 720x1280) into 224x224 blobs.
    """
    h, w = frame_rgb.shape[:2]
    if h == size and w == size:
        return frame_rgb

    if h < w:
        new_h = size
        new_w = max(size, int(round(w * (size / h))))
    else:
        new_w = size
        new_h = max(size, int(round(h * (size / w))))

    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top = (new_h - size) // 2
    left = (new_w - size) // 2
    return resized[top : top + size, left : left + size]


def preprocess_clip(
    frames: Sequence[np.ndarray],
    num_frames: int = 16,
    image_size: int = 224,
    image_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    image_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Prepare a clip into VideoMAE tensor layout: (1, num_frames, 3, H, W).

    Matches Hugging Face VideoMAEImageProcessor exactly:
      BGR->RGB, shortest-edge resize to 224, center-crop 224x224,
      rescale /255, ImageNet mean/std normalization.
    """
    sampled = sample_forward_frames(frames, target_count=num_frames)
    mean = np.asarray(image_mean, dtype=np.float32)
    std = np.asarray(image_std, dtype=np.float32)

    clip = np.empty((num_frames, image_size, image_size, 3), dtype=np.float32)
    for idx, frame in enumerate(sampled):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cropped = _resize_shortest_edge_and_center_crop(rgb, size=image_size)
        normalized = (cropped.astype(np.float32) / 255.0 - mean) / std
        clip[idx] = normalized

    # (T, H, W, C) -> (1, T, C, H, W)
    return np.transpose(clip, (0, 3, 1, 2))[np.newaxis, ...]


def _compute_demo_score(frames: Sequence[np.ndarray]) -> float:
    """Deterministic motion-energy heuristic used only when running in Demo Mode."""
    if len(frames) < 2:
        return 0.05
    diffs = []
    for prev, curr in zip(frames[:-1], frames[1:]):
        prev_gray = cv2.cvtColor(cv2.resize(prev, (64, 64)), cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(cv2.resize(curr, (64, 64)), cv2.COLOR_BGR2GRAY)
        diffs.append(float(np.mean(np.abs(curr_gray.astype(np.float32) - prev_gray.astype(np.float32)))))
    mean_diff = float(np.mean(diffs))
    # Map motion energy gently into [0.05, 0.92] so demo UI reacts to movement
    return float(np.clip(mean_diff / 40.0, 0.05, 0.92))


class ViolencePredictor:
    """Thread-safe predictor wrapping one shared LoadedModel instance."""

    def __init__(self, loaded_model: LoadedModel, settings: Settings) -> None:
        self.loaded_model = loaded_model
        self.settings = settings
        self._lock = threading.Lock()
        self._violence_class_idx = self._find_violence_index(loaded_model.id2label)

    @staticmethod
    def _find_violence_index(id2label: dict[int, str]) -> int:
        """Identify which output logit corresponds to violence (defaults to 1)."""
        for idx, name in id2label.items():
            lowered = name.lower()
            if "violence" in lowered and "non" not in lowered and "normal" not in lowered:
                return int(idx)
        return 1 if 1 in id2label else max(id2label.keys(), default=0)

    def predict_clip(
        self,
        frames: Sequence[np.ndarray],
        threshold: float | None = None,
    ) -> PredictionResult:
        """Classify a sequence of OpenCV BGR frames as Violence or Non-Violence."""
        active_threshold = (
            self.settings.violence_threshold if threshold is None else float(threshold)
        )
        start = time.perf_counter()

        if self.loaded_model.is_demo or self.loaded_model.model is None:
            violence_score = _compute_demo_score(frames)
            non_violence_score = 1.0 - violence_score
            latency_ms = (time.perf_counter() - start) * 1000.0
            is_violence = violence_score >= active_threshold
            return PredictionResult(
                label=self.settings.label_violence if is_violence else self.settings.label_non_violence,
                violence_score=violence_score,
                non_violence_score=non_violence_score,
                confidence=violence_score if is_violence else non_violence_score,
                latency_ms=latency_ms,
                is_violence=is_violence,
                is_demo=True,
            )

        import torch

        pixel_np = preprocess_clip(
            frames,
            num_frames=self.settings.num_frames,
            image_size=self.settings.image_size,
            image_mean=self.settings.image_mean,
            image_std=self.settings.image_std,
        )
        dtype = torch.float16 if self.loaded_model.device == "cuda" else torch.float32

        with self._lock:
            pixel_values = torch.from_numpy(pixel_np).to(
                device=self.loaded_model.device,
                dtype=dtype,
            )
            with torch.inference_mode():
                outputs = self.loaded_model.model(pixel_values=pixel_values)
                probs = torch.softmax(outputs.logits.float(), dim=-1)[0].cpu().numpy()

        if len(probs) >= 2:
            v_idx = self._violence_class_idx
            nv_idx = 0 if v_idx != 0 else 1
            violence_score = float(np.clip(probs[v_idx], 0.0, 1.0))
            non_violence_score = float(np.clip(probs[nv_idx], 0.0, 1.0))
        else:
            violence_score = float(np.clip(probs[0], 0.0, 1.0))
            non_violence_score = 1.0 - violence_score

        latency_ms = (time.perf_counter() - start) * 1000.0
        is_violence = violence_score >= active_threshold
        label = self.settings.label_violence if is_violence else self.settings.label_non_violence
        confidence = violence_score if is_violence else non_violence_score

        return PredictionResult(
            label=label,
            violence_score=violence_score,
            non_violence_score=non_violence_score,
            confidence=confidence,
            latency_ms=latency_ms,
            is_violence=is_violence,
            is_demo=False,
        )
