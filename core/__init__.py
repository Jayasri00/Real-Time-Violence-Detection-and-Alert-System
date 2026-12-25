"""Core AI inference, video processing, and real-time statistics package."""

from .model_loader import LoadedModel, load_videomae_model
from .predictor import PredictionResult, ViolencePredictor, sample_forward_frames
from .stats_tracker import CameraStats, StatsTracker
from .stream_manager import CameraConfig, StreamManager
from .video_processor import (
    ClipPrediction,
    IncidentSegment,
    VideoMetadata,
    extract_incident_segments,
    get_video_metadata,
    process_uploaded_video,
)

__all__ = [
    "LoadedModel",
    "load_videomae_model",
    "PredictionResult",
    "ViolencePredictor",
    "sample_forward_frames",
    "CameraStats",
    "StatsTracker",
    "CameraConfig",
    "StreamManager",
    "ClipPrediction",
    "IncidentSegment",
    "VideoMetadata",
    "extract_incident_segments",
    "get_video_metadata",
    "process_uploaded_video",
]
