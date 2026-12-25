"""Central configuration module for the Violence Detection & Alert System.

Keeps every tunable parameter, file path, and environment variable in one place
so other modules never hardcode magic numbers or secret credentials.

Reads configuration in priority order:
  1. OS environment variables / local .env file
  2. Streamlit Cloud / HF Spaces secrets (st.secrets), if available
  3. Safe defaults (Dry-Run ON locally/cloud unless explicitly disabled)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# Base directory: violence_detection_system/
BASE_DIR = Path(__file__).resolve().parent.parent

# Load secrets from .env if present (safe no-op if missing)
load_dotenv(BASE_DIR / ".env")


def _get_config_value(key: str, default: str | None = None) -> str | None:
    """Fetch config from OS env / .env first, falling back to st.secrets if present."""
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip() != "":
        return env_val
    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = st.secrets[key]
            if secret_val is not None:
                return str(secret_val)
    except Exception:
        # Running outside Streamlit or no secrets.toml configured
        pass
    return default


def _parse_bool(value: str | None, default: bool) -> bool:
    """Convert common env string values to a boolean."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_phone_list(value: str | None) -> List[str]:
    """Parse a comma-separated list of phone numbers from env."""
    if not value:
        return []
    return [num.strip() for num in value.split(",") if num.strip()]


@dataclass
class Settings:
    """All runtime settings for model inference, video streams, alerts, and storage."""

    # --- Paths ---
    base_dir: Path = BASE_DIR
    assets_dir: Path = BASE_DIR / "assets"
    model_dir: Path = BASE_DIR / "data" / "models" / "videomae"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"
    snapshots_dir: Path = BASE_DIR / "data" / "snapshots"
    history_db_path: Path = BASE_DIR / "data" / "history" / "detections.db"
    eval_plot_path: Path = BASE_DIR / "assets" / "evaluation_results.png"

    # Fallback Hugging Face Hub ID if local fine-tuned model files are absent
    # Override via HF_MODEL_ID env var or st.secrets to point to your own HF repo
    hf_fallback_model_id: str = "Nikeytas/videomae-crime-detector-ultra-v1"

    # --- Model / VideoMAE settings (must match preprocessor_config.json & config.json) ---
    num_frames: int = 16
    image_size: int = 224
    image_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    image_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    label_non_violence: str = "Non-Violence"
    label_violence: str = "Violence"

    # --- Detection & false-alarm protection ---
    violence_threshold: float = 0.75
    warning_threshold: float = 0.50
    smoothing_window: int = 3
    consecutive_alerts_required: int = 2  # Reduces false positives from single noisy clips

    # --- Live stream performance tuning (CPU-friendly defaults) ---
    inference_interval_seconds: float = 1.5  # How often each camera is analyzed
    frame_buffer_size: int = 64  # Bounded deque size per camera (prevents RAM buildup)
    upload_default_stride_seconds: float = 1.0  # Clip step size when scanning uploaded videos
    max_live_cameras: int = 4
    reconnect_delay_seconds: float = 3.0

    # --- Twilio SMS alerts ---
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_from_number: str = ""
    alert_to_numbers: List[str] = field(default_factory=list)
    sms_dry_run: bool = True  # Safe default ON so testing/public demos never spend credits
    sms_cooldown_seconds: int = 60  # Min seconds between SMS alerts per camera

    # --- Optional public deployment protection ---
    # When set (via ADMIN_PASSWORD env/secret), locks Send Test SMS, disabling Dry-Run,
    # and Clear All History on publicly hosted links. Blank locally = unlocked.
    admin_password: str = ""

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.assets_dir,
            self.model_dir,
            self.uploads_dir,
            self.snapshots_dir,
            self.history_db_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def has_local_model(self) -> bool:
        """Check whether the local fine-tuned model weights exist and are non-empty."""
        weights = self.model_dir / "model.safetensors"
        config = self.model_dir / "config.json"
        return weights.exists() and config.exists() and weights.stat().st_size > 1_000_000

    @property
    def has_twilio_credentials(self) -> bool:
        """True when all Twilio credentials needed to send real SMS are configured."""
        return bool(
            self.twilio_account_sid
            and self.twilio_auth_token
            and self.twilio_from_number
        )

    @property
    def is_admin_protected(self) -> bool:
        """True when an optional admin password is set for public deployments."""
        return bool(self.admin_password)


def load_settings() -> Settings:
    """Build a Settings object populated with env / .env / st.secrets overrides."""
    model_path_env = _get_config_value("MODEL_PATH")
    model_dir = Path(model_path_env) if model_path_env else BASE_DIR / "data" / "models" / "videomae"
    if not model_dir.is_absolute():
        model_dir = BASE_DIR / model_dir

    # Prefer evaluation plot inside model dir, fallback to repo-tracked assets/ copy
    model_eval_plot = model_dir / "evaluation_results.png"
    assets_eval_plot = BASE_DIR / "assets" / "evaluation_results.png"
    eval_plot_path = model_eval_plot if model_eval_plot.exists() else assets_eval_plot

    hf_model_id = (
        _get_config_value("HF_MODEL_ID", "Nikeytas/videomae-crime-detector-ultra-v1") or ""
    ).strip()

    settings = Settings(
        model_dir=model_dir,
        eval_plot_path=eval_plot_path,
        hf_fallback_model_id=hf_model_id or "Nikeytas/videomae-crime-detector-ultra-v1",
        violence_threshold=float(_get_config_value("VIOLENCE_THRESHOLD", "0.75") or "0.75"),
        warning_threshold=float(_get_config_value("WARNING_THRESHOLD", "0.50") or "0.50"),
        smoothing_window=int(_get_config_value("SMOOTHING_WINDOW", "3") or "3"),
        consecutive_alerts_required=int(
            _get_config_value("CONSECUTIVE_ALERTS_REQUIRED", "2") or "2"
        ),
        inference_interval_seconds=float(
            _get_config_value("INFERENCE_INTERVAL_SECONDS", "1.5") or "1.5"
        ),
        twilio_account_sid=(_get_config_value("TWILIO_ACCOUNT_SID", "") or "").strip(),
        twilio_auth_token=(_get_config_value("TWILIO_AUTH_TOKEN", "") or "").strip(),
        twilio_from_number=(_get_config_value("TWILIO_PHONE_NUMBER", "") or "").strip(),
        alert_to_numbers=_parse_phone_list(_get_config_value("ALERT_TO_NUMBERS")),
        sms_dry_run=_parse_bool(_get_config_value("SMS_DRY_RUN"), default=True),
        sms_cooldown_seconds=int(_get_config_value("SMS_COOLDOWN_SECONDS", "60") or "60"),
        admin_password=(_get_config_value("ADMIN_PASSWORD", "") or "").strip(),
    )
    settings.ensure_directories()
    return settings
