"""Twilio SMS alert service with per-camera cooldown, dry-run mode, and async sending.

Key improvements over the original prototype:
- Replaces "only once per session" with a configurable per-camera cooldown timer.
- Runs real Twilio API calls on a background thread so video never freezes.
- Dry-run mode defaults to ON so development/testing never spends SMS credits.
- Supports sending to one or multiple recipient phone numbers cleanly.
- Fixes the previous logging bug where previous_score was overwritten before printing.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional

from config.settings import Settings

logger = logging.getLogger(__name__)


@dataclass
class AlertOutcome:
    """Result of attempting to send an SMS alert."""

    status: str  # "sent" | "simulated" | "cooldown" | "no_recipients" | "no_credentials" | "failed"
    detail: str
    recipients: list[str]
    message: str


class AlertService:
    """Manages SMS alerting via Twilio with cooldown and safe dry-run testing."""

    def __init__(self, settings: Settings) -> None:
        self._lock = threading.Lock()
        self.dry_run: bool = settings.sms_dry_run
        self.cooldown_seconds: int = settings.sms_cooldown_seconds
        self.account_sid: str = settings.twilio_account_sid
        self.auth_token: str = settings.twilio_auth_token
        self.from_number: str = settings.twilio_from_number
        self.to_numbers: list[str] = list(settings.alert_to_numbers)

        # Tracks last alert timestamp per camera_id (monotonic clock)
        self._last_alert_ts: dict[str, float] = {}
        self._client = None
        self._init_client()

    def _init_client(self) -> None:
        """Create a Twilio REST client only when credentials are configured."""
        if not (self.account_sid and self.auth_token):
            self._client = None
            return
        try:
            from twilio.rest import Client

            self._client = Client(self.account_sid, self.auth_token)
            logger.info("Twilio client initialized.")
        except Exception as exc:
            logger.warning("Failed to initialize Twilio client: %s", exc)
            self._client = None

    @property
    def has_credentials(self) -> bool:
        return bool(self._client is not None and self.from_number)

    def update_config(
        self,
        dry_run: Optional[bool] = None,
        cooldown_seconds: Optional[int] = None,
        to_numbers: Optional[list[str]] = None,
    ) -> None:
        """Update runtime alert preferences safely from the Settings page."""
        with self._lock:
            if dry_run is not None:
                self.dry_run = bool(dry_run)
            if cooldown_seconds is not None:
                self.cooldown_seconds = max(5, int(cooldown_seconds))
            if to_numbers is not None:
                self.to_numbers = [n.strip() for n in to_numbers if n.strip()]

    def cooldown_remaining(self, camera_id: str) -> float:
        """Return seconds left before another alert may be sent for ``camera_id``."""
        with self._lock:
            last = self._last_alert_ts.get(camera_id)
            if last is None:
                return 0.0
            elapsed = time.monotonic() - last
            return max(0.0, self.cooldown_seconds - elapsed)

    def can_send(self, camera_id: str) -> bool:
        """True when cooldown has elapsed for this camera."""
        return self.cooldown_remaining(camera_id) <= 0.0

    def build_message(self, camera_name: str, violence_score: float, is_test: bool = False) -> str:
        """Format a concise, actionable SMS message."""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if is_test:
            return f"[TEST ALERT] Violence Detection System SMS check OK at {ts}."
        return (
            f"VIOLENCE ALERT: {camera_name}\n"
            f"Confidence: {violence_score * 100:.1f}%\n"
            f"Time: {ts}\n"
            f"Please check the live dashboard immediately."
        )

    def send_violence_alert(
        self,
        camera_id: str,
        camera_name: str,
        violence_score: float,
        async_send: bool = True,
        on_complete: Optional[Callable[[AlertOutcome], None]] = None,
    ) -> AlertOutcome:
        """Trigger a violence SMS alert respecting per-camera cooldown & dry-run mode."""
        message = self.build_message(camera_name, violence_score)

        with self._lock:
            last = self._last_alert_ts.get(camera_id)
            now = time.monotonic()
            if last is not None and (now - last) < self.cooldown_seconds:
                remaining = self.cooldown_seconds - (now - last)
                return AlertOutcome(
                    status="cooldown",
                    detail=f"Cooldown active ({remaining:.0f}s remaining)",
                    recipients=[],
                    message=message,
                )

            # Reserve cooldown slot immediately to prevent duplicate concurrent sends
            self._last_alert_ts[camera_id] = now
            dry_run = self.dry_run
            recipients = list(self.to_numbers)

        if dry_run:
            outcome = AlertOutcome(
                status="simulated",
                detail="Dry-run mode ON (SMS simulated, no Twilio credits used)",
                recipients=recipients,
                message=message,
            )
            logger.info("[DRY-RUN SMS] %s", message.replace("\n", " | "))
            if on_complete:
                on_complete(outcome)
            return outcome

        if not recipients:
            outcome = AlertOutcome(
                status="no_recipients",
                detail="No recipient phone numbers configured",
                recipients=[],
                message=message,
            )
            if on_complete:
                on_complete(outcome)
            return outcome

        if not self.has_credentials:
            outcome = AlertOutcome(
                status="no_credentials",
                detail="Twilio credentials missing in .env",
                recipients=recipients,
                message=message,
            )
            if on_complete:
                on_complete(outcome)
            return outcome

        if async_send:
            threading.Thread(
                target=self._dispatch_twilio_and_callback,
                args=(recipients, message, on_complete),
                daemon=True,
            ).start()
            return AlertOutcome(
                status="sent",
                detail=f"Sending SMS to {len(recipients)} recipient(s) in background",
                recipients=recipients,
                message=message,
            )

        outcome = self._dispatch_twilio(recipients, message)
        if on_complete:
            on_complete(outcome)
        return outcome

    def send_test_alert(self) -> AlertOutcome:
        """Send a test SMS immediately (ignores cooldown) to verify configuration."""
        message = self.build_message("System Check", 0.0, is_test=True)
        with self._lock:
            dry_run = self.dry_run
            recipients = list(self.to_numbers)

        if dry_run:
            return AlertOutcome(
                status="simulated",
                detail="Dry-run mode ON — disable it in Settings to send a real SMS",
                recipients=recipients,
                message=message,
            )
        if not recipients:
            return AlertOutcome(
                status="no_recipients",
                detail="Add at least one recipient number (with country code, e.g. +91...)",
                recipients=[],
                message=message,
            )
        if not self.has_credentials:
            return AlertOutcome(
                status="no_credentials",
                detail="Fill in TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, and TWILIO_PHONE_NUMBER in .env",
                recipients=recipients,
                message=message,
            )
        return self._dispatch_twilio(recipients, message)

    def _dispatch_twilio_and_callback(
        self,
        recipients: list[str],
        message: str,
        on_complete: Optional[Callable[[AlertOutcome], None]],
    ) -> None:
        outcome = self._dispatch_twilio(recipients, message)
        if on_complete:
            try:
                on_complete(outcome)
            except Exception as exc:
                logger.warning("Alert completion callback failed: %s", exc)

    def _dispatch_twilio(self, recipients: list[str], message: str) -> AlertOutcome:
        sent_count = 0
        errors: list[str] = []
        for number in recipients:
            try:
                msg = self._client.messages.create(
                    body=message,
                    from_=self.from_number,
                    to=number,
                )
                logger.info("SMS sent to %s (SID: %s)", number, msg.sid)
                sent_count += 1
            except Exception as exc:
                logger.error("Failed to send SMS to %s: %s", number, exc)
                errors.append(f"{number}: {exc}")

        if sent_count == len(recipients):
            return AlertOutcome(
                status="sent",
                detail=f"Sent to {sent_count} recipient(s)",
                recipients=recipients,
                message=message,
            )
        if sent_count > 0:
            return AlertOutcome(
                status="sent",
                detail=f"Sent to {sent_count}/{len(recipients)} recipient(s). Errors: {'; '.join(errors)}",
                recipients=recipients,
                message=message,
            )
        return AlertOutcome(
            status="failed",
            detail=f"SMS failed: {'; '.join(errors)}",
            recipients=recipients,
            message=message,
        )

    def reset_cooldowns(self) -> None:
        """Clear cooldown timers for all cameras."""
        with self._lock:
            self._last_alert_ts.clear()
