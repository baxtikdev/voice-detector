"""Application configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    """Application configuration settings."""

    sample_rate_hz: int = 16000
    frame_ms: int = 20
    decision_audio_seconds: float = 1.0  # 1 sek speech kerak
    max_buffer_seconds: float = 3.0
    max_wait_seconds: float = 5.0  # Max time to wait before forcing decision

