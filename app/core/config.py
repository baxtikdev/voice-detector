"""Application configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    """Application configuration settings."""

    sample_rate_hz: int = 16000
    frame_ms: int = 20
    decision_audio_seconds: float = 1.0
    max_buffer_seconds: float = 2.0
    max_wait_seconds: float = 2.0  # Max time to wait before forcing decision

