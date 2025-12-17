"""FastAPI dependencies for dependency injection."""

from __future__ import annotations

from functools import lru_cache

from ..core.config import AppConfig
from ..models.session import SessionManagerConfig
from ..services.classifier import VoicemailClassifier
from ..services.early_detector import EarlyDetector
from ..services.session_manager import SessionManager
from ..services.vad import VadEngine


@lru_cache()
def get_app_config() -> AppConfig:
    """Get application configuration (cached singleton)."""
    return AppConfig()


@lru_cache()
def get_vad_engine() -> VadEngine:
    """Get VAD engine instance (cached singleton)."""
    return VadEngine()


@lru_cache()
def get_classifier() -> VoicemailClassifier:
    """Get classifier instance (cached singleton)."""
    return VoicemailClassifier()


@lru_cache()
def get_early_detector() -> EarlyDetector:
    """Get early detector instance (cached singleton)."""
    cfg = get_app_config()
    return EarlyDetector(sample_rate=cfg.sample_rate_hz)


@lru_cache()
def get_session_manager() -> SessionManager:
    """Get session manager instance (cached singleton)."""
    cfg = get_app_config()
    session_cfg = SessionManagerConfig(
        sample_rate_hz=cfg.sample_rate_hz,
        frame_ms=cfg.frame_ms,
        decision_audio_seconds=cfg.decision_audio_seconds,
        max_buffer_seconds=cfg.max_buffer_seconds,
        max_wait_seconds=cfg.max_wait_seconds,
    )
    vad = get_vad_engine()
    clf = get_classifier()
    early = get_early_detector()
    return SessionManager(cfg=session_cfg, vad=vad, clf=clf, early_detector=early)

