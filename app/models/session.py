"""Session and call state models."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CallState:
    """State for a single call session."""

    call_id: str
    sample_rate_hz: int
    max_samples: int
    decision_samples: int
    codec: str | None = None

    # Ring buffer (int16 PCM)
    buf: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int16))
    speech_samples: int = 0
    decided: bool = False

    # Lock to keep per-call updates safe
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass(frozen=True)
class SessionManagerConfig:
    """Configuration for session manager."""

    sample_rate_hz: int
    frame_ms: int
    decision_audio_seconds: float
    max_buffer_seconds: float

