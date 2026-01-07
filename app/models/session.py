"""Session and call state models."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CallState:
    """State for a single call session with pre-allocated ring buffer."""

    call_id: str
    sample_rate_hz: int
    max_samples: int
    decision_samples: int
    max_wait_seconds: float = 5.0  # Max time to wait before forcing decision

    # Pre-allocated ring buffer (int16 PCM)
    _buffer: np.ndarray = field(init=False)
    _write_pos: int = field(default=0, init=False)
    _filled: int = field(default=0, init=False)

    # Speech tracking
    speech_samples: int = 0
    total_samples: int = 0  # Total audio received
    decided: bool = False
    start_time: float = field(default_factory=time.time)

    # VAD probability history for pattern analysis
    vad_probs: list = field(default_factory=list)
    silence_gaps: int = 0  # Number of silence gaps detected

    # Lock for thread safety
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def elapsed_seconds(self) -> float:
        """Get seconds elapsed since call started."""
        return time.time() - self.start_time

    def should_decide(self) -> bool:
        """Check if we should make a decision now."""
        # Minimum audio kerak (1 sek = 16000 samples at 16kHz)
        min_samples = int(1.0 * self.sample_rate_hz)

        # Enough speech detected
        if self.speech_samples >= self.decision_samples:
            return True
        # Timeout reached - faqat yetarli audio bo'lsa
        if self.elapsed_seconds() >= self.max_wait_seconds and self._filled >= min_samples:
            return True
        return False

    def has_enough_audio(self) -> bool:
        """Minimum audio borligini tekshirish."""
        min_samples = int(1.0 * self.sample_rate_hz)  # 1 sek
        return self._filled >= min_samples

    def __post_init__(self) -> None:
        """Initialize pre-allocated buffer."""
        self._buffer = np.zeros(self.max_samples, dtype=np.int16)

    def append_audio(self, chunk: np.ndarray) -> None:
        """Append audio chunk to ring buffer (no memory allocation)."""
        chunk_size = chunk.size
        if chunk_size == 0:
            return

        if chunk_size >= self.max_samples:
            # Chunk larger than buffer - keep last max_samples
            self._buffer[:] = chunk[-self.max_samples:]
            self._write_pos = 0
            self._filled = self.max_samples
            return

        space_to_end = self.max_samples - self._write_pos

        if chunk_size <= space_to_end:
            self._buffer[self._write_pos:self._write_pos + chunk_size] = chunk
            self._write_pos += chunk_size
            if self._write_pos >= self.max_samples:
                self._write_pos = 0
        else:
            # Wrap around
            self._buffer[self._write_pos:] = chunk[:space_to_end]
            remaining = chunk_size - space_to_end
            self._buffer[:remaining] = chunk[space_to_end:]
            self._write_pos = remaining

        self._filled = min(self._filled + chunk_size, self.max_samples)

    def get_audio(self) -> np.ndarray:
        """Get all audio in buffer in correct order."""
        if self._filled == 0:
            return np.zeros((0,), dtype=np.int16)

        if self._filled < self.max_samples:
            return self._buffer[:self._filled].copy()

        if self._write_pos == 0:
            return self._buffer.copy()

        # Reorder: [write_pos:end] + [0:write_pos]
        return np.concatenate([
            self._buffer[self._write_pos:],
            self._buffer[:self._write_pos]
        ])


@dataclass(frozen=True)
class SessionManagerConfig:
    """Configuration for session manager."""

    sample_rate_hz: int = 16000
    frame_ms: int = 20
    decision_audio_seconds: float = 1.0  # 1 sek speech yig'ilganda detect
    max_buffer_seconds: float = 3.0
    max_wait_seconds: float = 5.0  # Max time to wait before forcing decision
