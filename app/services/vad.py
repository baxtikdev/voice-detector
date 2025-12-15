"""Voice Activity Detection service using Silero VAD."""

from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import torch

logger = logging.getLogger("vm-detector")


def _resample_audio(pcm16: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """
    Simple linear interpolation resampling.

    For production, consider using scipy.signal.resample or torchaudio.
    """
    if orig_sr == target_sr:
        return pcm16

    # Calculate new length
    new_length = int(len(pcm16) * target_sr / orig_sr)
    if new_length == 0:
        return np.zeros((0,), dtype=np.int16)

    # Linear interpolation
    x_old = np.linspace(0, 1, len(pcm16))
    x_new = np.linspace(0, 1, new_length)
    resampled = np.interp(x_new, x_old, pcm16.astype(np.float32))

    return resampled.astype(np.int16)


class VadEngine:
    """Voice Activity Detection engine using Silero VAD model."""

    # Silero VAD only supports 16kHz and 8kHz
    SUPPORTED_SAMPLE_RATE = 16000
    REQUIRED_CHUNK_SAMPLES = 512  # For 16kHz

    def __init__(self) -> None:
        """Initialize VAD engine with Silero model."""
        self.sample_rate_hz = self.SUPPORTED_SAMPLE_RATE
        self.required_chunk_samples = self.REQUIRED_CHUNK_SAMPLES

        # Per-call state tracking for model reset
        self._call_states: Dict[str, bool] = {}
        # Per-call audio buffer for accumulating small chunks
        self._call_buffers: Dict[str, np.ndarray] = {}

        logger.info("Loading Silero VAD model from torch.hub...")
        self.model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
            force_reload=False,
        )
        (
            self.get_speech_timestamps,
            self.save_audio,
            self.read_audio,
            self.VADIterator,
            self.collect_chunks,
        ) = utils
        self.model.eval()
        logger.info(
            "Silero VAD model loaded successfully (sample_rate=%d, chunk_samples=%d)",
            self.sample_rate_hz,
            self.required_chunk_samples,
        )

    def reset_state(self, call_id: str) -> None:
        """Reset VAD model state for a new call."""
        self.model.reset_states()
        self._call_states[call_id] = True
        self._call_buffers[call_id] = np.zeros((0,), dtype=np.int16)
        logger.debug("VAD state reset for call_id=%s", call_id)

    def remove_call(self, call_id: str) -> None:
        """Remove call from tracking."""
        self._call_states.pop(call_id, None)
        self._call_buffers.pop(call_id, None)
        logger.debug("VAD call removed: call_id=%s", call_id)

    def speech_probability(
        self, pcm16: np.ndarray, source_sample_rate: int = 16000, call_id: str = ""
    ) -> float:
        """
        Calculate speech probability for audio chunk.

        Args:
            pcm16: int16 mono PCM audio
            source_sample_rate: Sample rate of input audio
            call_id: Call ID for per-call buffering

        Returns:
            Speech probability in range [0.0, 1.0]
        """
        if pcm16.size == 0:
            return 0.0

        # Resample to VAD's required sample rate if needed
        if source_sample_rate != self.sample_rate_hz:
            pcm16 = _resample_audio(pcm16, source_sample_rate, self.sample_rate_hz)
            if pcm16.size == 0:
                return 0.0

        # Use per-call buffer to accumulate small chunks
        if call_id and call_id in self._call_buffers:
            # Append new audio to buffer
            self._call_buffers[call_id] = np.concatenate([
                self._call_buffers[call_id], pcm16
            ])
            pcm16 = self._call_buffers[call_id]

            # If still not enough, wait for more
            if pcm16.size < self.required_chunk_samples:
                logger.debug(
                    "VAD buffering: call_id=%s, buffer=%d/%d",
                    call_id,
                    pcm16.size,
                    self.required_chunk_samples,
                )
                return 0.0

        # Check minimum chunk size requirement (for calls without buffer)
        if pcm16.size < self.required_chunk_samples:
            logger.debug(
                "Chunk too short for VAD: %d samples (required=%d), returning 0.0",
                pcm16.size,
                self.required_chunk_samples,
            )
            return 0.0

        try:
            # Process as many complete chunks as possible
            num_chunks = pcm16.size // self.required_chunk_samples
            probabilities = []

            for i in range(num_chunks):
                start_idx = i * self.required_chunk_samples
                end_idx = start_idx + self.required_chunk_samples
                chunk = pcm16[start_idx:end_idx]

                # Process each chunk
                x = torch.from_numpy(chunk.astype(np.float32) / 32768.0)
                if x.dim() == 1:
                    x = x.unsqueeze(0)

                with torch.no_grad():
                    prob = self.model(x, self.sample_rate_hz).item()
                    probabilities.append(prob)

            # Keep remaining samples in buffer for next call
            remaining_start = num_chunks * self.required_chunk_samples
            if call_id and call_id in self._call_buffers:
                self._call_buffers[call_id] = pcm16[remaining_start:].copy()

            # Return max probability (more sensitive to speech detection)
            max_prob = max(probabilities) if probabilities else 0.0

            if num_chunks > 1:
                logger.debug(
                    "VAD processed: call_id=%s, chunks=%d, max_prob=%.3f",
                    call_id,
                    num_chunks,
                    max_prob,
                )

            return float(max_prob)

        except Exception as e:
            logger.warning(
                "VAD error (chunk_size=%d): %s, returning 0.0",
                pcm16.size,
                str(e),
            )
            return 0.0

