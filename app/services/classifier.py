"""Human/Voicemail classification service."""

from __future__ import annotations

import asyncio
from typing import Literal

import numpy as np

Label = Literal["human", "voicemail"]


class VoicemailClassifier:
    """Classifier for distinguishing human speech from voicemail."""

    def __init__(self) -> None:
        """Initialize classifier."""
        # TODO: Load ONNX model with onnxruntime, warm-up, set threads, etc.

    async def classify_async(
        self, pcm16: np.ndarray, sample_rate_hz: int
    ) -> tuple[Label, float]:
        """
        Classify audio asynchronously.

        Args:
            pcm16: int16 mono PCM audio
            sample_rate_hz: Sample rate in Hz

        Returns:
            Tuple of (label, confidence)
        """
        # Run in threadpool to keep event loop responsive
        return await asyncio.to_thread(self.classify, pcm16, sample_rate_hz)

    def classify(
        self, pcm16: np.ndarray, sample_rate_hz: int
    ) -> tuple[Label, float]:
        """
        Classify audio synchronously.

        Args:
            pcm16: int16 mono PCM audio
            sample_rate_hz: Sample rate in Hz

        Returns:
            Tuple of (label, confidence)

        Note:
            This is a placeholder implementation. Replace with ONNX inference.
        """
        # TODO: Extract features (e.g., log-mel) and run ONNX inference
        # Placeholder heuristic (do NOT use in production)
        seconds = pcm16.size / max(sample_rate_hz, 1)
        if seconds < 0.6:
            return "human", 0.55
        return "voicemail", 0.55

