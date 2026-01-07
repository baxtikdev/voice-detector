"""Human/Voicemail classification using wav2vec2 pre-trained model.

Uses jakeBland/wav2vec-vm-finetune - a fine-tuned model with 98% accuracy.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Literal, Optional, Dict, Any

import numpy as np

Label = Literal["human", "voicemail"]

logger = logging.getLogger("vm-detector")

# Constants
SAMPLE_RATE = 16000
MAX_DURATION_SEC = 2.0  # Model trained on first 2 seconds


class Wav2VecClassifier:
    """Voicemail classifier using wav2vec2 pre-trained model from Hugging Face.

    Model: jakeBland/wav2vec-vm-finetune
    Accuracy: 98%
    Input: First 2 seconds of audio at 16kHz
    Output: human or voicemail with confidence score
    """

    MODEL_NAME = "jakeBland/wav2vec-vm-finetune"

    # Label mapping (model output -> our labels)
    LABEL_MAP = {
        "voicemail": "voicemail",
        "Voicemail": "voicemail",
        "vm": "voicemail",
        "VM": "voicemail",
        "human": "human",
        "Human": "human",
        "live": "human",
        "Live": "human",
        "LABEL_0": "human",  # Common HF default
        "LABEL_1": "voicemail",
    }

    def __init__(self, model_name: Optional[str] = None, device: str = "auto") -> None:
        """
        Initialize wav2vec classifier.

        Args:
            model_name: Hugging Face model name. Defaults to jakeBland/wav2vec-vm-finetune
            device: Device to use ('cpu', 'cuda', 'mps', 'auto')
        """
        self.model_name = model_name or os.environ.get(
            "VM_WAV2VEC_MODEL", self.MODEL_NAME
        )
        self.device = device
        self.pipeline = None
        self.processor = None
        self.model = None
        self._is_loaded = False

        # Try to load model
        self._load_model()

    def _load_model(self) -> None:
        """Load wav2vec model from Hugging Face."""
        try:
            from transformers import pipeline, AutoFeatureExtractor, AutoModelForAudioClassification
            import torch

            # Determine device
            if self.device == "auto":
                if torch.cuda.is_available():
                    device_id = 0
                elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    device_id = "mps"
                else:
                    device_id = -1  # CPU
            elif self.device == "cuda":
                device_id = 0
            elif self.device == "mps":
                device_id = "mps"
            else:
                device_id = -1  # CPU

            logger.info("Loading wav2vec model: %s (device=%s)", self.model_name, device_id)

            # Load using pipeline for simplicity
            self.pipeline = pipeline(
                "audio-classification",
                model=self.model_name,
                device=device_id,
            )

            self._is_loaded = True
            logger.info("Wav2vec model loaded successfully: %s", self.model_name)

            # Warmup run
            self._warmup()

        except ImportError as e:
            logger.error(
                "transformers not installed. Run: pip install transformers torch torchaudio"
            )
            self._is_loaded = False
        except Exception as e:
            logger.error("Failed to load wav2vec model: %s", e)
            self._is_loaded = False

    def _warmup(self) -> None:
        """Warmup the model with dummy input."""
        try:
            dummy_audio = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)  # 2 seconds
            _ = self.pipeline({"raw": dummy_audio, "sampling_rate": SAMPLE_RATE})
            logger.info("Wav2vec model warmup complete")
        except Exception as e:
            logger.warning("Warmup failed: %s", e)

    def _preprocess_audio(
        self, pcm16: np.ndarray, sample_rate_hz: int
    ) -> np.ndarray:
        """
        Preprocess audio for wav2vec model.

        Args:
            pcm16: int16 PCM audio
            sample_rate_hz: Source sample rate

        Returns:
            float32 audio at 16kHz, max 2 seconds
        """
        # Convert to float32 [-1, 1]
        audio = pcm16.astype(np.float32) / 32768.0

        # Resample if needed
        if sample_rate_hz != SAMPLE_RATE:
            try:
                from scipy import signal
                num_samples = int(len(audio) * SAMPLE_RATE / sample_rate_hz)
                audio = signal.resample(audio, num_samples).astype(np.float32)
            except ImportError:
                # Fallback to linear interpolation
                num_samples = int(len(audio) * SAMPLE_RATE / sample_rate_hz)
                audio = np.interp(
                    np.linspace(0, 1, num_samples),
                    np.linspace(0, 1, len(audio)),
                    audio,
                ).astype(np.float32)

        # Truncate to max 2 seconds (model requirement)
        max_samples = int(MAX_DURATION_SEC * SAMPLE_RATE)
        if len(audio) > max_samples:
            audio = audio[:max_samples]

        # Pad if too short (minimum 0.5 seconds recommended)
        min_samples = int(0.5 * SAMPLE_RATE)
        if len(audio) < min_samples:
            audio = np.pad(audio, (0, min_samples - len(audio)))

        return audio

    def _map_label(self, model_label: str) -> Label:
        """Map model output label to our standard labels."""
        return self.LABEL_MAP.get(model_label, "human")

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
        """
        if not self._is_loaded or self.pipeline is None:
            logger.warning("Model not loaded, returning default")
            return "human", 0.5

        if pcm16.size == 0:
            return "human", 0.5

        try:
            # Preprocess audio
            audio = self._preprocess_audio(pcm16, sample_rate_hz)

            # Run inference (dict format to avoid torchcodec)
            results = self.pipeline({"raw": audio, "sampling_rate": SAMPLE_RATE})

            # Parse results - pipeline returns list of dicts
            # [{"label": "voicemail", "score": 0.98}, {"label": "human", "score": 0.02}]
            if not results:
                return "human", 0.5

            # Find best result
            best_result = max(results, key=lambda x: x.get("score", 0))
            model_label = best_result.get("label", "human")
            confidence = float(best_result.get("score", 0.5))

            # Map to our labels
            label = self._map_label(model_label)

            logger.debug(
                "Wav2vec classification: raw=%s -> %s (conf=%.3f)",
                model_label, label, confidence
            )

            return label, confidence

        except Exception as e:
            logger.error("Wav2vec inference error: %s", e, exc_info=True)
            return "human", 0.5

    def classify_with_details(
        self, pcm16: np.ndarray, sample_rate_hz: int
    ) -> Dict[str, Any]:
        """
        Classify with full details for debugging.

        Returns dict with all scores and metadata.
        """
        if not self._is_loaded or self.pipeline is None:
            return {
                "label": "human",
                "confidence": 0.5,
                "all_scores": {},
                "error": "Model not loaded"
            }

        try:
            audio = self._preprocess_audio(pcm16, sample_rate_hz)
            results = self.pipeline({"raw": audio, "sampling_rate": SAMPLE_RATE})

            # Build all scores dict
            all_scores = {
                self._map_label(r["label"]): r["score"]
                for r in results
            }

            best_result = max(results, key=lambda x: x.get("score", 0))
            label = self._map_label(best_result["label"])
            confidence = best_result["score"]

            return {
                "label": label,
                "confidence": confidence,
                "all_scores": all_scores,
                "raw_results": results,
                "audio_duration_sec": len(audio) / SAMPLE_RATE,
            }

        except Exception as e:
            return {
                "label": "human",
                "confidence": 0.5,
                "all_scores": {},
                "error": str(e)
            }

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._is_loaded
