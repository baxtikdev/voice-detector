"""Voice Activity Detection service using Silero VAD."""

from __future__ import annotations

import logging

import numpy as np
import torch

logger = logging.getLogger("vm-detector")


class VadEngine:
    """Voice Activity Detection engine using Silero VAD model."""

    def __init__(self, sample_rate_hz: int = 16000) -> None:
        """Initialize VAD engine with Silero model."""
        self.sample_rate_hz = sample_rate_hz
        # Silero VAD requires exact sample counts:
        # - 16kHz: exactly 512 samples
        # - 8kHz: exactly 256 samples
        if sample_rate_hz == 16000:
            self.required_chunk_samples = 512
        elif sample_rate_hz == 8000:
            self.required_chunk_samples = 256
        else:
            # Fallback to calculated minimum
            self.required_chunk_samples = int(sample_rate_hz / 31.25)
        
        self.min_chunk_samples = self.required_chunk_samples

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
            "Silero VAD model loaded successfully (min_chunk=%d samples)",
            self.min_chunk_samples,
        )

    def speech_probability(self, pcm16: np.ndarray) -> float:
        """
        Calculate speech probability for audio chunk.

        Args:
            pcm16: int16 mono PCM audio at sample_rate_hz

        Returns:
            Speech probability in range [0.0, 1.0]
        """
        if pcm16.size == 0:
            return 0.0

        # Check minimum chunk size requirement
        if pcm16.size < self.required_chunk_samples:
            logger.debug(
                "Chunk too short for VAD: %d samples (required=%d), returning 0.0",
                pcm16.size,
                self.required_chunk_samples,
            )
            return 0.0

        try:
            # If chunk is larger than required, split into multiple chunks
            if pcm16.size > self.required_chunk_samples:
                # Split into chunks of required size and average probabilities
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
                
                # Return average probability
                avg_prob = sum(probabilities) / len(probabilities) if probabilities else 0.0
                logger.debug(
                    "Chunk split: %d samples -> %d chunks, avg_prob=%.3f",
                    pcm16.size,
                    num_chunks,
                    avg_prob,
                )
                return float(avg_prob)
            
            # Exact size chunk
            # Silero expects float tensor in range [-1.0, 1.0]
            x = torch.from_numpy(pcm16.astype(np.float32) / 32768.0)
            if x.dim() == 1:
                x = x.unsqueeze(0)

            with torch.no_grad():
                prob = self.model(x, self.sample_rate_hz).item()

            return float(prob)
        except Exception as e:
            logger.warning(
                "VAD error (chunk_size=%d): %s, returning 0.0",
                pcm16.size,
                str(e),
            )
            return 0.0

