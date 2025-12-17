"""Early voicemail detection based on acoustic features.

This module provides fast detection for obvious voicemail/human cases
without waiting for the full audio buffer. It analyzes acoustic features
that are language-independent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np

logger = logging.getLogger("vm-detector")

Label = Literal["human", "voicemail"]


@dataclass
class EarlyDetectionResult:
    """Result of early detection analysis."""

    label: Optional[Label]  # None if uncertain
    confidence: float
    reason: str
    features: dict


class EarlyDetector:
    """
    Fast voicemail/human detection based on acoustic features.

    Voicemail characteristics (language-independent):
    - Continuous speech without natural pauses
    - Consistent energy levels (pre-recorded quality)
    - Low pitch variation (monotonous)
    - High signal-to-noise ratio (studio quality)
    - No hesitations ("uh", "um", breath sounds)

    Human characteristics:
    - Natural pauses (thinking, breathing)
    - Variable energy (emotional speech)
    - High pitch variation
    - Background noise (real environment)
    - Hesitations and filler sounds
    """

    # Thresholds (tuned for accuracy)
    ENERGY_CV_VOICEMAIL_THRESHOLD = 0.25  # Low variation = voicemail
    ENERGY_CV_HUMAN_THRESHOLD = 0.6       # High variation = human

    PITCH_STD_VOICEMAIL_THRESHOLD = 15.0  # Low pitch variation = voicemail
    PITCH_STD_HUMAN_THRESHOLD = 40.0      # High pitch variation = human

    PAUSE_RATIO_HUMAN_THRESHOLD = 0.15    # Has pauses = human
    SPEECH_CONTINUITY_VM_THRESHOLD = 0.95 # Very continuous = voicemail

    SNR_VOICEMAIL_THRESHOLD = 25.0        # High SNR = studio quality = voicemail

    MIN_SAMPLES_FOR_DETECTION = 4800      # 300ms at 16kHz

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self.frame_size = int(0.025 * sample_rate)  # 25ms
        self.hop_size = int(0.010 * sample_rate)    # 10ms

    def detect(
        self,
        audio: np.ndarray,
        vad_probs: Optional[list] = None
    ) -> EarlyDetectionResult:
        """
        Attempt early detection based on acoustic features.

        Args:
            audio: PCM16 audio samples
            vad_probs: Optional VAD probability history

        Returns:
            EarlyDetectionResult with label (or None if uncertain)
        """
        if audio.size < self.MIN_SAMPLES_FOR_DETECTION:
            return EarlyDetectionResult(
                label=None,
                confidence=0.0,
                reason="insufficient_audio",
                features={}
            )

        # Extract features
        features = self._extract_features(audio, vad_probs)

        # Decision logic
        return self._make_decision(features)

    def _extract_features(
        self,
        audio: np.ndarray,
        vad_probs: Optional[list] = None
    ) -> dict:
        """Extract acoustic features for classification."""

        audio_float = audio.astype(np.float32)

        # 1. Energy features
        energy_features = self._compute_energy_features(audio_float)

        # 2. Pitch features (simplified F0 estimation)
        pitch_features = self._compute_pitch_features(audio_float)

        # 3. Pause/continuity features
        pause_features = self._compute_pause_features(audio_float, vad_probs)

        # 4. Signal quality features
        quality_features = self._compute_quality_features(audio_float)

        # 5. Spectral features
        spectral_features = self._compute_spectral_features(audio_float)

        return {
            **energy_features,
            **pitch_features,
            **pause_features,
            **quality_features,
            **spectral_features,
        }

    def _compute_energy_features(self, audio: np.ndarray) -> dict:
        """Compute energy-based features."""
        num_frames = (len(audio) - self.frame_size) // self.hop_size + 1

        if num_frames < 2:
            return {"energy_mean": 0, "energy_std": 0, "energy_cv": 0}

        energies = []
        for i in range(num_frames):
            start = i * self.hop_size
            frame = audio[start:start + self.frame_size]
            energy = np.sqrt(np.mean(frame ** 2))
            energies.append(energy)

        energies = np.array(energies)
        mean_energy = np.mean(energies)
        std_energy = np.std(energies)

        # Coefficient of variation
        cv = std_energy / (mean_energy + 1e-10)

        return {
            "energy_mean": float(mean_energy),
            "energy_std": float(std_energy),
            "energy_cv": float(cv),
        }

    def _compute_pitch_features(self, audio: np.ndarray) -> dict:
        """
        Compute pitch-related features using autocorrelation.

        Simplified F0 estimation for speed.
        """
        # Downsample for faster processing
        audio_ds = audio[::2] if len(audio) > 8000 else audio
        sr_ds = self.sample_rate // 2 if len(audio) > 8000 else self.sample_rate

        frame_size = int(0.030 * sr_ds)  # 30ms
        hop_size = int(0.015 * sr_ds)    # 15ms

        min_lag = int(sr_ds / 500)   # 500 Hz max
        max_lag = int(sr_ds / 50)    # 50 Hz min

        num_frames = (len(audio_ds) - frame_size) // hop_size + 1

        if num_frames < 3 or frame_size < max_lag:
            return {"pitch_mean": 0, "pitch_std": 0, "pitch_variation": 0}

        pitches = []
        for i in range(num_frames):
            start = i * hop_size
            frame = audio_ds[start:start + frame_size]

            # Autocorrelation-based pitch detection
            pitch = self._estimate_pitch(frame, sr_ds, min_lag, max_lag)
            if pitch > 0:
                pitches.append(pitch)

        if len(pitches) < 2:
            return {"pitch_mean": 0, "pitch_std": 0, "pitch_variation": 0}

        pitches = np.array(pitches)
        mean_pitch = np.mean(pitches)
        std_pitch = np.std(pitches)

        return {
            "pitch_mean": float(mean_pitch),
            "pitch_std": float(std_pitch),
            "pitch_variation": float(std_pitch / (mean_pitch + 1e-10)),
        }

    def _estimate_pitch(
        self,
        frame: np.ndarray,
        sr: int,
        min_lag: int,
        max_lag: int
    ) -> float:
        """Estimate pitch using autocorrelation."""
        if len(frame) < max_lag:
            return 0.0

        # Normalize
        frame = frame - np.mean(frame)
        if np.max(np.abs(frame)) < 100:  # Too quiet
            return 0.0

        # Autocorrelation
        corr = np.correlate(frame, frame, mode='full')
        corr = corr[len(corr)//2:]

        # Find peak in valid range
        if max_lag >= len(corr):
            max_lag = len(corr) - 1

        search_region = corr[min_lag:max_lag]
        if len(search_region) == 0:
            return 0.0

        peak_idx = np.argmax(search_region) + min_lag

        # Validate peak
        if corr[peak_idx] < 0.3 * corr[0]:  # Weak correlation
            return 0.0

        pitch = sr / peak_idx
        return pitch

    def _compute_pause_features(
        self,
        audio: np.ndarray,
        vad_probs: Optional[list] = None
    ) -> dict:
        """Compute pause and speech continuity features."""

        # Use VAD probs if available
        if vad_probs and len(vad_probs) >= 3:
            probs = np.array(vad_probs)
            speech_ratio = np.mean(probs >= 0.5)

            # Count transitions (speech -> silence)
            transitions = 0
            for i in range(1, len(probs)):
                if probs[i-1] >= 0.5 and probs[i] < 0.3:
                    transitions += 1

            pause_ratio = transitions / len(probs)

            return {
                "speech_ratio": float(speech_ratio),
                "pause_ratio": float(pause_ratio),
                "speech_continuity": float(speech_ratio),
                "num_pauses": transitions,
            }

        # Fallback: energy-based pause detection
        num_frames = (len(audio) - self.frame_size) // self.hop_size + 1

        if num_frames < 3:
            return {
                "speech_ratio": 1.0,
                "pause_ratio": 0.0,
                "speech_continuity": 1.0,
                "num_pauses": 0,
            }

        energies = []
        for i in range(num_frames):
            start = i * self.hop_size
            frame = audio[start:start + self.frame_size]
            energies.append(np.sqrt(np.mean(frame ** 2)))

        energies = np.array(energies)
        threshold = np.mean(energies) * 0.3

        is_speech = energies > threshold
        speech_ratio = np.mean(is_speech)

        # Count pauses
        num_pauses = 0
        for i in range(1, len(is_speech)):
            if is_speech[i-1] and not is_speech[i]:
                num_pauses += 1

        pause_ratio = num_pauses / len(is_speech)

        return {
            "speech_ratio": float(speech_ratio),
            "pause_ratio": float(pause_ratio),
            "speech_continuity": float(speech_ratio),
            "num_pauses": num_pauses,
        }

    def _compute_quality_features(self, audio: np.ndarray) -> dict:
        """Compute signal quality features."""

        # Estimate SNR (signal-to-noise ratio)
        # Use first/last 50ms as noise estimate
        noise_samples = int(0.05 * self.sample_rate)

        if len(audio) < noise_samples * 3:
            return {"snr": 0, "has_clipping": False}

        noise = np.concatenate([audio[:noise_samples], audio[-noise_samples:]])
        signal = audio[noise_samples:-noise_samples]

        noise_power = np.mean(noise ** 2) + 1e-10
        signal_power = np.mean(signal ** 2) + 1e-10

        snr = 10 * np.log10(signal_power / noise_power)

        # Check for clipping (indicates pre-processed audio)
        max_val = np.max(np.abs(audio))
        has_clipping = max_val > 32000  # Near int16 max

        return {
            "snr": float(snr),
            "has_clipping": has_clipping,
        }

    def _compute_spectral_features(self, audio: np.ndarray) -> dict:
        """Compute spectral features."""

        # Use only middle portion for stability
        margin = len(audio) // 10
        if margin > 0:
            audio = audio[margin:-margin]

        if len(audio) < self.frame_size:
            return {"spectral_centroid": 0, "spectral_flatness": 0}

        # Compute spectrum
        spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
        freqs = np.fft.rfftfreq(len(audio), 1.0 / self.sample_rate)

        # Spectral centroid (brightness)
        centroid = np.sum(freqs * spectrum) / (np.sum(spectrum) + 1e-10)

        # Spectral flatness (tonal vs noisy)
        geometric_mean = np.exp(np.mean(np.log(spectrum + 1e-10)))
        arithmetic_mean = np.mean(spectrum) + 1e-10
        flatness = geometric_mean / arithmetic_mean

        return {
            "spectral_centroid": float(centroid),
            "spectral_flatness": float(flatness),
        }

    def _make_decision(self, features: dict) -> EarlyDetectionResult:
        """Make classification decision based on features."""

        score = 0.0  # Positive = human, negative = voicemail
        reasons = []

        # 1. Energy variation
        energy_cv = features.get("energy_cv", 0.5)
        if energy_cv < self.ENERGY_CV_VOICEMAIL_THRESHOLD:
            score -= 0.3
            reasons.append("low_energy_variation")
        elif energy_cv > self.ENERGY_CV_HUMAN_THRESHOLD:
            score += 0.3
            reasons.append("high_energy_variation")

        # 2. Pitch variation
        pitch_std = features.get("pitch_std", 30)
        if pitch_std < self.PITCH_STD_VOICEMAIL_THRESHOLD:
            score -= 0.25
            reasons.append("monotonous_pitch")
        elif pitch_std > self.PITCH_STD_HUMAN_THRESHOLD:
            score += 0.25
            reasons.append("variable_pitch")

        # 3. Speech continuity / pauses
        speech_continuity = features.get("speech_continuity", 0.5)
        num_pauses = features.get("num_pauses", 0)

        if speech_continuity > self.SPEECH_CONTINUITY_VM_THRESHOLD and num_pauses == 0:
            score -= 0.35
            reasons.append("continuous_speech_no_pauses")
        elif num_pauses >= 2:
            score += 0.3
            reasons.append("natural_pauses")
        elif features.get("pause_ratio", 0) > self.PAUSE_RATIO_HUMAN_THRESHOLD:
            score += 0.2
            reasons.append("has_pauses")

        # 4. Signal quality (high SNR = studio = voicemail)
        snr = features.get("snr", 15)
        if snr > self.SNR_VOICEMAIL_THRESHOLD:
            score -= 0.15
            reasons.append("high_snr_studio_quality")
        elif snr < 10:
            score += 0.1
            reasons.append("background_noise")

        # 5. Combined check for obvious voicemail
        if (energy_cv < 0.2 and
            pitch_std < 20 and
            speech_continuity > 0.9 and
            num_pauses == 0):
            score -= 0.3
            reasons.append("all_voicemail_indicators")

        # Make decision
        logger.debug(
            "Early detection: score=%.2f, features=%s, reasons=%s",
            score,
            {k: f"{v:.2f}" if isinstance(v, float) else v
             for k, v in features.items()},
            reasons
        )

        # Strong voicemail signals (lower threshold for early detection)
        if score <= -0.35:
            confidence = min(0.92, 0.75 + abs(score) * 0.4)
            return EarlyDetectionResult(
                label="voicemail",
                confidence=confidence,
                reason=",".join(reasons),
                features=features
            )
        # Strong human signals
        elif score >= 0.4:
            confidence = min(0.90, 0.70 + score * 0.4)
            return EarlyDetectionResult(
                label="human",
                confidence=confidence,
                reason=",".join(reasons),
                features=features
            )
        else:
            # Uncertain - need more data or ONNX model
            return EarlyDetectionResult(
                label=None,
                confidence=abs(score),
                reason="uncertain:" + ",".join(reasons) if reasons else "uncertain",
                features=features
            )
