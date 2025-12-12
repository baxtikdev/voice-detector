"""Human/Voicemail classification service using ONNX model."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Literal, Optional

import numpy as np

Label = Literal["human", "voicemail"]

logger = logging.getLogger("vm-detector")

# Feature extraction constants
N_MELS = 80
N_FFT = 400  # 25ms at 16kHz
HOP_LENGTH = 160  # 10ms at 16kHz
SAMPLE_RATE = 16000
MAX_DURATION_SEC = 2.0  # Max audio length to process
MAX_FRAMES = int(MAX_DURATION_SEC * SAMPLE_RATE / HOP_LENGTH)


def _compute_mel_spectrogram(
    pcm16: np.ndarray,
    sample_rate: int,
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """
    Compute log-mel spectrogram features from audio.

    Args:
        pcm16: int16 PCM audio
        sample_rate: Sample rate in Hz
        n_mels: Number of mel bands
        n_fft: FFT window size
        hop_length: Hop length between frames

    Returns:
        Log-mel spectrogram of shape (n_mels, time_frames)
    """
    # Convert to float32 in range [-1, 1]
    audio = pcm16.astype(np.float32) / 32768.0

    # Resample if needed
    if sample_rate != SAMPLE_RATE:
        new_length = int(len(audio) * SAMPLE_RATE / sample_rate)
        audio = np.interp(
            np.linspace(0, 1, new_length),
            np.linspace(0, 1, len(audio)),
            audio,
        )

    # Truncate to max duration
    max_samples = int(MAX_DURATION_SEC * SAMPLE_RATE)
    if len(audio) > max_samples:
        audio = audio[:max_samples]

    # Pad if too short (at least 1 frame)
    min_samples = n_fft
    if len(audio) < min_samples:
        audio = np.pad(audio, (0, min_samples - len(audio)))

    # Compute STFT manually (no librosa dependency)
    num_frames = 1 + (len(audio) - n_fft) // hop_length
    frames = np.zeros((num_frames, n_fft), dtype=np.float32)

    for i in range(num_frames):
        start = i * hop_length
        frames[i] = audio[start : start + n_fft] * np.hanning(n_fft)

    # FFT
    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2

    # Mel filterbank
    mel_filters = _create_mel_filterbank(n_fft, sample_rate, n_mels)
    mel_spec = np.dot(spectrum, mel_filters.T)

    # Log scale
    mel_spec = np.log(np.maximum(mel_spec, 1e-10))

    # Transpose to (n_mels, time)
    return mel_spec.T.astype(np.float32)


def _create_mel_filterbank(
    n_fft: int, sample_rate: int, n_mels: int
) -> np.ndarray:
    """Create mel filterbank matrix."""
    # Frequency range
    f_min = 0.0
    f_max = sample_rate / 2.0

    # Mel scale conversion
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    # Mel points
    mel_min = hz_to_mel(f_min)
    mel_max = hz_to_mel(f_max)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = np.array([mel_to_hz(m) for m in mel_points])

    # FFT bin frequencies
    fft_bins = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)

    # Create filterbank
    filterbank = np.zeros((n_mels, len(fft_bins)), dtype=np.float32)

    for i in range(n_mels):
        left = hz_points[i]
        center = hz_points[i + 1]
        right = hz_points[i + 2]

        # Rising slope
        rising = (fft_bins - left) / (center - left + 1e-10)
        # Falling slope
        falling = (right - fft_bins) / (right - center + 1e-10)

        filterbank[i] = np.maximum(0, np.minimum(rising, falling))

    return filterbank


class VoicemailClassifier:
    """Classifier for distinguishing human speech from voicemail using ONNX."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        """
        Initialize classifier.

        Args:
            model_path: Path to ONNX model file. If None, uses MODEL_PATH env var
                       or falls back to heuristic classification.
        """
        self.model_path = model_path or os.environ.get("VM_CLASSIFIER_MODEL_PATH")
        self.session = None
        self.input_name: Optional[str] = None
        self.output_name: Optional[str] = None

        if self.model_path and Path(self.model_path).exists():
            self._load_model()
        else:
            logger.warning(
                "No ONNX model found at %s. Using heuristic classifier. "
                "Set VM_CLASSIFIER_MODEL_PATH env var to model file path.",
                self.model_path,
            )

    def _load_model(self) -> None:
        """Load ONNX model."""
        try:
            import onnxruntime as ort

            # Configure for low latency
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )
            sess_options.intra_op_num_threads = 2
            sess_options.inter_op_num_threads = 1

            self.session = ort.InferenceSession(
                self.model_path,
                sess_options,
                providers=["CPUExecutionProvider"],
            )

            # Get input/output names
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name

            # Warmup run
            dummy_input = np.zeros((1, N_MELS, MAX_FRAMES), dtype=np.float32)
            self.session.run([self.output_name], {self.input_name: dummy_input})

            logger.info(
                "ONNX model loaded: %s (input=%s, output=%s)",
                self.model_path,
                self.input_name,
                self.output_name,
            )

        except ImportError:
            logger.error("onnxruntime not installed. Run: pip install onnxruntime")
            self.session = None
        except Exception as e:
            logger.error("Failed to load ONNX model: %s", e)
            self.session = None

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
        if self.session is None:
            return self._heuristic_classify(pcm16, sample_rate_hz)

        try:
            # Extract features
            mel_spec = _compute_mel_spectrogram(pcm16, sample_rate_hz)

            # Pad/truncate to fixed length
            if mel_spec.shape[1] < MAX_FRAMES:
                pad_width = MAX_FRAMES - mel_spec.shape[1]
                mel_spec = np.pad(mel_spec, ((0, 0), (0, pad_width)))
            else:
                mel_spec = mel_spec[:, :MAX_FRAMES]

            # Add batch dimension: (1, n_mels, time)
            features = mel_spec[np.newaxis, :, :]

            # Run inference
            outputs = self.session.run(
                [self.output_name], {self.input_name: features}
            )

            # Assume output is [batch, 2] with [human_prob, voicemail_prob]
            # or [batch, 1] with voicemail probability
            logits = outputs[0][0]

            if len(logits) == 2:
                # Softmax for 2-class output
                probs = np.exp(logits) / np.sum(np.exp(logits))
                human_prob = float(probs[0])
                voicemail_prob = float(probs[1])
            else:
                # Sigmoid for single output (voicemail probability)
                voicemail_prob = float(1.0 / (1.0 + np.exp(-logits[0])))
                human_prob = 1.0 - voicemail_prob

            if human_prob > voicemail_prob:
                return "human", human_prob
            else:
                return "voicemail", voicemail_prob

        except Exception as e:
            logger.error("ONNX inference error: %s, falling back to heuristic", e)
            return self._heuristic_classify(pcm16, sample_rate_hz)

    def _heuristic_classify(
        self, pcm16: np.ndarray, sample_rate_hz: int
    ) -> tuple[Label, float]:
        """
        Heuristic classification based on audio characteristics.

        Voicemail recordings typically have:
        - More consistent energy levels (pre-recorded)
        - Longer continuous speech segments
        - Less variation in pitch

        Human speech typically has:
        - More variable energy (natural speech patterns)
        - Pauses for thinking
        - More pitch variation
        """
        if pcm16.size == 0:
            return "human", 0.5

        audio = pcm16.astype(np.float32)
        duration_sec = len(audio) / sample_rate_hz

        # Energy analysis
        frame_size = int(0.025 * sample_rate_hz)  # 25ms frames
        hop_size = int(0.010 * sample_rate_hz)  # 10ms hop

        if len(audio) < frame_size:
            return "human", 0.6

        # Calculate frame energies
        num_frames = (len(audio) - frame_size) // hop_size + 1
        energies = []
        for i in range(num_frames):
            start = i * hop_size
            frame = audio[start : start + frame_size]
            energy = np.sqrt(np.mean(frame ** 2))
            energies.append(energy)

        energies = np.array(energies)

        if len(energies) < 2:
            return "human", 0.6

        # Coefficient of variation (CV) of energy
        mean_energy = np.mean(energies)
        if mean_energy < 1e-6:
            return "human", 0.6

        energy_cv = np.std(energies) / mean_energy

        # Zero crossing rate variation
        zcr = []
        for i in range(num_frames):
            start = i * hop_size
            frame = audio[start : start + frame_size]
            zc = np.sum(np.abs(np.diff(np.sign(frame)))) / (2 * len(frame))
            zcr.append(zc)

        zcr = np.array(zcr)
        zcr_cv = np.std(zcr) / (np.mean(zcr) + 1e-6)

        # Scoring:
        # - High energy CV and ZCR CV suggests human (more variable)
        # - Low CV suggests voicemail (more consistent/robotic)
        variability_score = (energy_cv + zcr_cv) / 2

        # Thresholds (tunable)
        # Higher variability = more likely human
        if variability_score > 0.8:
            confidence = min(0.95, 0.6 + variability_score * 0.3)
            return "human", confidence
        elif variability_score < 0.3:
            confidence = min(0.95, 0.6 + (1 - variability_score) * 0.3)
            return "voicemail", confidence
        else:
            # Uncertain region - slight bias toward human
            if variability_score > 0.5:
                return "human", 0.55 + (variability_score - 0.5) * 0.2
            else:
                return "voicemail", 0.55 + (0.5 - variability_score) * 0.2

