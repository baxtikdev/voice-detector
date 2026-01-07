#!/usr/bin/env python3
"""Test script for wav2vec voicemail classifier.

Usage:
    python scripts/test_wav2vec.py
    python scripts/test_wav2vec.py --audio path/to/audio.wav
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger(__name__)


def generate_test_audio(duration_sec: float = 2.0, sample_rate: int = 16000) -> np.ndarray:
    """Generate synthetic test audio (silence + noise)."""
    num_samples = int(duration_sec * sample_rate)
    # Generate random noise to simulate audio
    audio = np.random.randn(num_samples).astype(np.float32) * 1000
    return audio.astype(np.int16)


def load_audio_file(path: str, sample_rate: int = 16000) -> np.ndarray:
    """Load audio file and convert to PCM16."""
    try:
        import soundfile as sf
        audio, sr = sf.read(path)

        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)

        # Resample if needed
        if sr != sample_rate:
            from scipy import signal
            num_samples = int(len(audio) * sample_rate / sr)
            audio = signal.resample(audio, num_samples)

        # Convert to int16
        if audio.dtype == np.float32 or audio.dtype == np.float64:
            audio = (audio * 32767).astype(np.int16)

        return audio

    except Exception as e:
        logger.error(f"Failed to load audio: {e}")
        return None


def test_classifier():
    """Test the wav2vec classifier."""
    from app.services.wav2vec_classifier import Wav2VecClassifier

    logger.info("=" * 60)
    logger.info("Testing Wav2Vec Voicemail Classifier")
    logger.info("Model: jakeBland/wav2vec-vm-finetune")
    logger.info("=" * 60)

    # Initialize classifier
    logger.info("\n[1] Loading model...")
    start_time = time.time()
    classifier = Wav2VecClassifier()
    load_time = time.time() - start_time
    logger.info(f"Model loaded in {load_time:.2f}s")
    logger.info(f"Model loaded: {classifier.is_loaded}")

    if not classifier.is_loaded:
        logger.error("Failed to load model!")
        return False

    # Test with synthetic audio
    logger.info("\n[2] Testing with synthetic audio...")

    # Test 1: Random noise (should be uncertain)
    logger.info("\n  Test 1: Random noise")
    noise = generate_test_audio(2.0)
    start = time.time()
    label, conf = classifier.classify(noise, 16000)
    inference_time = time.time() - start
    logger.info(f"  Result: {label} (confidence: {conf:.3f})")
    logger.info(f"  Inference time: {inference_time*1000:.1f}ms")

    # Test 2: Silence (should be uncertain)
    logger.info("\n  Test 2: Silence")
    silence = np.zeros(32000, dtype=np.int16)
    label, conf = classifier.classify(silence, 16000)
    logger.info(f"  Result: {label} (confidence: {conf:.3f})")

    # Test 3: Short audio
    logger.info("\n  Test 3: Short audio (0.5s)")
    short_audio = generate_test_audio(0.5)
    label, conf = classifier.classify(short_audio, 16000)
    logger.info(f"  Result: {label} (confidence: {conf:.3f})")

    # Test 4: Different sample rate
    logger.info("\n  Test 4: 8kHz audio (resampling)")
    audio_8k = generate_test_audio(2.0, sample_rate=8000)
    label, conf = classifier.classify(audio_8k, 8000)
    logger.info(f"  Result: {label} (confidence: {conf:.3f})")

    # Test with details
    logger.info("\n[3] Testing with full details...")
    details = classifier.classify_with_details(noise, 16000)
    logger.info(f"  Label: {details['label']}")
    logger.info(f"  Confidence: {details['confidence']:.3f}")
    logger.info(f"  All scores: {details['all_scores']}")
    logger.info(f"  Audio duration: {details['audio_duration_sec']:.2f}s")

    logger.info("\n" + "=" * 60)
    logger.info("All tests completed!")
    logger.info("=" * 60)

    return True


def test_with_file(audio_path: str):
    """Test classifier with an audio file."""
    from app.services.wav2vec_classifier import Wav2VecClassifier

    logger.info(f"Testing with audio file: {audio_path}")

    # Load audio
    audio = load_audio_file(audio_path)
    if audio is None:
        return False

    logger.info(f"Audio loaded: {len(audio)} samples ({len(audio)/16000:.2f}s)")

    # Initialize classifier
    classifier = Wav2VecClassifier()
    if not classifier.is_loaded:
        logger.error("Failed to load model!")
        return False

    # Classify
    start = time.time()
    details = classifier.classify_with_details(audio, 16000)
    inference_time = time.time() - start

    logger.info("\n" + "=" * 40)
    logger.info("RESULT")
    logger.info("=" * 40)
    logger.info(f"Label: {details['label'].upper()}")
    logger.info(f"Confidence: {details['confidence']*100:.1f}%")
    logger.info(f"Inference time: {inference_time*1000:.1f}ms")
    if details.get('all_scores'):
        logger.info(f"All scores: {details['all_scores']}")
    logger.info("=" * 40)

    return True


def main():
    parser = argparse.ArgumentParser(description="Test wav2vec voicemail classifier")
    parser.add_argument("--audio", type=str, help="Path to audio file to test")
    args = parser.parse_args()

    if args.audio:
        success = test_with_file(args.audio)
    else:
        success = test_classifier()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
