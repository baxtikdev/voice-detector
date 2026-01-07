"""Session management service for handling call sessions."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Dict, Optional, Union, Protocol, Tuple, Literal

import numpy as np
from fastapi import WebSocket

from ..models.session import CallState, SessionManagerConfig
from .classifier import VoicemailClassifier
from .early_detector import EarlyDetector
from .vad import VadEngine

# Type for classifier (both ONNX and Wav2Vec have same interface)
Label = Literal["human", "voicemail"]


class ClassifierProtocol(Protocol):
    """Protocol for classifier interface."""

    def classify(self, pcm16: np.ndarray, sample_rate_hz: int) -> Tuple[Label, float]:
        ...

logger = logging.getLogger("vm-detector")

# Constants
SAMPLE_RATE = 16000

# Early detection settings
EARLY_DETECTION_MIN_SAMPLES = 4800   # 300ms at 16kHz
EARLY_DETECTION_MAX_SAMPLES = 12800  # 800ms - stop trying early detection after this


class SessionManager:
    """Manages call sessions and audio processing."""

    def __init__(
        self,
        cfg: SessionManagerConfig,
        vad: VadEngine,
        clf: ClassifierProtocol,
        early_detector: Optional[EarlyDetector] = None,
    ) -> None:
        self.cfg = cfg
        self.vad = vad
        self.clf = clf
        self.early_detector = early_detector or EarlyDetector(cfg.sample_rate_hz)

        self._calls: Dict[str, CallState] = {}
        self._ws_calls: Dict[int, set[str]] = {}
        self._global_lock = asyncio.Lock()

    async def handle_text(self, ws: WebSocket, text: str) -> None:
        """
        Handle JSON control messages.

        Start: {"type": "start", "callId": "xxx", "codec": "PCM16", "sampleRate": 16000, "ts": ...}
        Stop:  {"type": "stop", "callId": "xxx", "ts": ...}
        """
        try:
            msg = json.loads(text)
            msg_type = msg.get("type")
            call_id = msg.get("callId")

            if msg_type == "start" and call_id:
                await self._start_call(ws, call_id, msg)

            elif msg_type == "stop" and call_id:
                await self._stop_call(ws, call_id)

            elif msg_type == "ping":
                await ws.send_json({"type": "pong", "ts": msg.get("ts")})

            else:
                logger.warning("Unknown message: %s", text[:100])

        except json.JSONDecodeError as e:
            logger.error("Invalid JSON: %s", e)
        except Exception as e:
            logger.error("Error handling text message: %s", e, exc_info=True)

    async def handle_binary(self, ws: WebSocket, payload: bytes) -> None:
        """
        Handle binary audio data.

        Format:
        [2 bytes: callId length (Big Endian)]
        [N bytes: callId (UTF-8)]
        [M bytes: PCM16LE audio (16kHz, mono)]
        """
        if len(payload) < 3:
            logger.warning("Binary too short: %d bytes", len(payload))
            return

        try:
            # Parse header
            call_id_len = int.from_bytes(payload[0:2], "big")

            if call_id_len == 0 or len(payload) < 2 + call_id_len:
                logger.warning("Invalid callId length: %d", call_id_len)
                return

            call_id = payload[2:2 + call_id_len].decode("utf-8")
            audio_bytes = payload[2 + call_id_len:]

            # Validate
            if len(audio_bytes) < 2 or len(audio_bytes) % 2 != 0:
                logger.warning("Invalid audio: %d bytes", len(audio_bytes))
                return

            # Check if call exists
            state = self._calls.get(call_id)
            if not state:
                logger.warning("Audio for unknown call: %s", call_id)
                return

            # Convert to numpy (PCM16 little-endian)
            chunk = np.frombuffer(audio_bytes, dtype="<i2")

            logger.debug(
                "Audio: callId=%s, samples=%d",
                call_id,
                chunk.size,
            )

            # Process
            await self._process_audio(ws, state, chunk)

        except Exception as e:
            logger.error("Error handling binary: %s", e, exc_info=True)

    async def _start_call(self, ws: WebSocket, call_id: str, msg: dict) -> None:
        """Start a new call session."""
        sample_rate = msg.get("sampleRate", SAMPLE_RATE)
        codec = msg.get("codec", "PCM16")

        async with self._global_lock:
            # Clean up if exists
            if call_id in self._calls:
                logger.warning("Call exists, restarting: %s", call_id)
                self.vad.remove_call(call_id)

            # Create call state
            max_samples = int(self.cfg.max_buffer_seconds * sample_rate)
            decision_samples = int(self.cfg.decision_audio_seconds * sample_rate)

            self._calls[call_id] = CallState(
                call_id=call_id,
                sample_rate_hz=sample_rate,
                max_samples=max_samples,
                decision_samples=decision_samples,
                max_wait_seconds=self.cfg.max_wait_seconds,
            )

            self._ws_calls.setdefault(id(ws), set()).add(call_id)
            self.vad.reset_state(call_id)

        logger.info(
            "Call started: callId=%s, sampleRate=%d, codec=%s",
            call_id,
            sample_rate,
            codec,
        )

    async def _stop_call(self, ws: WebSocket, call_id: str) -> None:
        """Stop a call session."""
        async with self._global_lock:
            state = self._calls.pop(call_id, None)
            self.vad.remove_call(call_id)

            ws_calls = self._ws_calls.get(id(ws))
            if ws_calls:
                ws_calls.discard(call_id)

        if state:
            logger.info("Call stopped: callId=%s, decided=%s", call_id, state.decided)
        else:
            logger.warning("Stop for unknown call: %s", call_id)

    async def _process_audio(
        self, ws: WebSocket, state: CallState, chunk: np.ndarray
    ) -> None:
        """Process audio chunk and classify if ready."""
        audio_for_model: Optional[np.ndarray] = None
        should_classify = False
        decision_reason = ""
        vad_pattern_data = None
        early_result = None

        async with state.lock:
            if state.decided:
                return

            # Append to buffer
            state.append_audio(chunk)
            state.total_samples += chunk.size

            # VAD in threadpool (pass call_id for per-call buffering)
            speech_prob = await asyncio.to_thread(
                self.vad.speech_probability, chunk, state.sample_rate_hz, state.call_id
            )

            # Track VAD probability history for pattern analysis
            if speech_prob > 0:  # Only track when VAD actually processed
                state.vad_probs.append(speech_prob)
                # Detect silence gaps (speech -> silence transition)
                if len(state.vad_probs) >= 2:
                    if state.vad_probs[-2] >= 0.5 and speech_prob < 0.3:
                        state.silence_gaps += 1

            logger.debug(
                "VAD: callId=%s, prob=%.2f, speech=%d/%d, elapsed=%.2fs, gaps=%d",
                state.call_id,
                speech_prob,
                state.speech_samples,
                state.decision_samples,
                state.elapsed_seconds(),
                state.silence_gaps,
            )

            # Count speech
            if speech_prob >= 0.5:
                state.speech_samples += chunk.size

            # === EARLY DETECTION (Stage 1) - DISABLED ===
            # Early detection o'chirilgan - faqat ONNX + VAD ishlatiladi
            # Sabab: acoustic features yetarli emas voicemail aniqlash uchun
            early_result = None
            # if (EARLY_DETECTION_MIN_SAMPLES <= state.total_samples <= EARLY_DETECTION_MAX_SAMPLES
            #     and self.early_detector is not None):
            #
            #     current_audio = state.get_audio()
            #     early_result = await asyncio.to_thread(
            #         self.early_detector.detect,
            #         current_audio,
            #         state.vad_probs.copy() if state.vad_probs else None
            #     )
            #
            #     if early_result.label is not None:
            #         # Early detection successful!
            #         state.decided = True
            #         decision_reason = f"early_detection:{early_result.reason}"
            #
            #         logger.info(
            #             "Early detection: callId=%s, label=%s, confidence=%.3f, reason=%s",
            #             state.call_id,
            #             early_result.label,
            #             early_result.confidence,
            #             early_result.reason,
            #         )

            # === STANDARD DETECTION (Stage 2) ===
            # Decision? Use the new should_decide method
            should_decide_now = state.should_decide()
            logger.debug(
                "Decision check: callId=%s, should_decide=%s, decided=%s, "
                "speech=%d/%d, elapsed=%.2fs, filled=%d",
                state.call_id,
                should_decide_now,
                state.decided,
                state.speech_samples,
                state.decision_samples,
                state.elapsed_seconds(),
                state._filled,
            )
            if not state.decided and should_decide_now:
                state.decided = True
                audio_for_model = state.get_audio()
                should_classify = True
                vad_pattern_data = {
                    "probs": state.vad_probs.copy(),
                    "silence_gaps": state.silence_gaps,
                    "speech_ratio": state.speech_samples / max(state.total_samples, 1),
                }

                if state.speech_samples >= state.decision_samples:
                    decision_reason = "speech_threshold"
                else:
                    decision_reason = "timeout"

                logger.info(
                    "Decision: callId=%s, reason=%s, speech=%d, buffer=%d, elapsed=%.2fs, gaps=%d",
                    state.call_id,
                    decision_reason,
                    state.speech_samples,
                    audio_for_model.size,
                    state.elapsed_seconds(),
                    state.silence_gaps,
                )

        # === SEND RESULT ===
        # Early detection result
        if early_result is not None and early_result.label is not None:
            result = {
                "callId": state.call_id,
                "label": early_result.label,
                "confidence": round(early_result.confidence, 3),
                "detection_type": "early",
                "reason": early_result.reason,
            }

            await ws.send_json(result)
            logger.info(
                "Result (early): callId=%s, label=%s, confidence=%.3f, elapsed=%.3fs",
                state.call_id,
                early_result.label,
                early_result.confidence,
                state.elapsed_seconds(),
            )
            return

        # Standard classification result
        if should_classify and audio_for_model is not None:
            import time
            classify_start = time.time()

            # Use VAD pattern for smarter classification
            label, confidence = self._classify_with_vad_pattern(
                audio_for_model, state.sample_rate_hz, vad_pattern_data
            )

            classify_time_ms = (time.time() - classify_start) * 1000
            total_elapsed = state.elapsed_seconds()

            result = {
                "callId": state.call_id,
                "label": label,
                "confidence": round(confidence, 3),
                "detection_type": "standard",
                "classifyTimeMs": round(classify_time_ms, 1),
                "totalElapsedMs": round(total_elapsed * 1000, 1),
            }

            logger.info(
                "⏱️ Classification: callId=%s, label=%s, conf=%.3f, classify_time=%.1fms, total_elapsed=%.2fs",
                state.call_id,
                label,
                confidence,
                classify_time_ms,
                total_elapsed,
            )
            try:
                await ws.send_json(result)
                logger.info(
                    "✅ Result sent: callId=%s, label=%s",
                    state.call_id,
                    label,
                )
            except Exception as e:
                logger.error(
                    "❌ Failed to send result: callId=%s, error=%s",
                    state.call_id,
                    e,
                )

    def _classify_with_vad_pattern(
        self,
        audio: np.ndarray,
        sample_rate: int,
        vad_data: Optional[dict],
    ) -> tuple:
        """
        Classify using wav2vec model (VAD pattern faqat logging uchun).
        """
        # Doim wav2vec modelni ishlatamiz
        model_label, model_conf = self.clf.classify(audio, sample_rate)

        if vad_data and vad_data.get("probs"):
            probs = np.array(vad_data["probs"])
            logger.info(
                "Classification: label=%s, conf=%.2f, vad_probs=%d, gaps=%d, speech_ratio=%.2f",
                model_label, model_conf, len(probs), vad_data.get("silence_gaps", 0), vad_data.get("speech_ratio", 0)
            )
        else:
            logger.info("Classification: label=%s, conf=%.2f", model_label, model_conf)

        return model_label, model_conf

    async def close_connection(self, ws: WebSocket) -> None:
        """Clean up all calls for a connection."""
        async with self._global_lock:
            call_ids = self._ws_calls.pop(id(ws), set())

            for call_id in call_ids:
                self._calls.pop(call_id, None)
                self.vad.remove_call(call_id)

        if call_ids:
            logger.info("Connection closed, cleaned %d calls", len(call_ids))
