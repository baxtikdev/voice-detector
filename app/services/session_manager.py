"""Session management service for handling call sessions."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Dict, Optional

import numpy as np
from fastapi import WebSocket

from ..models.session import CallState, SessionManagerConfig
from .classifier import VoicemailClassifier
from .vad import VadEngine

logger = logging.getLogger("vm-detector")

# Constants
SAMPLE_RATE = 16000


class SessionManager:
    """Manages call sessions and audio processing."""

    def __init__(
        self,
        cfg: SessionManagerConfig,
        vad: VadEngine,
        clf: VoicemailClassifier,
    ) -> None:
        self.cfg = cfg
        self.vad = vad
        self.clf = clf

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

        async with state.lock:
            if state.decided:
                return

            # Append to buffer
            state.append_audio(chunk)
            state.total_samples += chunk.size

            # VAD in threadpool
            speech_prob = await asyncio.to_thread(
                self.vad.speech_probability, chunk, state.sample_rate_hz
            )

            logger.debug(
                "VAD: callId=%s, prob=%.2f, speech=%d/%d, elapsed=%.2fs",
                state.call_id,
                speech_prob,
                state.speech_samples,
                state.decision_samples,
                state.elapsed_seconds(),
            )

            # Count speech
            if speech_prob >= 0.5:
                state.speech_samples += chunk.size

            # Decision? Use the new should_decide method
            if state.should_decide():
                state.decided = True
                audio_for_model = state.get_audio()
                should_classify = True

                if state.speech_samples >= state.decision_samples:
                    decision_reason = "speech_threshold"
                else:
                    decision_reason = "timeout"

                logger.info(
                    "Decision: callId=%s, reason=%s, speech=%d, buffer=%d, elapsed=%.2fs",
                    state.call_id,
                    decision_reason,
                    state.speech_samples,
                    audio_for_model.size,
                    state.elapsed_seconds(),
                )

        # Classify outside lock
        if should_classify and audio_for_model is not None:
            label, confidence = await self.clf.classify_async(
                audio_for_model, state.sample_rate_hz
            )

            result = {
                "callId": state.call_id,
                "label": label,
                "confidence": round(confidence, 3),
            }

            await ws.send_json(result)
            logger.info(
                "Result: callId=%s, label=%s, confidence=%.3f",
                state.call_id,
                label,
                confidence,
            )

    async def close_connection(self, ws: WebSocket) -> None:
        """Clean up all calls for a connection."""
        async with self._global_lock:
            call_ids = self._ws_calls.pop(id(ws), set())

            for call_id in call_ids:
                self._calls.pop(call_id, None)
                self.vad.remove_call(call_id)

        if call_ids:
            logger.info("Connection closed, cleaned %d calls", len(call_ids))
