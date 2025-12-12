"""Session management service for handling call sessions."""

from __future__ import annotations

import logging
from typing import Dict

import numpy as np
from fastapi import WebSocket

from ..models.protocol import PingMsg, StartMsg, StopMsg, parse_text_message
from ..models.session import CallState, SessionManagerConfig
from .classifier import VoicemailClassifier
from .vad import VadEngine

logger = logging.getLogger("vm-detector")


class SessionManager:
    """Manages call sessions and audio processing."""

    def __init__(
        self,
        cfg: SessionManagerConfig,
        vad: VadEngine,
        clf: VoicemailClassifier,
    ) -> None:
        """Initialize session manager."""
        self.cfg = cfg
        self.vad = vad
        self.clf = clf

        self._calls: Dict[str, CallState] = {}
        self._ws_calls: Dict[int, set[str]] = {}

    async def handle_text(self, ws: WebSocket, text: str) -> None:
        """Handle text message from WebSocket."""
        try:
            logger.info("parsing text message: %s", text[:200])
            msg = parse_text_message(text)
            logger.info("parsed message type: %s", type(msg).__name__)
            
            if isinstance(msg, StartMsg):
                logger.info(
                    "start message callId=%s codec=%s sampleRate=%s",
                    msg.callId,
                    msg.codec,
                    msg.sampleRate,
                )
                await self._start_call(
                    ws, msg.callId, msg.codec, msg.sampleRate, msg.ts
                )
            elif isinstance(msg, StopMsg):
                logger.info("stop message callId=%s", msg.callId)
                await self._stop_call(ws, msg.callId, msg.ts)
            elif isinstance(msg, PingMsg):
                logger.info("ping message received")
                # Respond to ping with pong
                await ws.send_json({"type": "pong", "ts": msg.ts})
            else:
                # Unknown message type
                logger.warning("Unknown message type: %s", text[:100])
        except Exception as e:
            logger.error("Error handling text message: %s", e, exc_info=True)

    async def handle_bytes(self, ws: WebSocket, payload: bytes) -> None:
        """
        Handle binary audio data from WebSocket.

        Expected format:
        - First 2 bytes: uint16 callId length (big endian)
        - Next N bytes: UTF-8 callId
        - Rest: raw PCM16LE @ sample_rate mono (or codec-encoded bytes)
        """
        if len(payload) < 2:
            logger.warning("Binary message too short: %d bytes", len(payload))
            return

        try:
            call_id_len = int.from_bytes(payload[0:2], "big")
            if len(payload) < 2 + call_id_len:
                logger.warning(
                    "Binary message incomplete: need %d bytes, got %d",
                    2 + call_id_len,
                    len(payload),
                )
                return

            call_id = payload[2 : 2 + call_id_len].decode("utf-8", errors="strict")
            audio_bytes = payload[2 + call_id_len :]

            logger.info(
                "audio received call_id=%s audio_bytes=%d samples=%d",
                call_id,
                len(audio_bytes),
                len(audio_bytes) // 2,
            )

            state = self._calls.get(call_id)
            if not state:
                logger.warning("Audio received for unknown call_id=%s", call_id)
                return

            if state.decided:
                # Already decided, ignore further audio
                logger.debug("Call already decided, ignoring audio: call_id=%s", call_id)
                return

            # TODO: If audio_bytes is PCMU/OPUS, decode to PCM16 here based on state.codec
            # For now assume PCM16 little-endian
            if len(audio_bytes) % 2 != 0:
                logger.warning(
                    "Audio bytes length not even (not PCM16): call_id=%s, len=%d",
                    call_id,
                    len(audio_bytes),
                )
                return

            chunk = np.frombuffer(audio_bytes, dtype=np.int16)

            async with state.lock:
                # Append and trim ring buffer
                state.buf = np.concatenate([state.buf, chunk])
                if state.buf.size > state.max_samples:
                    state.buf = state.buf[-state.max_samples :]

                # VAD gating: count speech samples inside this chunk
                speech_prob = self.vad.speech_probability(chunk)
                logger.info(
                    "VAD result call_id=%s chunk_samples=%d speech_prob=%.3f speech_samples=%d/%d",
                    call_id,
                    chunk.size,
                    speech_prob,
                    state.speech_samples,
                    state.decision_samples,
                )
                if speech_prob >= 0.5:
                    state.speech_samples += chunk.size
                    logger.info(
                        "Speech detected call_id=%s total_speech_samples=%d/%d",
                        call_id,
                        state.speech_samples,
                        state.decision_samples,
                    )

                # Decision condition
                if (
                    not state.decided
                ) and state.speech_samples >= state.decision_samples:
                    state.decided = True
                    audio_for_model = state.buf.copy()
                    logger.info(
                        "Decision triggered: call_id=%s, speech_samples=%d, buffer_samples=%d",
                        call_id,
                        state.speech_samples,
                        state.buf.size,
                    )

            # Classify outside the lock (keep ingestion fast)
            if state.decided:
                label, conf = await self.clf.classify_async(
                    audio_for_model, state.sample_rate_hz
                )
                result = {"callId": call_id, "label": label, "confidence": conf}
                await ws.send_json(result)
                logger.info(
                    "Classification result sent: call_id=%s, label=%s, confidence=%.2f",
                    call_id,
                    label,
                    conf,
                )

        except Exception as e:
            logger.error("Error handling binary message: %s", e, exc_info=True)

    async def _start_call(
        self,
        ws: WebSocket,
        call_id: str,
        codec: str | None,
        sample_rate: int | None,
        ts: int | None,
    ) -> None:
        """Start a new call session."""
        sr = int(sample_rate or self.cfg.sample_rate_hz)
        max_samples = int(self.cfg.max_buffer_seconds * sr)
        decision_samples = int(self.cfg.decision_audio_seconds * sr)

        # If call already exists, log warning but continue
        if call_id in self._calls:
            logger.warning(
                "Call already exists, restarting: call_id=%s", call_id
            )

        self._calls[call_id] = CallState(
            call_id=call_id,
            sample_rate_hz=sr,
            max_samples=max_samples,
            decision_samples=decision_samples,
            codec=codec,
        )
        self._ws_calls.setdefault(id(ws), set()).add(call_id)
        logger.info(
            "call started call_id=%s sr=%s codec=%s ts=%s",
            call_id,
            sr,
            codec,
            ts,
        )

    async def _stop_call(
        self, ws: WebSocket, call_id: str, ts: int | None
    ) -> None:
        """Stop a call session."""
        state = self._calls.pop(call_id, None)
        calls = self._ws_calls.get(id(ws))
        if calls:
            calls.discard(call_id)

        if state:
            logger.info(
                "call stopped call_id=%s decided=%s ts=%s",
                call_id,
                state.decided,
                ts,
            )
        else:
            logger.warning("stop called for unknown call_id=%s", call_id)

    async def close_connection(self, ws: WebSocket) -> None:
        """Close all sessions for a WebSocket connection."""
        call_ids = self._ws_calls.pop(id(ws), set())
        for call_id in call_ids:
            state = self._calls.pop(call_id, None)
            if state:
                logger.info(
                    "cleaned up call on disconnect: call_id=%s decided=%s",
                    call_id,
                    state.decided,
                )
        logger.info("connection closed, cleaned up %d calls", len(call_ids))

