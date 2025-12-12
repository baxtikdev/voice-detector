"""WebSocket endpoint for audio streaming."""

import logging
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..dependencies import get_session_manager

logger = logging.getLogger("vm-detector")
router = APIRouter()


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    """
    WebSocket endpoint for real-time audio processing.

    Protocol:
    1. Client sends: {"type": "start", "callId": "xxx", "codec": "PCM16", "sampleRate": 16000}
    2. Client sends: Binary audio packets [2B len][callId][PCM16 audio]
    3. Server sends: {"callId": "xxx", "label": "human"|"voicemail", "confidence": 0.85}
    4. Client sends: {"type": "stop", "callId": "xxx"}
    """
    await ws.accept()
    conn_id = id(ws)
    client = ws.client.host if ws.client else "unknown"

    logger.info("WS connected: conn=%s, client=%s", conn_id, client)

    session_manager = get_session_manager()
    msg_count = 0
    start_time = time.time()

    try:
        while True:
            msg = await ws.receive()
            msg_count += 1

            # Disconnect
            if msg.get("type") == "websocket.disconnect":
                break

            # Text (JSON control messages)
            if "text" in msg and msg["text"]:
                await session_manager.handle_text(ws, msg["text"])

            # Binary (audio data)
            elif "bytes" in msg and msg["bytes"]:
                await session_manager.handle_binary(ws, msg["bytes"])

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error("WS error: conn=%s, err=%s", conn_id, e, exc_info=True)
    finally:
        duration = time.time() - start_time
        await session_manager.close_connection(ws)
        logger.info("WS closed: conn=%s, dur=%.1fs, msgs=%d", conn_id, duration, msg_count)
