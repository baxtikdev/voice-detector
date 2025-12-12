"""WebSocket endpoint for audio streaming."""

import logging
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ...api.dependencies import get_session_manager

logger = logging.getLogger("vm-detector")
router = APIRouter()


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    """
    WebSocket endpoint for real-time audio processing.

    Supports multiple concurrent calls within a single connection.
    Protocol:
    - Text messages: JSON control messages (start, stop, ping)
    - Binary messages: [uint16 callIdLen BE][callId utf8][audio bytes]
    """
    await ws.accept()
    conn_id = id(ws)
    client_host = ws.client.host if ws.client else "unknown"
    logger.info(
        "ws connected conn_id=%s client=%s",
        conn_id,
        client_host,
    )

    session_manager = get_session_manager()
    message_count = 0
    start_time = time.time()

    try:
        logger.info("ws waiting for messages conn_id=%s", conn_id)
        while True:
            logger.debug("ws waiting for receive conn_id=%s", conn_id)
            msg = await ws.receive()
            message_count += 1

            # Log all messages for debugging
            logger.info(
                "message received conn_id=%s msg_num=%d keys=%s",
                conn_id,
                message_count,
                list(msg.keys()),
            )

            # Check for disconnect message
            if msg.get("type") == "websocket.disconnect":
                code = msg.get("code", 1000)
                reason = msg.get("reason", "Client disconnected")
                logger.info(
                    "ws disconnect received conn_id=%s code=%d reason=%s",
                    conn_id,
                    code,
                    reason,
                )
                duration = time.time() - start_time
                await session_manager.close_connection(ws)
                logger.info(
                    "ws disconnected conn_id=%s duration=%.2fs messages=%d code=%d",
                    conn_id,
                    duration,
                    message_count,
                    code,
                )
                break

            if "text" in msg and msg["text"] is not None:
                logger.info(
                    "text message received conn_id=%s msg_len=%d content=%s",
                    conn_id,
                    len(msg["text"]),
                    msg["text"][:200],
                )
                await session_manager.handle_text(ws, msg["text"])

            elif "bytes" in msg and msg["bytes"] is not None:
                bytes_data = msg["bytes"]
                logger.info(
                    "binary message received conn_id=%s bytes_len=%d first_20_bytes=%s",
                    conn_id,
                    len(bytes_data),
                    bytes_data[:20].hex() if len(bytes_data) >= 20 else bytes_data.hex(),
                )
                await session_manager.handle_bytes(ws, bytes_data)

            else:
                logger.warning(
                    "unexpected message type conn_id=%s keys=%s msg=%s",
                    conn_id,
                    list(msg.keys()),
                    str(msg)[:200],
                )

    except WebSocketDisconnect:
        duration = time.time() - start_time
        logger.info(
            "ws disconnected conn_id=%s duration=%.2fs messages=%d",
            conn_id,
            duration,
            message_count,
        )
        await session_manager.close_connection(ws)

    except Exception as e:
        duration = time.time() - start_time
        logger.exception(
            "ws error conn_id=%s duration=%.2fs messages=%d error=%s",
            conn_id,
            duration,
            message_count,
            str(e),
        )
        await session_manager.close_connection(ws)

