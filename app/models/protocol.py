"""WebSocket message protocol definitions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal


MsgType = Literal["start", "stop", "ping"]


@dataclass(frozen=True)
class StartMsg:
    """Start call message."""

    type: Literal["start"]
    callId: str
    codec: str | None = None
    sampleRate: int | None = None
    ts: int | None = None


@dataclass(frozen=True)
class StopMsg:
    """Stop call message."""

    type: Literal["stop"]
    callId: str
    ts: int | None = None


@dataclass(frozen=True)
class PingMsg:
    """Ping message for keepalive."""

    type: Literal["ping"]
    ts: int | None = None


def parse_text_message(text: str) -> StartMsg | StopMsg | PingMsg | dict[str, Any]:
    """Parse WebSocket text message into typed message object."""
    obj = json.loads(text)
    msg_type = obj.get("type")

    if msg_type == "start":
        return StartMsg(
            type="start",
            callId=str(obj["callId"]),
            codec=obj.get("codec"),
            sampleRate=obj.get("sampleRate"),
            ts=obj.get("ts"),
        )
    if msg_type == "stop":
        return StopMsg(
            type="stop",
            callId=str(obj["callId"]),
            ts=obj.get("ts"),
        )
    if msg_type == "ping":
        return PingMsg(type="ping", ts=obj.get("ts"))

    return obj

