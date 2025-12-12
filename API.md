# Voice Detector API Documentation

## Endpoints

### Health Check

```
GET /health
```

**Response:**

```json
{ "ok": true }
```

### WebSocket

```
WS /ws
```

Real-time audio processing endpoint. Supports multiple concurrent calls within a single connection.

## WebSocket Protocol

### Connection

```javascript
const ws = new WebSocket("ws://localhost:8000/ws");
```

### Message Types

#### 1. Text Messages (JSON Control)

##### Start Call

```json
{
  "type": "start",
  "callId": "call-123",
  "codec": "PCM16",
  "sampleRate": 16000,
  "ts": 1234567890
}
```

**Fields:**

- `type`: `"start"` (required)
- `callId`: Unique call identifier (required)
- `codec`: Audio codec name, e.g., `"PCM16"`, `"PCMU"`, `"OPUS"` (optional)
- `sampleRate`: Sample rate in Hz, e.g., `8000`, `16000` (optional, defaults to 16000)
- `ts`: Timestamp in milliseconds (optional)

##### Stop Call

```json
{
  "type": "stop",
  "callId": "call-123",
  "ts": 1234567890
}
```

**Fields:**

- `type`: `"stop"` (required)
- `callId`: Call identifier to stop (required)
- `ts`: Timestamp in milliseconds (optional)

##### Ping (Keepalive)

```json
{
  "type": "ping",
  "ts": 1234567890
}
```

**Response:**

```json
{
  "type": "pong",
  "ts": 1234567890
}
```

#### 2. Binary Messages (Audio Data)

**Format:**

```
[uint16 callIdLen BE][callId utf8 bytes][audio bytes ...]
```

**Structure:**

- **Bytes 0-1**: `callId` length as big-endian uint16
- **Bytes 2-(2+callIdLen-1)**: `callId` as UTF-8 string
- **Remaining bytes**: Audio data (PCM16LE mono or codec-encoded)

**Example (JavaScript):**

```javascript
const callId = "call-123";
const callIdBytes = new TextEncoder().encode(callId);
const callIdLen = callIdBytes.length;

// Create buffer: [2 bytes len][callId][audio]
const buffer = new ArrayBuffer(2 + callIdLen + audioData.length);
const view = new DataView(buffer);

// Write callId length (big-endian)
view.setUint16(0, callIdLen, false);

// Write callId
const uint8View = new Uint8Array(buffer);
uint8View.set(callIdBytes, 2);

// Write audio data
uint8View.set(audioData, 2 + callIdLen);

ws.send(buffer);
```

**Example (Python):**

```python
import struct

call_id = "call-123"
call_id_bytes = call_id.encode("utf-8")
call_id_len = len(call_id_bytes)

# Create buffer: [2 bytes len][callId][audio]
buffer = bytearray()
buffer.extend(struct.pack(">H", call_id_len))  # Big-endian uint16
buffer.extend(call_id_bytes)
buffer.extend(audio_data)

ws.send_bytes(bytes(buffer))
```

### Response Messages

#### Classification Result

```json
{
  "callId": "call-123",
  "label": "human",
  "confidence": 0.85
}
```

**Fields:**

- `callId`: Call identifier
- `label`: Classification result (`"human"` or `"voicemail"`)
- `confidence`: Confidence score (0.0 to 1.0)

**Note:** Result is sent **once** when decision is made. Subsequent audio for the same call is ignored.

## Multi-Call Support

A single WebSocket connection can handle multiple concurrent calls:

```javascript
// Start multiple calls
ws.send(
  JSON.stringify({
    type: "start",
    callId: "call-1",
    codec: "PCM16",
    sampleRate: 16000,
  })
);

ws.send(
  JSON.stringify({
    type: "start",
    callId: "call-2",
    codec: "PCM16",
    sampleRate: 16000,
  })
);

// Send audio for different calls
sendAudio(ws, "call-1", audio1);
sendAudio(ws, "call-2", audio2);

// Stop calls independently
ws.send(JSON.stringify({ type: "stop", callId: "call-1" }));
ws.send(JSON.stringify({ type: "stop", callId: "call-2" }));
```

## Complete Example (JavaScript)

```javascript
const ws = new WebSocket("ws://localhost:8000/ws");

ws.onopen = () => {
  console.log("Connected");

  // Start a call
  ws.send(
    JSON.stringify({
      type: "start",
      callId: "call-123",
      codec: "PCM16",
      sampleRate: 16000,
      ts: Date.now(),
    })
  );
};

ws.onmessage = (event) => {
  if (typeof event.data === "string") {
    const msg = JSON.parse(event.data);

    if (msg.type === "pong") {
      console.log("Pong received");
    } else if (msg.callId) {
      // Classification result
      console.log(`Call ${msg.callId}: ${msg.label} (${msg.confidence})`);
    }
  }
};

// Send audio
function sendAudio(callId, audioBuffer) {
  const callIdBytes = new TextEncoder().encode(callId);
  const callIdLen = callIdBytes.length;

  const buffer = new ArrayBuffer(2 + callIdLen + audioBuffer.length);
  const view = new DataView(buffer);
  view.setUint16(0, callIdLen, false);

  const uint8View = new Uint8Array(buffer);
  uint8View.set(callIdBytes, 2);
  uint8View.set(audioBuffer, 2 + callIdLen);

  ws.send(buffer);
}

// Stop call
ws.send(
  JSON.stringify({
    type: "stop",
    callId: "call-123",
    ts: Date.now(),
  })
);
```

## Complete Example (Python)

```python
import asyncio
import json
import struct
import websockets

async def client():
    uri = "ws://localhost:8000/ws"
    async with websockets.connect(uri) as ws:
        # Start call
        start_msg = {
            "type": "start",
            "callId": "call-123",
            "codec": "PCM16",
            "sampleRate": 16000,
            "ts": int(time.time() * 1000)
        }
        await ws.send(json.dumps(start_msg))

        # Send audio
        call_id = "call-123"
        call_id_bytes = call_id.encode("utf-8")
        call_id_len = len(call_id_bytes)

        buffer = bytearray()
        buffer.extend(struct.pack(">H", call_id_len))
        buffer.extend(call_id_bytes)
        buffer.extend(audio_data)

        await ws.send(buffer)

        # Listen for results
        async for message in ws:
            if isinstance(message, str):
                result = json.loads(message)
                if "callId" in result:
                    print(f"Call {result['callId']}: {result['label']} ({result['confidence']})")

        # Stop call
        stop_msg = {
            "type": "stop",
            "callId": "call-123",
            "ts": int(time.time() * 1000)
        }
        await ws.send(json.dumps(stop_msg))

asyncio.run(client())
```

## Error Handling

- **Unknown callId**: Audio for unknown calls is ignored (logged at debug level)
- **Already decided**: Audio received after decision is ignored (logged at debug level)
- **Connection lost**: All calls for the connection are cleaned up automatically
- **Invalid message**: Errors are logged, connection remains open

## Audio Format

- **Default**: PCM16LE mono
- **Sample rate**: 16000 Hz (configurable per call)
- **Codec support**: Currently assumes PCM16, codec decoding is TODO
- **Minimum chunk size**: 512 samples (32ms @ 16kHz)
  - Smaller chunks will be ignored by VAD (returns 0.0 probability)
  - Recommended: Send chunks of at least 320-640 samples (20-40ms)

## Configuration

Default settings (can be changed in `app/core/config.py`):

- `sample_rate_hz`: 16000
- `frame_ms`: 20
- `decision_audio_seconds`: 1.0 (1 second of speech triggers decision)
- `max_buffer_seconds`: 2.0 (ring buffer size)
