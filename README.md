# Voice Detector - Human/Voicemail Classification Service

Real-time voice classification service that distinguishes between human speech and voicemail using WebSocket audio streaming.

## Features

- 🎙️ **Real-time Audio Processing**: WebSocket-based audio streaming
- 🔄 **Multi-Call Support**: Handle multiple concurrent calls in a single connection
- 🧠 **VAD (Voice Activity Detection)**: Silero VAD for speech detection
- 🤖 **Classification**: Human vs Voicemail classification
- 🐳 **Docker Ready**: Pre-configured Docker setup
- 🏗️ **Clean Architecture**: Senior-level code structure with separation of concerns

## Quick Start

### Using Docker (Recommended)

```bash
# Build and run
docker-compose up --build

# Or using docker directly
docker build -t voice-detector:latest .
docker run -p 8000:8000 voice-detector:latest
```

### Local Development

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## API Endpoints

### Health Check
```bash
curl http://localhost:8000/health
# Response: {"ok": true}
```

### WebSocket
```
ws://localhost:8000/ws
```

See [API.md](./API.md) for complete WebSocket protocol documentation.

## Project Structure

```
app/
├── __init__.py
├── main.py                    # FastAPI app entry point
├── core/                      # Core configuration
│   ├── __init__.py
│   └── config.py             # AppConfig
├── models/                    # Data models
│   ├── __init__.py
│   ├── protocol.py            # WebSocket message types
│   └── session.py             # CallState, SessionManagerConfig
├── services/                   # Business logic
│   ├── __init__.py
│   ├── vad.py                 # VAD engine (Silero)
│   ├── classifier.py          # Voicemail classifier
│   └── session_manager.py     # Session management
└── api/                       # API layer
    ├── __init__.py
    ├── dependencies.py        # Dependency injection
    └── routes/                # Route handlers
        ├── __init__.py
        ├── health.py          # Health check router
        └── websocket.py       # WebSocket router
```

## WebSocket Protocol

### Quick Example

```javascript
const ws = new WebSocket('ws://localhost:8000/ws');

// Start call
ws.send(JSON.stringify({
  type: "start",
  callId: "call-123",
  codec: "PCM16",
  sampleRate: 16000
}));

// Send audio (binary format: [uint16 callIdLen][callId][audio])
// See API.md for details

// Receive result
ws.onmessage = (event) => {
  const result = JSON.parse(event.data);
  console.log(`${result.callId}: ${result.label} (${result.confidence})`);
};

// Stop call
ws.send(JSON.stringify({
  type: "stop",
  callId: "call-123"
}));
```

For complete protocol documentation, see [API.md](./API.md).

## Configuration

Default settings in `app/core/config.py`:
- `sample_rate_hz`: 16000
- `frame_ms`: 20
- `decision_audio_seconds`: 1.0 (1 second of speech triggers decision)
- `max_buffer_seconds`: 2.0 (ring buffer size)

## Dependencies

- **FastAPI**: Web framework and WebSocket support
- **Uvicorn**: ASGI server
- **PyTorch**: For Silero VAD model
- **NumPy**: Audio buffer manipulation
- **Silero VAD**: Pre-trained voice activity detection model
- **torchaudio**: Audio processing for Silero VAD

## Development

### Code Structure

The project follows clean architecture principles:
- **Core**: Configuration and constants
- **Models**: Data structures and protocol definitions
- **Services**: Business logic (VAD, classification, session management)
- **API**: Route handlers and dependency injection

### Adding New Features

1. **New Service**: Add to `app/services/`
2. **New Route**: Add to `app/api/routes/` and register in `main.py`
3. **New Model**: Add to `app/models/`

## Docker

### Build
```bash
docker build -t voice-detector:latest .
```

### Run
```bash
docker run -p 8000:8000 voice-detector:latest
```

### Docker Compose
```bash
docker-compose up --build
```

The Dockerfile pre-caches the Silero VAD model during build, avoiding SSL issues and reducing startup time.

## Testing

```bash
# Health check
curl http://localhost:8000/health

# WebSocket test (using wscat)
npm install -g wscat
wscat -c ws://localhost:8000/ws
```

## Known Limitations

- [ ] Codec decoding: Currently assumes PCM16LE. Need to decode OPUS/PCMU if received
- [ ] ONNX Classifier: Currently uses placeholder heuristic. Need real ONNX model
- [ ] Error recovery: Enhanced error recovery and logging
- [ ] Metrics: Add Prometheus/metrics endpoint
- [ ] Rate limiting: WebSocket connection rate limiting

## License

[Your License Here]

## Support

For API documentation, see [API.md](./API.md).

