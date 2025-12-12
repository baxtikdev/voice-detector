"""Main FastAPI application entry point."""

from fastapi import FastAPI

from .api.routes import health, websocket


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    app = FastAPI(
        title="Human/Voicemail Detector",
        description="Real-time voice classification service",
        version="1.0.0",
    )

    # Register routers
    app.include_router(health.router)
    app.include_router(websocket.router)

    return app


app = create_app()
