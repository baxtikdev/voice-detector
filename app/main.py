"""Main FastAPI application entry point."""

import logging
import sys

from fastapi import FastAPI

from .api.routes import health, websocket

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)

# Set our logger level
logger = logging.getLogger("vm-detector")
logger.setLevel(logging.DEBUG)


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

    logger.info("Application initialized")
    return app


app = create_app()
