"""FastAPI application entry point for the AI Agent Platform.

This is the main API server that handles:
- Chat endpoints (send message, stream responses)
- Session management
- Knowledge base management
- LLM proxy
- Admin endpoints
- Health checks
"""

import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.common.config import settings
from src.common.exceptions import AppException


@asynccontextmanager
async def lifespan(app: FastAPI) -> Any:
    """Application lifespan: startup and shutdown events."""
    # Startup
    # In production, initialize database pool, Redis, etc.
    yield
    # Shutdown
    # Clean up resources


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="AI Agent Platform",
        description="Enterprise AI Agent Platform for Intelligent Customer Service",
        version=settings.app_version,
        docs_url="/api/docs" if settings.debug else None,
        redoc_url="/api/redoc" if settings.debug else None,
        lifespan=lifespan,
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Restrict in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Exception handler
    @app.exception_handler(AppException)
    async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.error_code,
                    "message": exc.message,
                    "detail": exc.detail,
                }
            },
        )

    # Root - redirect to chat UI
    from fastapi.responses import RedirectResponse

    @app.get("/")
    async def root():
        return RedirectResponse(url="/chat")

    # Health check
    @app.get("/health")
    async def health_check():
        return {
            "status": "healthy",
            "version": settings.app_version,
            "timestamp": time.time(),
        }

    # Include routers
    from src.gateway.routes.v1.chat import router as chat_router  # noqa: E402
    from src.gateway.routes.v1.chat_page import router as chat_ui_router  # noqa: E402
    from src.gateway.routes.v1.session import router as session_router  # noqa: E402

    app.include_router(chat_router, prefix="/api/v1")
    app.include_router(chat_ui_router)
    app.include_router(session_router, prefix="/api/v1")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.gateway.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
