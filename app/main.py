import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from notifier.ai_client import AIClient
from notifier.api import router
from notifier.config import Settings
from notifier.extractor import Extractor
from notifier.logging import configure_logging
from notifier.orchestrator import Orchestrator
from notifier.provider_client import NotifyClient
from notifier.rate_limiter import SlidingWindowLimiter
from notifier.repository import InMemoryRepository
from notifier.retry import backoff_delay, rate_limited_delay

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Build the application. `transport` lets tests replace the provider with a fake."""
    settings = settings or Settings.from_env()
    # At build time rather than in the lifespan, so uvicorn's startup lines are JSON too.
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # One pooled client shared by the AI and notify calls.
        client = httpx.AsyncClient(
            base_url=settings.provider_base_url,
            limits=settings.http_limits(),
            transport=transport,
        )
        repo = InMemoryRepository()
        orchestrator = Orchestrator(
            repo,
            Extractor(
                AIClient(client, settings.provider_api_key, settings.ai_timeout()),
                settings.extraction_max_attempts,
            ),
            NotifyClient(client, settings.provider_api_key, settings.notify_timeout()),
            SlidingWindowLimiter(settings.notify_rate_limit, settings.notify_rate_window),
            extraction_concurrency=settings.extraction_concurrency,
            dispatch_workers=settings.dispatch_workers,
            notify_max_attempts=settings.notify_max_attempts,
            notify_max_rate_limited=settings.notify_max_rate_limited,
            backoff=partial(backoff_delay, base=settings.backoff_base, cap=settings.backoff_cap),
            rate_limited_delay=partial(
                rate_limited_delay,
                low=settings.rate_limited_delay_min,
                high=settings.rate_limited_delay_max,
            ),
        )
        app.state.repo = repo
        app.state.orchestrator = orchestrator
        orchestrator.start()
        logger.info("service started", extra={"provider_base_url": settings.provider_base_url})
        try:
            yield
        finally:
            await orchestrator.stop()
            await client.aclose()
            logger.info("service stopped")

    app = FastAPI(title="Notification Service (Technical Test)", lifespan=lifespan)
    app.include_router(router)

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    return app


app = create_app()
