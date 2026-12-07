import time
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse

from app.api.routes.search import router as search_router
from app.api.routes.semantic_search import router as semantic_search_router
from app.api.routes.hybrid_search import router as hybrid_search_router
from app.api.routes.rag import router as rag_router
from app.api.routes.ask import router as ask_router
from app.api.routes.conversations import router as conversations_router
from app.api.routes.health import router as health_router
from app.config.settings import settings


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name, version="1.0.0")

    if settings.cors_enabled:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allowed_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    rate_limit_buckets = defaultdict(deque)

    @app.middleware("http")
    async def enforce_rate_limit(request: Request, call_next):
        if settings.rate_limit_per_minute <= 0:
            return await call_next(request)

        route_path = request.url.path
        if route_path.startswith("/docs") or route_path.startswith("/openapi") or route_path.startswith("/redoc"):
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        bucket = rate_limit_buckets[client_ip]

        while bucket and now - bucket[0] >= 60:
            bucket.popleft()

        if len(bucket) >= settings.rate_limit_per_minute:
            return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded. Please retry later."})

        bucket.append(now)
        return await call_next(request)

    app.include_router(search_router)
    app.include_router(semantic_search_router)
    app.include_router(hybrid_search_router)
    app.include_router(rag_router)
    app.include_router(ask_router)
    app.include_router(conversations_router)
    app.include_router(health_router)
    return app


app = create_app()
