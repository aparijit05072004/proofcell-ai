"""FastAPI application. Interactive docs at /docs.

    proofcell user add you@example.com --role auditor
    proofcell serve
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import proofcell
from proofcell.api.auth import jwt_secret
from proofcell.api.db import session_factory
from proofcell.api.routes import audit, auth, cases, documents, monitoring, reports
from proofcell.api.service import AuditService
from proofcell.core.config import Settings, get_settings
from proofcell.core.exceptions import EvidenceError, ProofCellError, UnsupportedFormatError
from proofcell.core.logger import get_logger, setup_logging

log = get_logger("api")


def create_app(settings: Settings | None = None, sessions=None, **service_parts) -> FastAPI:
    s = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging(s.paths.logs_dir)
        jwt_secret()  # fail at start, not at the first login
        yield
        index = app.state.service.__dict__.get("index")
        if index is not None:
            index.close()

    app = FastAPI(title="ProofCell AI", version=proofcell.__version__, lifespan=lifespan,
                  description="Evidence-first financial document auditing. Results are recommendations; a person decides.")
    app.state.settings = s
    app.state.sessions = sessions or session_factory(s)
    app.state.service = AuditService(s, app.state.sessions, **service_parts)
    for module in (auth, documents, audit, reports, cases, monitoring):
        app.include_router(module.router, prefix="/api/v1")

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ProofCellError)
    async def domain_error(_request: Request, exc: ProofCellError):
        if isinstance(exc, EvidenceError):
            return JSONResponse({"detail": str(exc), "missing": exc.missing}, status_code=404)
        if isinstance(exc, UnsupportedFormatError):
            return JSONResponse({"detail": str(exc)}, status_code=415)
        log.error(f"{type(exc).__name__}: {exc}")
        return JSONResponse({"detail": "The request could not be completed"}, status_code=500)

    @app.get("/health", tags=["system"])
    def health() -> dict:
        return {"status": "ok", "version": proofcell.__version__}

    return app
