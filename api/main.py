"""FastAPI application factory.

Run locally:   uvicorn api.main:app --port 8000      (from the repository root)
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware

from . import __version__
from .auth import bootstrap_admin, require_user
from .collab.docs import DocStore
from .collab.hub import CanvasHub
from .collab.versions import VersionStore
from .db import Database
from .models import User
from sqlalchemy import select
from .config import Settings, get_settings
from .errors import install_error_handlers
from .jobs.admission import QueueGate
from .jobs.store import JobStore
from .jobs.worker import JobWorker
from .routers import (authentication, capabilities, canvas_live, canvases, health, markers, reconstructions,
                      studio_page, users)
from .storage import StorageConfig, build_storage

API_PREFIX = "/api/v1"
log = logging.getLogger("api")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        database = Database(settings.database_url)
        app.state.database = database
        app.state.worker = None
        try:
            database.upgrade()
            bootstrap_admin(database, settings)
            with database.session() as session:
                first_admin = session.scalar(select(User.id).where(User.role == "admin", User.is_active.is_(True)).order_by(User.created_at).limit(1))
            if first_admin is None:
                raise RuntimeError("No administrator exists. Set API_BOOTSTRAP_ADMIN_EMAIL/PASSWORD for first setup, or run python -m api.manage bootstrap-admin.")
            storage_config = StorageConfig.from_settings(settings)
            # Incomplete R2 configuration fails startup explicitly rather than silently using local disks.
            storage = build_storage(storage_config)
            if storage is not None:
                log.info("Durable job artifacts use private object storage; local paths are a processing cache.")
            app.state.store = JobStore(settings.jobs_dir, database=database,
                                      storage_config=storage_config, storage=storage)
            app.state.canvas_versions = VersionStore(database, app.state.store)
            app.state.canvas_hub = CanvasHub(DocStore(database, app.state.store), versions=app.state.canvas_versions)
            imported = app.state.store.import_legacy(initial_owner_id=first_admin)
            if imported:
                log.info("Imported %d historical jobs into PostgreSQL; unowned jobs are admin-only.", imported)
            app.state.queue_gate = QueueGate(app.state.store, settings.max_queued_jobs)
            if settings.start_worker:
                app.state.worker = JobWorker(app.state.store, settings)
                app.state.worker.start()
            yield
        finally:
            if hasattr(app.state, "canvas_hub"):
                await app.state.canvas_hub.shutdown()
            if app.state.worker is not None:
                app.state.worker.stop()
            database.engine.dispose()

    app = FastAPI(
        title="ArUco 3D Craniofacial API",
        version=__version__,
        description="ArUco scientific reconstruction workspace: isolated CPU and NVIDIA CUDA engines.",
        lifespan=lifespan,
    )
    app.dependency_overrides[get_settings] = lambda: settings
    install_error_handlers(app)
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_origin_regex=r"^https://(?:refacehidu(?:-[a-z0-9]+-hidu)?\.vercel\.app|(?:[a-z0-9-]+\.)?scikms\.com)$",
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "X-CSRF-Token", "X-Reco-Basepath",
                           "X-Studio-Base-Saved-At", "X-Canvas-Lock", "X-Canvas-Reason", "X-Canvas-Expect-Files"],
            allow_credentials=True,
            expose_headers=["Content-Disposition",
                            "X-Studio-Source", "X-Studio-Has-Saved", "X-Studio-Saved-At", "X-Studio-Current-Saved-At",
                            "X-Canvas-Files-Version"],
        )

    app.include_router(health.router)
    app.include_router(authentication.router, prefix="/api")
    app.include_router(users.router, prefix="/api")
    app.include_router(canvas_live.router, prefix=API_PREFIX)
    app.include_router(studio_page.public_router, prefix=API_PREFIX)
    protected = [Depends(require_user)]
    for router in (canvases.router, reconstructions.router, studio_page.router, markers.router, capabilities.router):
        app.include_router(router, prefix=API_PREFIX, dependencies=protected)
    return app


app = create_app()
