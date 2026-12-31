"""Runtime settings. Account authentication cannot be disabled in production code."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .edition import API_DIR


def _csv(name: str) -> list[str]:
    return [item.strip() for item in os.environ.get(name, "").split(",") if item.strip()]


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default="", repr=False)
    session_ttl_hours: int = 12
    session_cookie_name: str = "aruco_session"
    cookie_secure: bool = False
    bootstrap_admin_email: str | None = None
    bootstrap_admin_password: str | None = field(default=None, repr=False)
    r2_bucket: str = ""
    r2_endpoint: str = ""
    r2_access_key_id: str = field(default="", repr=False)
    r2_secret_access_key: str = field(default="", repr=False)
    r2_retain_input_video: bool = False
    data_dir: Path = API_DIR.parent / "data" / "api"
    cors_origins: list[str] = field(default_factory=list)
    max_video_mb: int = 1024
    max_mesh_mb: int = 400
    max_dicom_mb: int = 800
    max_queued_jobs: int = 10
    job_timeout_min: int = 60
    retention_days: int = 7
    start_worker: bool = True

    def __post_init__(self) -> None:
        if self.session_ttl_hours <= 0:
            raise ValueError("session_ttl_hours must be positive")
        if not self.session_cookie_name or any(c in self.session_cookie_name for c in " ;,\r\n"):
            raise ValueError("Invalid session cookie name")

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"


def load_settings() -> Settings:
    data_dir = os.environ.get("API_DATA_DIR")
    database_url = os.environ.get("DATABASE_URL") or os.environ.get("API_DATABASE_URL", "")
    if not database_url and os.environ.get("POSTGRES_HOST"):
        # Assemble credentials safely: special characters must not corrupt a URL.
        from sqlalchemy.engine import URL
        database_url = URL.create(
            "postgresql+psycopg", username=os.environ.get("POSTGRES_USER", "aruco"),
            password=os.environ.get("POSTGRES_PASSWORD", ""), host=os.environ["POSTGRES_HOST"],
            port=_int("POSTGRES_PORT", 5432), database=os.environ.get("POSTGRES_DB", "aruco"),
        ).render_as_string(hide_password=False)
    return Settings(
        database_url=database_url,
        session_ttl_hours=_int("API_SESSION_TTL_HOURS", 12),
        session_cookie_name=os.environ.get("API_SESSION_COOKIE_NAME", "aruco_session"),
        cookie_secure=os.environ.get("API_COOKIE_SECURE", "false").lower() == "true",
        bootstrap_admin_email=os.environ.get("API_BOOTSTRAP_ADMIN_EMAIL"),
        bootstrap_admin_password=os.environ.get("API_BOOTSTRAP_ADMIN_PASSWORD"),
        r2_bucket=os.environ.get("R2_BUCKET", ""),
        r2_endpoint=os.environ.get("R2_ENDPOINT", ""),
        r2_access_key_id=os.environ.get("R2_ACCESS_KEY_ID", ""),
        r2_secret_access_key=os.environ.get("R2_SECRET_ACCESS_KEY", ""),
        r2_retain_input_video=os.environ.get("R2_RETAIN_INPUT_VIDEO", "false").lower() == "true",
        data_dir=Path(data_dir).resolve() if data_dir else Settings.data_dir,
        cors_origins=_csv("API_CORS_ORIGINS"),
        max_video_mb=_int("API_MAX_VIDEO_MB", 1024),
        max_mesh_mb=_int("API_MAX_MESH_MB", 400),
        max_dicom_mb=_int("API_MAX_DICOM_MB", 800),
        max_queued_jobs=_int("API_MAX_QUEUED_JOBS", 10),
        job_timeout_min=_int("API_JOB_TIMEOUT_MIN", 60),
        retention_days=_int("API_RETENTION_DAYS", 7),
        start_worker=os.environ.get("API_START_WORKER", "true").lower() != "false",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
