"""Persisted reconstruction metadata; artifact contents remain in local storage."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import BigInteger, Boolean, DateTime, ForeignKey, Index, Integer, String, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from ..models import Base, utcnow


class ReconstructionRecord(Base):
    __tablename__ = "reconstruction_jobs"
    __table_args__ = (Index("ix_reconstruction_owner_created", "owner_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    owner_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", ondelete="RESTRICT"), nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class ArtifactRecord(Base):
    __tablename__ = "job_artifacts"

    job_id: Mapped[str] = mapped_column(String(32), ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), primary_key=True)
    relative_path: Mapped[str] = mapped_column(String(1024), primary_key=True)
    name: Mapped[str] = mapped_column(String(512), nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    present: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    storage_backend: Mapped[str] = mapped_column(String(16), nullable=False, default="local")
    bucket: Mapped[str | None] = mapped_column(String(255), nullable=True)
    object_key: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    content_type: Mapped[str | None] = mapped_column(String(255), nullable=True)
    storage_state: Mapped[str] = mapped_column(String(16), nullable=False, default="local")
    last_error: Mapped[str | None] = mapped_column(String(128), nullable=True)


class CameraProfileRecord(Base):
    __tablename__ = "camera_profiles"

    owner_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class LegacyImportRecord(Base):
    __tablename__ = "legacy_storage_imports"

    # A completed import must not resurrect old status snapshots after deletion.
    storage_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    imported_jobs: Mapped[int] = mapped_column(Integer, nullable=False)
    imported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
