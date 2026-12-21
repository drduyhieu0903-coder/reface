"""Durable live marks and their ordered operation log."""
from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import BigInteger, DateTime, ForeignKey, Integer, String, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from api.models import Base, utcnow


class CanvasDocRecord(Base):
    __tablename__ = "canvas_docs"
    job_id: Mapped[str] = mapped_column(String(32), ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), primary_key=True)
    seq: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    marks: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    flushed_seq: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class CanvasOpRecord(Base):
    __tablename__ = "canvas_ops"
    job_id: Mapped[str] = mapped_column(String(32), ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), primary_key=True)
    seq: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    actor_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", ondelete="SET NULL"))
    op: Mapped[dict] = mapped_column(JSONB, nullable=False)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class CanvasVersionRecord(Base):
    __tablename__ = "canvas_versions"
    job_id: Mapped[str] = mapped_column(String(32), ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), primary_key=True)
    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    reason: Mapped[str] = mapped_column(String(16), nullable=False)
    detail: Mapped[dict | None] = mapped_column(JSONB)
    created_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", ondelete="SET NULL"))
    created_by_name: Mapped[str] = mapped_column(String(120), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    files_from: Mapped[int | None] = mapped_column(Integer)
    marks: Mapped[list[dict]] = mapped_column(JSONB, nullable=False)
    doc_seq: Mapped[int] = mapped_column(BigInteger, nullable=False)
    saved_at: Mapped[str | None] = mapped_column(String(32))
