"""Email-based canvas grants and durable access audit."""
from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import BigInteger, CheckConstraint, DateTime, ForeignKey, Index, String, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from api.models import Base, utcnow


class CanvasShareRecord(Base):
    __tablename__ = "canvas_shares"
    __table_args__ = (
        CheckConstraint("role IN ('viewer','editor')", name="ck_canvas_shares_role"),
        Index("ix_canvas_shares_email", "email"),
    )
    job_id: Mapped[str] = mapped_column(String(32), ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), primary_key=True)
    email: Mapped[str] = mapped_column(String(320), primary_key=True)
    role: Mapped[str] = mapped_column(String(8), nullable=False)
    created_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class CanvasPublicLinkRecord(Base):
    __tablename__ = "canvas_public_links"
    job_id: Mapped[str] = mapped_column(String(32), ForeignKey("reconstruction_jobs.id", ondelete="CASCADE"), primary_key=True)
    token: Mapped[str] = mapped_column(String(43), nullable=False, unique=True)


class ShareAuditRecord(Base):
    __tablename__ = "share_audit"
    __table_args__ = (Index("ix_share_audit_job_at", "job_id", "at"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(String(32), nullable=False)
    actor_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", ondelete="SET NULL"))
    actor_email: Mapped[str] = mapped_column(String(320), nullable=False)
    action: Mapped[str] = mapped_column(String(32), nullable=False)
    detail: Mapped[dict | None] = mapped_column(JSONB)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
