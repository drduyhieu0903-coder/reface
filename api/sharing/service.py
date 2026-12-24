"""Canvas grants and audit, inside the caller's transaction."""
from __future__ import annotations

import secrets
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.auth import Principal, normalize_email
from api.errors import ApiError
from api.jobs.models import ReconstructionRecord
from api.models import User
from .models import CanvasPublicLinkRecord, CanvasShareRecord, ShareAuditRecord

SHARE_LIMIT = 50
AuditAction = Literal["canvas_opened", "share_granted", "share_role_changed", "share_revoked", "studio_saved",
                      "mesh_snapshot", "version_restored", "public_link_enabled", "public_link_revoked"]


def record(session: Session, job_id: str, actor: Principal, action: AuditAction, detail: dict | None = None) -> None:
    session.add(ShareAuditRecord(job_id=job_id, actor_id=actor.id, actor_email=normalize_email(actor.email), action=action, detail=detail))


def public_link_token(session: Session, job_id: str) -> str | None:
    link = session.get(CanvasPublicLinkRecord, job_id)
    return link.token if link is not None else None


def set_public_link(session: Session, job_id: str, enabled: bool, actor: Principal) -> str | None:
    job = session.scalar(select(ReconstructionRecord).where(ReconstructionRecord.id == job_id).with_for_update())
    if job is None:
        raise ApiError(404, "job_not_found")
    if enabled and job.status != "succeeded":
        raise ApiError(409, "job_not_finished")
    link = session.get(CanvasPublicLinkRecord, job_id)
    if enabled:
        if link is None:
            link = CanvasPublicLinkRecord(job_id=job_id, token=secrets.token_urlsafe(32))
            session.add(link)
            record(session, job_id, actor, "public_link_enabled")
        return link.token
    if link is not None:
        session.delete(link)
        record(session, job_id, actor, "public_link_revoked")
    return None


def resolve_public_canvas(session: Session, token: str) -> str | None:
    return session.scalar(select(CanvasPublicLinkRecord.job_id)
        .join(ReconstructionRecord, ReconstructionRecord.id == CanvasPublicLinkRecord.job_id)
        .where(CanvasPublicLinkRecord.token == token, ReconstructionRecord.status == "succeeded"))


def put_share(session: Session, job_id: str, email: str, role: Literal["viewer", "editor"], actor: Principal) -> Literal["granted", "changed", "unchanged"]:
    email = normalize_email(email)
    # Serialize changes for this canvas so simultaneous grants cannot exceed 50.
    job = session.scalar(select(ReconstructionRecord).where(ReconstructionRecord.id == job_id).with_for_update())
    if job is None:
        raise ApiError(404, "job_not_found")
    if job.status != "succeeded":
        raise ApiError(409, "job_not_finished")
    owner = session.get(User, job.owner_id) if job.owner_id else None
    if owner and email == normalize_email(owner.email):
        raise ApiError(422, "share_self")
    share = session.get(CanvasShareRecord, (job_id, email))
    if share is not None:
        if share.role == role:
            return "unchanged"
        share.role = role
        record(session, job_id, actor, "share_role_changed", {"email": email, "role": role})
        return "changed"
    count = session.scalar(select(func.count()).select_from(CanvasShareRecord).where(CanvasShareRecord.job_id == job_id))
    if count >= SHARE_LIMIT:
        raise ApiError(409, "share_limit")
    session.add(CanvasShareRecord(job_id=job_id, email=email, role=role, created_by=actor.id))
    record(session, job_id, actor, "share_granted", {"email": email, "role": role})
    return "granted"


def revoke_share(session: Session, job_id: str, email: str, actor: Principal) -> bool:
    email = normalize_email(email)
    session.scalar(select(ReconstructionRecord).where(ReconstructionRecord.id == job_id).with_for_update())
    share = session.get(CanvasShareRecord, (job_id, email))
    if share is None:
        return False
    session.delete(share)
    record(session, job_id, actor, "share_revoked", {"email": email, "role": share.role})
    return True


def list_shares(session: Session, job_id: str) -> list[dict]:
    rows = session.scalars(select(CanvasShareRecord).where(CanvasShareRecord.job_id == job_id).order_by(CanvasShareRecord.created_at, CanvasShareRecord.email))
    return [{"email": row.email, "role": row.role, "created_at": row.created_at} for row in rows]


def shared_with(session: Session, principal: Principal) -> list[dict]:
    from api.services.studio_viewer import resolve_job_model_type

    rows = session.execute(select(ReconstructionRecord, CanvasShareRecord, User)
        .join(CanvasShareRecord, CanvasShareRecord.job_id == ReconstructionRecord.id)
        .outerjoin(User, User.id == ReconstructionRecord.owner_id)
        .where(CanvasShareRecord.email == normalize_email(principal.email), ReconstructionRecord.status == "succeeded")
        .order_by(CanvasShareRecord.created_at.desc(), ReconstructionRecord.id))
    return [{"id": job.id, "project_name": job.payload.get("project_name"),
             "owner_name": (owner.name or owner.email) if owner else "",
             "role": "viewer" if principal.role == "patient" else share.role,
             "model_type": resolve_job_model_type(job.payload),
             "created_at": job.created_at, "shared_at": share.created_at}
            for job, share, owner in rows]


def audit_log(session: Session, job_id: str, limit: int = 200) -> list[dict]:
    rows = session.scalars(select(ShareAuditRecord).where(ShareAuditRecord.job_id == job_id)
        .order_by(ShareAuditRecord.at.desc(), ShareAuditRecord.id.desc()).limit(limit))
    return [{"at": row.at, "actor_email": row.actor_email, "action": row.action, "detail": row.detail} for row in rows]
