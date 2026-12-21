"""Resolve the effective canvas role independently of reconstruction access."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal

from fastapi import Request
from sqlalchemy.orm import Session

from api.auth import Principal, normalize_email
from api.errors import ApiError
from api.jobs.models import ReconstructionRecord
from .models import CanvasShareRecord

CanvasRole = Literal["owner", "editor", "viewer"]


@dataclass(frozen=True)
class CanvasAccess:
    job_id: str
    role: CanvasRole
    owner_id: uuid.UUID | None

    @property
    def can_edit(self) -> bool:
        return self.role in {"owner", "editor"}

    @property
    def can_manage(self) -> bool:
        return self.role == "owner"


def resolve_canvas_access(session: Session, job_id: str, principal: Principal) -> CanvasAccess | None:
    row = session.get(ReconstructionRecord, job_id)
    if row is None:
        return None
    if principal.is_admin or row.owner_id == principal.id:
        return CanvasAccess(job_id, "owner", row.owner_id)
    if row.status != "succeeded":
        return None
    share = session.get(CanvasShareRecord, (job_id, normalize_email(principal.email)))
    if share is None:
        return None
    role = "viewer" if principal.role == "patient" else share.role
    return CanvasAccess(job_id, role, row.owner_id)


def require_canvas(request: Request, job_id: str, *, edit: bool = False, manage: bool = False) -> CanvasAccess:
    with request.app.state.database.session() as session:
        access = resolve_canvas_access(session, job_id, request.state.principal)
    if access is None:
        raise ApiError(404, "job_not_found")
    if edit and not access.can_edit:
        raise ApiError(403, "canvas_read_only")
    if manage and not access.can_manage:
        raise ApiError(403, "forbidden")
    return access
