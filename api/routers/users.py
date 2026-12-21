"""Administrator-only account provisioning and role assignment."""
from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints, field_validator
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import IntegrityError

from ..auth import (ACCOUNT_ADMIN_LOCK, Principal, hash_password, normalize_email,
                    require_admin, user_payload)
from ..errors import ApiError
from ..models import AuthSession, Role, User, utcnow

router = APIRouter(prefix="/admin/users", tags=["User administration"])


class CreateUserInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str = Field(max_length=320)
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    password: SecretStr = Field(min_length=12, max_length=1024)
    role: Role

    @field_validator("email")
    @classmethod
    def normalized_email(cls, value: str) -> str:
        return normalize_email(value)


class ChangeRoleInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Role


def _lock_and_check_admin(session, principal: Principal) -> None:
    session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": ACCOUNT_ADMIN_LOCK})
    # Recheck after serialization; a concurrent demotion must not authorize writes.
    user = session.get(User, principal.id)
    if user is None or not user.is_active or user.role != Role.admin.value:
        raise ApiError(403, "forbidden", "Administrator access is required.")


@router.get("")
def list_users(request: Request, limit: int = Query(50, ge=1, le=100),
               offset: int = Query(0, ge=0), principal: Principal = Depends(require_admin)):
    with request.app.state.database.session() as session:
        total = session.scalar(select(func.count()).select_from(User))
        users = session.scalars(select(User).order_by(User.created_at, User.id).limit(limit).offset(offset)).all()
        return {"items": [user_payload(user) for user in users], "total": total, "limit": limit, "offset": offset}


@router.post("", status_code=201)
def create_user(body: CreateUserInput, request: Request, principal: Principal = Depends(require_admin)):
    password_hash = hash_password(body.password.get_secret_value())
    try:
        with request.app.state.database.session() as session:
            _lock_and_check_admin(session, principal)
            if session.scalar(select(User.id).where(User.email == body.email)) is not None:
                raise ApiError(409, "email_exists", "An account with this email already exists.")
            user = User(email=body.email, name=body.name, password_hash=password_hash, role=body.role.value)
            session.add(user)
            session.flush()
            payload = user_payload(user)
    except IntegrityError as exc:
        if getattr(exc.orig, "sqlstate", None) == "23505":
            raise ApiError(409, "email_exists", "An account with this email already exists.") from None
        raise
    return payload


@router.patch("/{user_id}/role")
def change_role(user_id: uuid.UUID, body: ChangeRoleInput, request: Request,
                principal: Principal = Depends(require_admin)):
    with request.app.state.database.session() as session:
        _lock_and_check_admin(session, principal)
        user = session.get(User, user_id)
        if user is None:
            raise ApiError(404, "user_not_found", "Account not found.")
        if user.role == body.role.value:
            return user_payload(user)
        if user.role == Role.admin.value and user.is_active and body.role != Role.admin:
            administrators = session.scalar(select(func.count()).select_from(User).where(
                User.role == Role.admin.value, User.is_active.is_(True)))
            if administrators <= 1:
                raise ApiError(409, "last_admin", "The last active administrator cannot be demoted.")
        user.role = body.role.value
        session.execute(update(AuthSession).where(AuthSession.user_id == user.id,
                        AuthSession.revoked_at.is_(None)).values(revoked_at=utcnow()))
        session.flush()
        return user_payload(user)
