"""Login, introspection and shared-channel logout; no public registration."""
from __future__ import annotations

import secrets
from datetime import timedelta

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from sqlalchemy import select

from ..auth import (DIRECT_TICKET_TTL_SEC, Principal, _dummy_hash, _passwords, csrf_token, direct_tickets,
                    login_limiter, normalize_email, require_user, token_hash, user_payload,
                    validate_origin, verify_password)
from ..collab.ws_auth import WS_TICKET_TTL_SEC, ws_tickets
from ..config import Settings, get_settings
from ..errors import ApiError
from ..models import AuthSession, User, utcnow

router = APIRouter(prefix="/auth", tags=["Authentication"])


class LoginInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str = Field(max_length=320)
    password: SecretStr = Field(max_length=1024)


def _cookie_path(request: Request) -> str:
    return "/app/api" if request.headers.get("x-reco-basepath") == "/app" else "/api"


@router.post("/login")
def login(body: LoginInput, request: Request, response: Response,
          settings: Settings = Depends(get_settings)):
    validate_origin(request, settings)
    response.headers["Cache-Control"] = "no-store"
    email = body.email.strip().lower()
    host = request.client.host if request.client else "unknown"
    prefix = str(id(request.app)) + ":" + host
    if not login_limiter.allow(prefix, 30) or not login_limiter.allow(prefix + ":" + email, 10):
        raise ApiError(401, "invalid_credentials", "Invalid email or password.")
    try:
        email = normalize_email(email)
    except ValueError:
        email = ""
    with request.app.state.database.session() as session:
        user = session.scalar(select(User).where(User.email == email))
        password_hash = user.password_hash if user else _dummy_hash
        verified = verify_password(password_hash, body.password.get_secret_value())
        if not verified or user is None or not user.is_active:
            raise ApiError(401, "invalid_credentials", "Invalid email or password.")
        if _passwords.check_needs_rehash(user.password_hash):
            user.password_hash = _passwords.hash(body.password.get_secret_value())
        raw_token = secrets.token_urlsafe(32)
        expires_at = utcnow() + timedelta(hours=settings.session_ttl_hours)
        session.add(AuthSession(user_id=user.id, token_hash=token_hash(raw_token), expires_at=expires_at))
        payload = user_payload(user)
    response.set_cookie(settings.session_cookie_name, raw_token, httponly=True,
                        secure=settings.cookie_secure, samesite="lax", path=_cookie_path(request),
                        max_age=settings.session_ttl_hours * 3600, expires=expires_at)
    return {"user": payload, "access_token": raw_token, "token_type": "bearer",
            "expires_at": expires_at, "csrf_token": csrf_token(raw_token)}


@router.get("/me")
def me(request: Request, response: Response, principal: Principal = Depends(require_user)):
    response.headers["Cache-Control"] = "no-store"
    return {"user": principal.user_payload(), "csrf_token": csrf_token(request.state.auth_token),
            "expires_at": principal.expires_at}


class WsTicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: str = Field(min_length=1, max_length=128)


@router.post("/ws-ticket")
def issue_ws_ticket(body: WsTicketInput, response: Response,
                    principal: Principal = Depends(require_user)):
    response.headers["Cache-Control"] = "no-store"
    ticket = ws_tickets.issue(principal.id, principal.session_id, body.job_id)
    return {"ticket": ticket, "expires_in": int(WS_TICKET_TTL_SEC)}


@router.post("/direct-ticket")
def issue_direct_ticket(request: Request, response: Response,
                        principal: Principal = Depends(require_user),
                        settings: Settings = Depends(get_settings)):
    """Short-lived Bearer ticket + live API origin for large uploads that must skip the CDN proxy."""
    from .health import read_live_tunnel
    validate_origin(request, settings)
    response.headers["Cache-Control"] = "no-store"
    tunnel_url, _ = read_live_tunnel()
    ticket = direct_tickets.issue(str(principal.id), str(principal.session_id))
    return {"ticket": ticket, "expires_in": int(DIRECT_TICKET_TTL_SEC), "http_origin": tunnel_url}


@router.post("/logout", status_code=204)
def logout(request: Request, principal: Principal = Depends(require_user),
           settings: Settings = Depends(get_settings)):
    with request.app.state.database.session() as session:
        current = session.get(AuthSession, principal.session_id)
        if current is not None:
            current.revoked_at = utcnow()
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.delete_cookie(settings.session_cookie_name, path=_cookie_path(request), httponly=True,
                           secure=settings.cookie_secure, samesite="lax")
    return response
