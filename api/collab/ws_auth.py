"""WebSocket authentication with mandatory trusted Origin.

Supports same-origin HttpOnly session cookies (primary) and single-use,
short-lived, first-message tickets for cross-origin split deployments
(e.g. Vercel frontend + separate FastAPI WebSocket origin) where browsers
withhold SameSite=Lax cookies during the WebSocket handshake.
"""
from __future__ import annotations

import secrets
import threading
import time

from fastapi import WebSocket
from sqlalchemy import select

from api.auth import Principal, origin_allowed, token_hash
from api.config import Settings
from api.models import AuthSession, User, utcnow

WS_TICKET_TTL_SEC = 30.0
_MAX_TICKETS = 4096


class WsTicketStore:
    def __init__(self, ttl_sec: float = WS_TICKET_TTL_SEC) -> None:
        self._ttl_sec = ttl_sec
        self._lock = threading.Lock()
        self._tickets: dict[str, tuple[str, str, str, float]] = {}

    def _prune_locked(self, now: float) -> None:
        expired = [key for key, item in self._tickets.items() if item[3] <= now]
        for key in expired:
            self._tickets.pop(key, None)

    def issue(self, user_id: str, session_id: str, job_id: str) -> str:
        now = time.monotonic()
        ticket = secrets.token_urlsafe(32)
        with self._lock:
            self._prune_locked(now)
            if len(self._tickets) >= _MAX_TICKETS:
                oldest = min(self._tickets, key=lambda k: self._tickets[k][3])
                self._tickets.pop(oldest, None)
            self._tickets[ticket] = (user_id, session_id, job_id, now + self._ttl_sec)
        return ticket

    def consume(self, ticket: str, job_id: str) -> tuple[str, str] | None:
        if not ticket or len(ticket) > 128:
            return None
        now = time.monotonic()
        with self._lock:
            item = self._tickets.pop(ticket, None)
        if item is None:
            return None
        user_id, session_id, bound_job_id, expires_at = item
        if expires_at <= now or bound_job_id != job_id:
            return None
        return user_id, session_id


ws_tickets = WsTicketStore()


def websocket_origin_allowed(websocket: WebSocket, settings: Settings) -> bool:
    own_origin = f"{'https' if websocket.url.scheme == 'wss' else 'http'}://{websocket.url.netloc}"
    origin = websocket.headers.get("origin")
    return bool(origin and origin_allowed(origin, own_origin, settings))


def authenticate_websocket(websocket: WebSocket, settings: Settings) -> Principal | None:
    if not websocket_origin_allowed(websocket, settings):
        return None
    raw = websocket.cookies.get(settings.session_cookie_name, "")
    if not raw or len(raw) > 512:
        return None
    with websocket.app.state.database.session() as session:
        result = session.execute(select(AuthSession, User).join(User, User.id == AuthSession.user_id)
            .where(AuthSession.token_hash == token_hash(raw), AuthSession.revoked_at.is_(None),
                   AuthSession.expires_at > utcnow(), User.is_active.is_(True))).one_or_none()
        if result is None:
            return None
        auth, user = result
        return Principal(user.id, user.email, user.role, auth.id, auth.expires_at, user.is_active, user.created_at, name=user.name)


def authenticate_websocket_ticket(
    websocket: WebSocket, settings: Settings, ticket: str, job_id: str
) -> Principal | None:
    if not websocket_origin_allowed(websocket, settings):
        return None
    consumed = ws_tickets.consume(ticket, job_id)
    if consumed is None:
        return None
    user_id, session_id = consumed
    with websocket.app.state.database.session() as session:
        result = session.execute(select(AuthSession, User).join(User, User.id == AuthSession.user_id)
            .where(AuthSession.id == session_id, AuthSession.user_id == user_id,
                   AuthSession.revoked_at.is_(None), AuthSession.expires_at > utcnow(),
                   User.is_active.is_(True))).one_or_none()
        if result is None:
            return None
        auth, user = result
        return Principal(user.id, user.email, user.role, auth.id, auth.expires_at, user.is_active, user.created_at, name=user.name)
