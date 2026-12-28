"""Opaque, revocable PostgreSQL sessions shared by cookie and Bearer clients."""
from __future__ import annotations

import hashlib
import secrets
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlsplit

from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError
from email_validator import EmailNotValidError, validate_email
from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import func, select, text

from .config import Settings, get_settings
from .db import Database
from .errors import ApiError
from .models import AuthSession, Role, User, utcnow

_passwords = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4, type=Type.ID)
_dummy_hash = _passwords.hash(secrets.token_urlsafe(32))
_bearer = HTTPBearer(auto_error=False, description="Opaque access token returned by /api/auth/login")
# One transaction-scoped lock serializes bootstrap and role mutations, including
# concurrent demotions of different administrators. It stores no account data.
ACCOUNT_ADMIN_LOCK = 714362918421


def normalize_email(value: str) -> str:
    try:
        return validate_email(value.strip(), check_deliverability=False).normalized.lower()
    except EmailNotValidError as exc:
        raise ValueError("Invalid email address") from exc


def validate_password(password: str) -> str:
    if not 12 <= len(password) <= 1024:
        raise ValueError("Password must contain between 12 and 1024 characters")
    return password


def hash_password(password: str) -> str:
    return _passwords.hash(validate_password(password))


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _passwords.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def csrf_token(token: str) -> str:
    return hashlib.sha256(("csrf-v1:" + token).encode()).hexdigest()


def user_payload(user: User) -> dict:
    return {"id": str(user.id), "email": user.email, "name": user.name, "role": user.role,
            "is_active": user.is_active, "created_at": user.created_at}


@dataclass(frozen=True)
class Principal:
    id: uuid.UUID
    email: str
    role: str
    session_id: uuid.UUID
    expires_at: datetime
    is_active: bool
    created_at: datetime
    name: str | None = None

    @property
    def is_admin(self) -> bool:
        return self.role == Role.admin.value

    def user_payload(self) -> dict:
        return {"id": str(self.id), "email": self.email, "name": self.name, "role": self.role,
                "is_active": self.is_active, "created_at": self.created_at}


def origin_allowed(origin: str | None, own_origin: str, settings: Settings) -> bool:
    if origin is None:
        return True
    try:
        parsed = urlsplit(origin)
        if (parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.path not in {"", "/"}
                or parsed.query or parsed.fragment or parsed.username or parsed.password):
            return False
    except ValueError:
        return False
    return origin.rstrip("/") in {own_origin.rstrip("/"), *(value.rstrip("/") for value in settings.cors_origins)}


def validate_origin(request: Request, settings: Settings) -> None:
    """Reject explicit cross-origin writes unless that exact origin is trusted."""
    if not origin_allowed(request.headers.get("origin"), f"{request.url.scheme}://{request.url.netloc}", settings):
        raise ApiError(403, "origin_forbidden", "Request origin is not allowed.")


def require_user(
    request: Request,
    settings: Settings = Depends(get_settings),
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> Principal:
    # Inspect the raw header: malformed/unsupported headers must never fall back
    # to an otherwise valid cookie. HTTPBearer alone cannot distinguish absence.
    authorization = request.headers.get("authorization")
    via_cookie = authorization is None
    if not via_cookie:
        scheme, separator, raw_token = authorization.partition(" ")
        if not separator or scheme.lower() != "bearer" or not raw_token or raw_token.strip() != raw_token or " " in raw_token:
            raise ApiError(401, "unauthorized", "Authentication required.")
    else:
        raw_token = request.cookies.get(settings.session_cookie_name, "")
    if not raw_token or len(raw_token) > 512:
        raise ApiError(401, "unauthorized", "Authentication required.")
    ticket_pair = None if via_cookie else direct_tickets.verify(raw_token)
    database: Database = request.app.state.database
    with database.session() as session:
        if ticket_pair is not None:
            condition = (AuthSession.id == uuid.UUID(ticket_pair[1])) & (AuthSession.user_id == uuid.UUID(ticket_pair[0]))
        else:
            condition = AuthSession.token_hash == token_hash(raw_token)
        result = session.execute(
            select(AuthSession, User).join(User, User.id == AuthSession.user_id)
            .where(condition, AuthSession.revoked_at.is_(None),
                   AuthSession.expires_at > utcnow(), User.is_active.is_(True))
        ).one_or_none()
        if result is None:
            raise ApiError(401, "unauthorized", "Authentication required.")
        account_session, user = result
        principal = Principal(user.id, user.email, user.role, account_session.id,
                              account_session.expires_at, user.is_active, user.created_at, name=user.name)
    if via_cookie and request.method.upper() not in {"GET", "HEAD", "OPTIONS"}:
        validate_origin(request, settings)
        supplied = request.headers.get("x-csrf-token", "")
        if not secrets.compare_digest(supplied.encode(), csrf_token(raw_token).encode()):
            raise ApiError(403, "csrf_failed", "A valid X-CSRF-Token header is required.")
    request.state.principal = principal
    request.state.auth_token = raw_token
    return principal


def require_admin(principal: Principal = Depends(require_user)) -> Principal:
    if not principal.is_admin:
        raise ApiError(403, "forbidden", "Administrator access is required.")
    return principal


# Transitional import compatibility only: this guard now performs real account
# authentication; static keys and authentication bypasses are intentionally gone.
require_api_key = require_user


class LoginRateLimiter:
    """Process-local fail-closed attempt budget; bounded memory and monotonic TTL.

    Apply an additional shared ingress limiter in multi-process deployments.
    Neither keys nor values retain plaintext email addresses or credentials.
    """
    def __init__(self, capacity: int = 4096, ttl_seconds: int = 300):
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self._entries: OrderedDict[str, tuple[float, int]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int) -> bool:
        now = time.monotonic()
        digest = token_hash(key)
        with self._lock:
            while self._entries and next(iter(self._entries.values()))[0] <= now:
                self._entries.popitem(last=False)
            expiry, count = self._entries.get(digest, (now + self.ttl_seconds, 0))
            if count >= limit:
                return False
            if digest not in self._entries and len(self._entries) >= self.capacity:
                # Do not evict active budgets to permit attacker-driven resets.
                return False
            self._entries[digest] = (expiry, count + 1)
            return True


login_limiter = LoginRateLimiter()


DIRECT_TICKET_TTL_SEC = 600.0


class DirectTicketStore:
    """Short-lived Bearer tickets so the browser can upload straight to the API origin
    (bypassing the Vercel proxy body limit) without exposing the HttpOnly session cookie."""

    def __init__(self, ttl_sec: float = DIRECT_TICKET_TTL_SEC, capacity: int = 4096) -> None:
        self._ttl = ttl_sec
        self._capacity = capacity
        self._lock = threading.Lock()
        self._tickets: dict[str, tuple[str, str, float]] = {}

    def _prune(self, now: float) -> None:
        for key in [k for k, v in self._tickets.items() if v[2] <= now]:
            self._tickets.pop(key, None)

    def issue(self, user_id: str, session_id: str) -> str:
        now = time.monotonic()
        ticket = "dt_" + secrets.token_urlsafe(32)
        with self._lock:
            self._prune(now)
            if len(self._tickets) >= self._capacity:
                oldest = min(self._tickets, key=lambda k: self._tickets[k][2])
                self._tickets.pop(oldest, None)
            self._tickets[ticket] = (user_id, session_id, now + self._ttl)
        return ticket

    def verify(self, ticket: str) -> tuple[str, str] | None:
        if not ticket or not ticket.startswith("dt_") or len(ticket) > 128:
            return None
        now = time.monotonic()
        with self._lock:
            item = self._tickets.get(ticket)
            if item is None or item[2] <= now:
                self._tickets.pop(ticket, None)
                return None
        return item[0], item[1]


direct_tickets = DirectTicketStore()


def bootstrap_admin(database: Database, settings: Settings) -> bool:
    """Create the first account only, never reset or promote any existing user."""
    if not settings.bootstrap_admin_email and not settings.bootstrap_admin_password:
        return False
    if not settings.bootstrap_admin_email or not settings.bootstrap_admin_password:
        raise ValueError("Both API_BOOTSTRAP_ADMIN_EMAIL and API_BOOTSTRAP_ADMIN_PASSWORD are required")
    email = normalize_email(settings.bootstrap_admin_email)
    password = validate_password(settings.bootstrap_admin_password)
    with database.session() as session:
        session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": ACCOUNT_ADMIN_LOCK})
        if session.scalar(select(func.count()).select_from(User)):
            return False
        session.add(User(email=email, password_hash=hash_password(password), role=Role.admin.value))
    return True
