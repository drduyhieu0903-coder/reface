"""Real PostgreSQL account contract tests; no SQLite substitutes or auth bypass.

Set ARUCO_TEST_DATABASE_URL to a disposable PostgreSQL database. Each test owns
an isolated random schema and drops only that schema when finished.
"""
from __future__ import annotations

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.engine import make_url

from api.auth import (LoginRateLimiter, Principal, bootstrap_admin, hash_password,
                      require_user, token_hash)
from api.config import Settings, get_settings
from api.db import Database
from api.errors import install_error_handlers
from api.models import AuthSession, User, utcnow
from api.routers import authentication, users

PASSWORD = "Account-test-password-984!"
ADMIN = "admin@example.com"


@contextmanager
def account_client(database: Database, settings: Settings, **kwargs):
    app = FastAPI()
    app.state.database = database
    app.dependency_overrides[get_settings] = lambda: settings
    install_error_handlers(app)
    app.include_router(authentication.router, prefix="/api")
    app.include_router(users.router, prefix="/api")

    @app.post("/api/protected")
    def protected(principal: Principal = Depends(require_user)):
        return {"id": str(principal.id), "role": principal.role}

    with TestClient(app, **kwargs) as client:
        yield client


@pytest.fixture
def accounts():
    url = os.environ.get("ARUCO_TEST_DATABASE_URL")
    if not url:
        pytest.skip("ARUCO_TEST_DATABASE_URL is required for real PostgreSQL account tests")
    root = Database(url)
    schema = "account_test_" + uuid.uuid4().hex
    # schema contains a fixed prefix plus generated hex only, never user input.
    with root.engine.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    parsed = make_url(url).update_query_dict({"options": f"-csearch_path={schema},public"})
    database = Database(parsed.render_as_string(hide_password=False))
    settings = Settings(database_url=parsed.render_as_string(hide_password=False), start_worker=False,
                        bootstrap_admin_email=ADMIN, bootstrap_admin_password=PASSWORD)
    try:
        database.upgrade()
        assert bootstrap_admin(database, settings)
        with account_client(database, settings) as client:
            yield client, database, settings
    finally:
        database.engine.dispose()
        with root.engine.begin() as connection:
            connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        root.engine.dispose()


def login(client, email=ADMIN, password=PASSWORD):
    response = client.post("/api/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.text
    return response.json()


def bearer(payload):
    return {"Authorization": "Bearer " + payload["access_token"]}


def create(client, payload, email="doctor@example.com", role="doctor", **extra):
    return client.post("/api/admin/users", headers=bearer(payload),
                       json={"email": email, "name": "Tên thử nghiệm", "password": PASSWORD, "role": role, **extra})


def test_unauthenticated_and_generic_bad_credentials(accounts):
    client, _, _ = accounts
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/admin/users").status_code == 401
    assert client.post("/api/admin/users", json={}).status_code == 401
    errors = []
    for email, password in [(ADMIN, "incorrect"), ("missing@example.com", PASSWORD), ("invalid", PASSWORD)]:
        response = client.post("/api/auth/login", json={"email": email, "password": password})
        assert response.status_code == 401
        errors.append(response.json())
    assert errors[0] == errors[1] == errors[2]
    assert client.post("/api/auth/signup", json={}).status_code == 404


def test_hashed_password_token_and_cookie_bearer_identity(accounts):
    client, database, settings = accounts
    payload = login(client)
    assert payload["token_type"] == "bearer"
    assert len(payload["access_token"]) >= 43
    response = client.get("/api/auth/me")
    assert response.json()["user"] == payload["user"]
    assert response.json()["csrf_token"] == payload["csrf_token"]
    assert response.headers["cache-control"] == "no-store"
    assert client.get("/api/auth/me", headers=bearer(payload)).status_code == 200
    assert "password_hash" not in payload["user"]
    with database.session() as session:
        user = session.scalar(select(User))
        stored = session.scalar(select(AuthSession))
        assert user.password_hash.startswith("$argon2id$")
        assert PASSWORD not in user.password_hash
        assert stored.token_hash == token_hash(payload["access_token"])
        assert stored.token_hash != payload["access_token"]
    for authorization in ["Basic invalid", "Bearer wrong", "Bearer", "Bearer token extra", ""]:
        assert client.get("/api/auth/me", headers={"Authorization": authorization}).status_code == 401
    assert client.cookies.get(settings.session_cookie_name) == payload["access_token"]


def test_cookie_flags_csrf_and_origin(accounts):
    client, _, _ = accounts
    response = client.post("/api/auth/login", json={"email": ADMIN, "password": PASSWORD})
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie and "path=/api" in cookie
    assert "secure" not in cookie
    assert "max-age=43200" in cookie
    payload = response.json()
    for headers in [{}, {"X-CSRF-Token": "wrong"}]:
        assert client.post("/api/protected", headers=headers).status_code == 403
    csrf = {"X-CSRF-Token": payload["csrf_token"]}
    assert client.post("/api/protected", headers=csrf).status_code == 200
    assert client.post("/api/protected", headers={**csrf, "Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/protected", headers={**csrf, "Origin": "http://testserver"}).status_code == 200
    # Explicit Bearer credentials are not ambient browser credentials.
    assert client.post("/api/protected", headers=bearer(payload)).status_code == 200
    assert client.post("/api/auth/login", headers={"Origin": "https://evil.example"},
                       json={"email": ADMIN, "password": PASSWORD}).status_code == 403


def test_secure_cookie_and_allowed_cors_origin(accounts):
    _, database, settings = accounts
    secure = replace(settings, cookie_secure=True, cors_origins=["https://clinical.example"])
    with account_client(database, secure, base_url="https://testserver") as client:
        response = client.post("/api/auth/login", headers={"Origin": "https://clinical.example"},
                               json={"email": ADMIN, "password": PASSWORD})
        assert response.status_code == 200
        assert "; Secure" in response.headers["set-cookie"]
        assert client.get("/api/auth/me").status_code == 200
        response = client.post("/api/auth/logout", headers={"X-CSRF-Token": response.json()["csrf_token"]})
        assert response.status_code == 204
        assert "Max-Age=0" in response.headers["set-cookie"]
        assert "; Secure" in response.headers["set-cookie"]


@pytest.mark.parametrize("channel", ["cookie", "bearer"])
def test_logout_revokes_both_channels(accounts, channel):
    client, _, settings = accounts
    payload = login(client)
    headers = bearer(payload) if channel == "bearer" else {"X-CSRF-Token": payload["csrf_token"]}
    response = client.post("/api/auth/logout", headers=headers)
    assert response.status_code == 204 and not response.content
    assert settings.session_cookie_name not in client.cookies
    assert client.get("/api/auth/me", headers=bearer(payload)).status_code == 401
    client.cookies.set(settings.session_cookie_name, payload["access_token"], path="/api")
    assert client.get("/api/auth/me").status_code == 401


def test_expiry_revocation_and_inactive_user(accounts):
    client, database, _ = accounts
    payload = login(client)
    with database.session() as session:
        stored = session.scalar(select(AuthSession).where(AuthSession.token_hash == token_hash(payload["access_token"])))
        stored.expires_at = utcnow() - timedelta(seconds=1)
    assert client.get("/api/auth/me", headers=bearer(payload)).status_code == 401
    payload = login(client)
    with database.session() as session:
        user = session.scalar(select(User).where(User.email == ADMIN))
        user.is_active = False
    assert client.get("/api/auth/me", headers=bearer(payload)).status_code == 401
    assert client.post("/api/auth/login", json={"email": ADMIN, "password": PASSWORD}).status_code == 401


def test_administrator_provisioning_validation_and_pagination(accounts):
    client, _, _ = accounts
    admin = login(client)
    assert admin["user"]["name"] is None
    response = create(client, admin, "  Doctor@Example.COM ", name="  Nguyễn Minh An  ")
    assert response.status_code == 201, response.text
    user = response.json()
    assert user["email"] == "doctor@example.com" and user["role"] == "doctor" and user["is_active"]
    assert user["name"] == "Nguyễn Minh An"
    assert create(client, admin, "DOCTOR@example.com").status_code == 409
    assert create(client, admin, "bad").status_code == 422
    assert create(client, admin, "next@example.com", role="superadmin").status_code == 422
    assert create(client, admin, "next@example.com", is_active=True).status_code == 422
    assert create(client, admin, "next@example.com", password_hash="x").status_code == 422
    for invalid_name in ("   ", "A" * 121, None):
        assert create(client, admin, "next@example.com", name=invalid_name).status_code == 422
    assert client.post("/api/admin/users", headers=bearer(admin),
                       json={"email": "next@example.com", "password": PASSWORD, "role": "doctor"}).status_code == 422
    page = client.get("/api/admin/users?limit=1&offset=1", headers=bearer(admin)).json()
    assert page["total"] == 2 and page["limit"] == 1 and page["offset"] == 1 and len(page["items"]) == 1
    assert page["items"][0]["name"] == user["name"]
    assert all("password_hash" not in item for item in page["items"])
    assert client.get("/api/admin/users?limit=101", headers=bearer(admin)).status_code == 422
    assert client.patch(f"/api/admin/users/{user['id']}/role", headers=bearer(admin), json={"role": "root"}).status_code == 422
    assert client.patch(f"/api/admin/users/{user['id']}/role", headers=bearer(admin),
                        json={"role": "admin", "is_active": True}).status_code == 422
    doctor = login(client, user["email"])
    assert doctor["user"]["name"] == user["name"]
    assert client.get("/api/auth/me").json()["user"]["name"] == user["name"]


@pytest.mark.parametrize("role", ["doctor", "patient"])
def test_only_admin_can_create_or_grant(accounts, role):
    client, _, _ = accounts
    admin = login(client)
    user = create(client, admin, f"{role}@example.com", role).json()
    payload = login(client, user["email"])
    assert client.get("/api/admin/users", headers=bearer(payload)).status_code == 403
    assert create(client, payload, "intruder@example.com", "admin").status_code == 403
    assert client.patch(f"/api/admin/users/{user['id']}/role", headers=bearer(payload),
                        json={"role": "admin"}).status_code == 403


def test_role_change_revokes_sessions_and_last_admin_protection(accounts):
    client, database, _ = accounts
    admin = login(client)
    doctor = create(client, admin).json()
    doctor_session = login(client, doctor["email"])
    response = client.patch(f"/api/admin/users/{doctor['id']}/role", headers=bearer(admin), json={"role": "patient"})
    assert response.status_code == 200 and response.json()["role"] == "patient"
    assert client.get("/api/auth/me", headers=bearer(doctor_session)).status_code == 401
    new_session = login(client, doctor["email"])
    assert new_session["user"]["role"] == "patient"
    # Role is loaded from the database on every request, not cached in the token.
    with database.session() as session:
        session.get(User, uuid.UUID(doctor["id"])).role = "doctor"
    assert client.get("/api/auth/me", headers=bearer(new_session)).json()["user"]["role"] == "doctor"
    response = client.patch(f"/api/admin/users/{admin['user']['id']}/role", headers=bearer(admin), json={"role": "patient"})
    assert response.status_code == 409
    assert client.get("/api/auth/me", headers=bearer(admin)).status_code == 200


def test_concurrent_demotions_preserve_an_active_administrator(accounts):
    client, database, _ = accounts
    first = login(client)
    second_user = create(client, first, "second@example.com", "admin").json()
    second = login(client, second_user["email"])
    def demote(payload):
        return client.patch(f"/api/admin/users/{payload['user']['id']}/role", headers=bearer(payload), json={"role": "patient"}).status_code
    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(demote, [first, second]))
    assert sorted(statuses) == [200, 409]
    with database.session() as session:
        assert session.scalar(select(func.count()).select_from(User).where(User.role == "admin", User.is_active.is_(True))) == 1


def test_bootstrap_never_resets_or_promotes_existing_account(accounts):
    _, database, settings = accounts
    changed = replace(settings, bootstrap_admin_email="other@example.com", bootstrap_admin_password="Different-password-984!")
    assert not bootstrap_admin(database, changed)
    with database.session() as session:
        assert session.scalar(select(func.count()).select_from(User)) == 1
        original_hash = session.scalar(select(User.password_hash))
    assert not bootstrap_admin(database, replace(settings, bootstrap_admin_password="Different-password-984!"))
    with database.session() as session:
        assert session.scalar(select(User.password_hash)) == original_hash


def test_login_rate_limiter_is_bounded_and_expires(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("api.auth.time.monotonic", lambda: now[0])
    limiter = LoginRateLimiter(capacity=2, ttl_seconds=10)
    assert limiter.allow("one", 2)
    assert limiter.allow("one", 2)
    assert not limiter.allow("one", 2)
    assert limiter.allow("two", 2)
    assert not limiter.allow("three", 2)
    assert len(limiter._entries) == 2
    now[0] += 11
    assert limiter.allow("three", 2)
    assert limiter.allow("one", 2)
    assert len(limiter._entries) == 2


def test_login_attempt_budget_returns_generic_failure(accounts):
    client, _, _ = accounts
    failures = [client.post("/api/auth/login", json={"email": ADMIN, "password": "incorrect"}) for _ in range(11)]
    assert all(response.status_code == 401 for response in failures)
    assert failures[-1].json() == failures[0].json()
    assert client.post("/api/auth/login", json={"email": ADMIN, "password": PASSWORD}).status_code == 401
