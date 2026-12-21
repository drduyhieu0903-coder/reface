from __future__ import annotations

import base64
import json
import os
import time
import uuid
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.engine import make_url

from api.auth import bootstrap_admin
from api.config import Settings
from api.db import Database
from api.jobs.worker import JobWorker
from api.jobs.store import utcnow

ADMIN_EMAIL = "api-test-admin@example.com"
ADMIN_PASSWORD = "API-test-admin-password-984!"
# Keep one shared object: test modules import AUTH before real login happens.
AUTH: dict[str, str] = {}
REPO = Path(__file__).resolve().parents[2]
SAMPLE_OBJ = REPO / "tests" / "sample_data" / "face_model_calibrated.obj"


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs the real reconstruction pipeline (needs ARUCO_TEST_VIDEO)")


@pytest.fixture
def settings(tmp_path):
    base_url = os.environ.get("ARUCO_TEST_DATABASE_URL")
    if not base_url:
        pytest.skip("ARUCO_TEST_DATABASE_URL is required for real PostgreSQL API tests")
    root = Database(base_url)
    schema = "api_test_" + uuid.uuid4().hex
    # This identifier is a fixed prefix and UUID hex, never external input.
    with root.engine.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    url = make_url(base_url).update_query_dict({"options": f"-csearch_path={schema},public"})
    database = Database(url.render_as_string(hide_password=False))
    configured = Settings(database_url=url.render_as_string(hide_password=False),
                          data_dir=tmp_path / "data", start_worker=False,
                          bootstrap_admin_email=ADMIN_EMAIL,
                          bootstrap_admin_password=ADMIN_PASSWORD)
    try:
        # Unit tests that directly construct a JobStore also need migrated tables.
        database.upgrade()
        bootstrap_admin(database, configured)
        yield configured
    finally:
        AUTH.clear()
        database.engine.dispose()
        with root.engine.begin() as connection:
            connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        root.engine.dispose()


def make_client(settings: Settings, target=None, **overrides) -> TestClient:
    # Account-only tests use their own minimal app and must not depend on the
    # scientific application lifecycle merely because this conftest is loaded.
    from api.main import create_app

    settings = replace(settings, **overrides)
    app = create_app(settings)
    client = TestClient(app)
    client.__enter__()
    try:
        response = client.post("/api/auth/login", json={"email": settings.bootstrap_admin_email,
                                                       "password": settings.bootstrap_admin_password})
        assert response.status_code == 200, response.text
        AUTH.clear()
        AUTH.update({"Authorization": "Bearer " + response.json()["access_token"]})
        # Legacy negative auth tests must genuinely have no credentials; normal
        # scientific requests explicitly use the real Bearer session above.
        client.cookies.clear()
        if target is not None:
            app.state.worker = JobWorker(app.state.store, settings, target=target, poll_seconds=0.1)
            app.state.worker.start()
        return client
    except BaseException:
        client.__exit__(None, None, None)
        raise


def close_client(client: TestClient) -> None:
    worker = client.app.state.worker
    if worker is not None:
        worker.stop()
    client.__exit__(None, None, None)


@pytest.fixture
def client(settings):
    c = make_client(settings)
    yield c
    close_client(c)


@pytest.fixture
def worker_client(settings):
    from api.tests.fake_runner import run_job

    c = make_client(settings, target=run_job)
    yield c
    close_client(c)


def submit(client: TestClient, content: bytes = b"ok", filename: str = "scan.mp4", options: str = "{}"):
    return client.post(
        "/api/v1/reconstructions",
        headers=AUTH,
        files={"video": (filename, content, "video/mp4")},
        data={"options": options},
    )


def wait_for(client: TestClient, job_id: str, statuses: set[str], timeout: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/api/v1/reconstructions/{job_id}", headers=AUTH).json()
        if body.get("status") in statuses:
            return body
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not reach {statuses}; last={body}")


def account(client, role, email) -> tuple[dict, dict]:
    created = client.post("/api/admin/users", headers=dict(AUTH), json={
        "email": email, "name": "Tên thử nghiệm", "password": ADMIN_PASSWORD, "role": role})
    assert created.status_code == 201, created.text
    login = client.post("/api/auth/login", json={"email": email, "password": ADMIN_PASSWORD})
    assert login.status_code == 200
    client.cookies.clear()
    return created.json(), {"Authorization": "Bearer " + login.json()["access_token"]}


def submit_as(client, headers, **extra) -> str:
    result = client.post("/api/v1/reconstructions", headers=headers,
        files={"video": ("scan.mp4", b"synthetic non-patient bytes", "video/mp4")},
        data=extra)
    assert result.status_code == 202, result.text
    return result.json()["id"]


def complete(store, job_id) -> None:
    directory = store.output_dir(job_id)
    (directory / "face_model_calibrated.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    (directory / "texture.png").write_bytes(b"non-patient test texture bytes")
    (directory / "reconstruction_report.json").write_text(json.dumps({
        "files": {}, "clinical_anthropometry": {}, "cleft_clinical_metrics": {"available": False},
        "cephalometrics_farkas_18": {"success": False}}))
    (directory / "preview_frontal.png").write_bytes(base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aSioAAAAASUVORK5CYII="))
    store.update(job_id, status="succeeded", stage=None, progress=1.0, finished_at=utcnow())
