"""HTTP contract for R2-backed artifacts using an in-memory transport.

Authentication, ownership and response shapes are exercised through the real
FastAPI app; only object transport is replaced. No network or R2 credentials.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile

import pytest
from botocore.exceptions import ClientError

from api.jobs.models import ArtifactRecord
from api.jobs.store import utcnow
from api.storage import R2Storage, StorageConfig
from api.tests.conftest import ADMIN_EMAIL, ADMIN_PASSWORD, AUTH
from api.tests.test_storage_accounts import account, submit_as

ENDPOINT = "https://example.invalid.r2.cloudflarestorage.com"


class MemoryS3:
    def __init__(self):
        self.objects: dict[tuple[str, str], bytes] = {}
        self.uploads = 0
        self.downloads = 0
        self.deletions: list[str] = []
        self.fail_download = False

    def upload_file(self, filename, bucket, key, ExtraArgs=None, Config=None):
        with open(filename, "rb") as source:
            self.objects[(bucket, key)] = source.read()
        self.uploads += 1

    def download_file(self, bucket, key, filename):
        self.downloads += 1
        if self.fail_download:
            raise RuntimeError("storage backend unavailable")
        if (bucket, key) not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}}, "GetObject")
        with open(filename, "wb") as output:
            output.write(self.objects[(bucket, key)])

    def delete_object(self, Bucket, Key):
        self.objects.pop((Bucket, Key), None)
        self.deletions.append(Key)


def _config(retain=False):
    return StorageConfig(bucket="test-bucket", endpoint=ENDPOINT, access_key_id="test-access",
                         secret_access_key="test-secret", retain_input_video=retain)


@pytest.fixture
def r2_client(client, monkeypatch):
    transport = MemoryS3()
    monkeypatch.setattr(client.app.state.store, "storage_config", _config())
    monkeypatch.setattr(client.app.state.store, "storage", R2Storage(_config(), client=transport))
    return client, transport


def _request(client, headers):
    response = client.post("/api/v1/reconstructions", headers=headers,
                           files={"video": ("scan.mp4", b"synthetic bytes", "video/mp4")}, data={})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def _finish(store, job_id):
    output = store.output_dir(job_id)
    (output / "face_model_calibrated.obj").write_text("v 0 0 0\n")
    (output / "face_model_calibrated.mtl").write_text("newmtl skin\n")
    (output / "texture.png").write_bytes(b"pixels")
    (output / "reconstruction_report.json").write_text(json.dumps({"files": {}}))
    store.update(job_id, status="succeeded", stage=None, progress=1.0, finished_at=utcnow())
    store.publish_outputs(job_id)


def test_files_listing_uses_metadata_and_never_downloads(r2_client):
    client, transport = r2_client
    job_id = _request(client, dict(AUTH))
    _finish(client.app.state.store, job_id)
    uploads = transport.uploads
    response = client.get(f"/api/v1/reconstructions/{job_id}/files", headers=dict(AUTH))
    assert response.status_code == 200
    names = {item["name"] for item in response.json()["items"]}
    assert {"face_model_calibrated.obj", "texture.png", "reconstruction_report.json"} <= names
    assert transport.downloads == 0
    assert transport.uploads == uploads


def test_download_restores_purged_object_bytes(r2_client):
    client, transport = r2_client
    job_id = _request(client, dict(AUTH))
    store = client.app.state.store
    _finish(store, job_id)
    (store.output_dir(job_id) / "texture.png").unlink()
    response = client.get(f"/api/v1/reconstructions/{job_id}/files/texture.png", headers=dict(AUTH))
    assert response.status_code == 200
    assert response.content == b"pixels"
    assert transport.downloads == 1


def test_detail_does_not_hydrate_report_after_local_purge(r2_client):
    client, transport = r2_client
    job_id = _request(client, dict(AUTH))
    store = client.app.state.store
    _finish(store, job_id)
    (store.output_dir(job_id) / "reconstruction_report.json").unlink()
    detail = client.get(f"/api/v1/reconstructions/{job_id}", headers=dict(AUTH))
    assert detail.status_code == 200
    assert "report" not in detail.json()
    assert transport.downloads == 0


def test_archive_is_built_and_stored_as_report_artifact(r2_client):
    client, transport = r2_client
    job_id = _request(client, dict(AUTH))
    _finish(client.app.state.store, job_id)
    response = client.get(f"/api/v1/reconstructions/{job_id}/archive", headers=dict(AUTH))
    assert response.status_code == 200
    assert response.content.startswith(b"PK")
    assert any(key == f"reports/{job_id}/results.zip" for _bucket, key in transport.objects)


def test_retired_analysis_outputs_are_excluded_from_old_jobs_and_archives(r2_client):
    client, transport = r2_client
    headers = dict(AUTH)
    job_id = _request(client, headers)
    store = client.app.state.store
    _finish(store, job_id)
    prefix = f"/api/v1/reconstructions/{job_id}"
    name = "asymmetry_report.pdf"
    key = f"reports/{job_id}/{name}"
    report_bytes = b"%PDF-1.4"
    legacy = store.output_dir(job_id) / name
    legacy.write_bytes(report_bytes)
    transport.objects[("test-bucket", key)] = report_bytes
    with store.database.session() as session:
        session.add(ArtifactRecord(job_id=job_id, relative_path=legacy.relative_to(store.root.parent).as_posix(),
                                   name=name, kind="output", size_bytes=len(report_bytes), storage_backend="r2",
                                   storage_state="ready", bucket="test-bucket", object_key=key))
    with zipfile.ZipFile(store.job_dir(job_id) / "results.zip", "w") as old_zip:
        old_zip.write(legacy, name)

    assert name not in {item["name"] for item in client.get(f"{prefix}/files", headers=headers).json()["items"]}
    assert client.get(f"{prefix}/files/{name}", headers=headers).status_code == 404
    for path in ("archive", "files/results.zip"):
        response = client.get(f"{prefix}/{path}", headers=headers)
        assert response.status_code == 200
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            assert "face_model_calibrated.obj" in archive.namelist()
            assert name not in archive.namelist()
    assert transport.downloads == 0
    assert legacy.read_bytes() == report_bytes
    assert transport.objects[("test-bucket", key)] == report_bytes


def test_input_video_endpoint_respects_retention_policy(r2_client, monkeypatch):
    client, transport = r2_client
    job_id = _request(client, dict(AUTH))
    path = f"/api/v1/reconstructions/{job_id}/input-video"
    assert client.get(path, headers=dict(AUTH)).status_code == 404
    monkeypatch.setattr(client.app.state.store, "storage_config", _config(retain=True))
    client.app.state.store.publish_retained_input(job_id)
    response = client.get(path, headers=dict(AUTH))
    assert response.status_code == 200
    assert response.content == b"synthetic bytes"


def test_unauthenticated_client_cannot_touch_objects(r2_client):
    client, transport = r2_client
    job_id = _request(client, dict(AUTH))
    _finish(client.app.state.store, job_id)
    downloads = transport.downloads
    for path in (f"/api/v1/reconstructions/{job_id}/files",
                 f"/api/v1/reconstructions/{job_id}/files/texture.png",
                 f"/api/v1/reconstructions/{job_id}/archive",
                 f"/api/v1/reconstructions/{job_id}/input-video"):
        assert client.get(path).status_code == 401
    assert transport.downloads == downloads


def test_foreign_owner_gets_not_found_without_object_access(r2_client):
    client, transport = r2_client
    _, doctor = account(client, "doctor", "r2-doctor@example.com")
    _, patient = account(client, "patient", "r2-patient@example.com")
    job_id = _request(client, doctor)
    _finish(client.app.state.store, job_id)
    downloads = transport.downloads
    for path in (f"/api/v1/reconstructions/{job_id}/files",
                 f"/api/v1/reconstructions/{job_id}/files/texture.png",
                 f"/api/v1/reconstructions/{job_id}/archive"):
        assert client.get(path, headers=dict(patient)).status_code == 404
    assert client.delete(f"/api/v1/reconstructions/{job_id}", headers=dict(patient)).status_code == 404
    assert transport.downloads == downloads


def test_storage_failure_is_generic_503_without_internal_details(r2_client):
    client, transport = r2_client
    job_id = _request(client, dict(AUTH))
    _finish(client.app.state.store, job_id)
    (client.app.state.store.output_dir(job_id) / "texture.png").unlink()
    transport.fail_download = True
    response = client.get(f"/api/v1/reconstructions/{job_id}/files/texture.png", headers=dict(AUTH))
    assert response.status_code == 503
    body = response.text
    assert "example.invalid" not in body
    assert "test-bucket" not in body
    assert "test-secret" not in body
    assert response.json()["error"]["code"] in {"storage_unavailable", "internal_error"}


def test_delete_removes_objects_from_storage(r2_client):
    client, transport = r2_client
    job_id = _request(client, dict(AUTH))
    _finish(client.app.state.store, job_id)
    keys_before = set(transport.objects)
    assert keys_before
    assert client.delete(f"/api/v1/reconstructions/{job_id}", headers=dict(AUTH)).status_code == 204
    assert not transport.objects




def test_camera_cookie_login_mutation_still_requires_csrf(r2_client):
    client, _transport = r2_client
    login = client.post("/api/auth/login", json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD})
    assert login.status_code == 200
    csrf = login.json()["csrf_token"]
    assert client.post("/api/v1/reconstructions", files={
        "video": ("scan.mp4", b"x", "video/mp4")}, data={}).status_code == 403
    response = client.post("/api/v1/reconstructions", headers={"X-CSRF-Token": csrf},
                           files={"video": ("scan.mp4", b"x", "video/mp4")}, data={})
    assert response.status_code == 202
