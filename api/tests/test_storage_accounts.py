"""Real PostgreSQL ownership, legacy import and file-storage integration checks."""
from __future__ import annotations

import json
import uuid

import pytest
from sqlalchemy import select, text

from api.jobs.models import ArtifactRecord, LegacyImportRecord, ReconstructionRecord
from api.jobs.store import JobStore, utcnow
from api.models import User
from api.tests.conftest import AUTH, ADMIN_PASSWORD, account, submit_as, complete

PROFILE = {"success": True, "image_width": 640, "image_height": 480,
           "camera_matrix": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
           "dist_coeffs": [0, 0, 0, 0, 0]}


def test_doctor_patient_and_admin_job_visibility(client):
    doctor, doctor_headers = account(client, "doctor", "doctor-owner@example.com")
    patient, patient_headers = account(client, "patient", "patient-owner@example.com")
    doctor_job = submit_as(client, doctor_headers, owner_id=patient["id"])
    patient_job = submit_as(client, patient_headers)
    assert [j["id"] for j in client.get("/api/v1/reconstructions", headers=doctor_headers).json()["items"]] == [doctor_job]
    assert [j["id"] for j in client.get("/api/v1/reconstructions", headers=patient_headers).json()["items"]] == [patient_job]
    assert {j["id"] for j in client.get("/api/v1/reconstructions", headers=AUTH).json()["items"]} == {doctor_job, patient_job}
    assert client.get(f"/api/v1/reconstructions/{doctor_job}", headers=patient_headers).status_code == 404
    with client.app.state.database.session() as session:
        row = session.get(ReconstructionRecord, doctor_job)
        assert row.owner_id == uuid.UUID(doctor["id"])
        assert "owner_id" not in row.payload
    # Uploaded form fields and JSON status snapshots cannot grant ownership.
    forged = client.app.state.store.job_dir(doctor_job) / "status.json"
    forged.write_text(json.dumps({"id": doctor_job, "owner_id": patient["id"], "status": "succeeded"}))
    assert client.get(f"/api/v1/reconstructions/{doctor_job}", headers=patient_headers).status_code == 404
    assert client.get(f"/api/v1/reconstructions/{doctor_job}", headers=doctor_headers).json()["status"] == "queued"


def test_foreign_outputs_and_delete_are_denied(client):
    _, owner_headers = account(client, "doctor", "owner@example.com")
    _, other_headers = account(client, "patient", "other@example.com")
    job_id = submit_as(client, owner_headers)
    complete(client.app.state.store, job_id)
    prefix = f"/api/v1/reconstructions/{job_id}"
    for path in (prefix, prefix + "/files", prefix + "/archive", prefix + "/files/texture.png"):
        assert client.get(path, headers=other_headers).status_code == 404, path
    assert client.delete(prefix, headers=other_headers).status_code == 404
    assert client.get(prefix + "/files/texture.png", headers=owner_headers).status_code == 200
    assert client.get(prefix, headers=AUTH).status_code == 200


def test_user_calibration_isolation_and_snapshot(client):
    doctor_user, doctor = account(client, "doctor", "camera-doctor@example.com")
    patient_user, patient = account(client, "patient", "camera-patient@example.com")
    store = client.app.state.store
    store.set_camera_profile(doctor_user["id"], PROFILE)
    assert store.camera_profile(patient_user["id"]) is None
    admin_id = client.get("/api/auth/me", headers=AUTH).json()["user"]["id"]
    assert store.camera_profile(admin_id) is None
    first = submit_as(client, doctor)
    other = submit_as(client, patient)
    assert json.loads((store.input_dir(first) / "camera_calibration.json").read_text()) == PROFILE
    assert not (store.input_dir(other) / "camera_calibration.json").exists()
    changed = {**PROFILE, "image_width": 800}
    store.set_camera_profile(doctor_user["id"], changed)
    assert json.loads((store.input_dir(first) / "camera_calibration.json").read_text()) == PROFILE
    store.delete_inputs(first)
    assert store.read(first)["camera_calibration"] == PROFILE
    assert not (store.root.parent / "config" / "camera_calibration.json").exists()


def test_artifact_bytes_stay_on_disk_metadata_is_relational(client):
    _, headers = account(client, "doctor", "storage@example.com")
    job_id = submit_as(client, headers)
    store = client.app.state.store
    complete(store, job_id)
    assert not (store.job_dir(job_id) / "status.json").exists()
    with store.database.session() as session:
        artifacts = list(session.scalars(select(ArtifactRecord).where(ArtifactRecord.job_id == job_id)))
        assert {a.name for a in artifacts} >= {"video.mp4", "face_model_calibrated.obj", "texture.png"}
        for item in artifacts:
            physical = store.root.parent / item.relative_path
            assert physical.is_file() and physical.stat().st_size == item.size_bytes
            assert not hasattr(item, "content")
        types = session.execute(text("SELECT data_type FROM information_schema.columns WHERE table_schema=current_schema() AND table_name IN ('reconstruction_jobs','job_artifacts','camera_profiles','users','auth_sessions')")).scalars().all()
        assert "bytea" not in types
    store.delete_inputs(job_id)
    assert not store.input_dir(job_id).exists()
    assert store.output_file(job_id, "texture.png").is_file()
    with store.database.session() as session:
        video = session.scalar(select(ArtifactRecord).where(ArtifactRecord.job_id == job_id, ArtifactRecord.name == "video.mp4"))
        assert video.present is False
    store.delete(job_id)
    with store.database.session() as session:
        assert session.get(ReconstructionRecord, job_id) is None
        assert list(session.scalars(select(ArtifactRecord).where(ArtifactRecord.job_id == job_id))) == []


def legacy_payload(job_id):
    return {"id": job_id, "status": "queued", "stage": None, "progress": 0,
            "input_filename": "historical.mp4", "options": {}, "created_at": utcnow(),
            "started_at": None, "finished_at": None, "error": None}


def write_legacy(store, job_id, payload):
    directory = store.job_dir(job_id)
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / "status.json"
    snapshot.write_text(json.dumps(payload))
    return snapshot


def test_legacy_import_is_idempotent_admin_only_and_file_is_not_authority(settings):
    store = JobStore(settings.jobs_dir, settings.database_url)
    job_id = "a" * 32
    snapshot = write_legacy(store, job_id, legacy_payload(job_id))
    assert store.import_legacy() == 1
    assert store.read(job_id)["engine"] == "cpu"
    assert store.read(job_id)["owner_id"] is None
    assert store.scoped(uuid.uuid4(), False).read(job_id) is None
    store.update(job_id, progress=0.4)
    assert store.import_legacy() == 0
    assert store.read(job_id)["progress"] == 0.4
    assert json.loads(snapshot.read_text())["progress"] == 0
    store.delete(job_id)
    write_legacy(store, job_id, legacy_payload(job_id))
    assert store.import_legacy() == 0  # restoring an old snapshot must not resurrect deleted jobs
    assert store.read(job_id) is None


def test_legacy_import_rolls_back_invalid_history(settings):
    store = JobStore(settings.jobs_dir, settings.database_url)
    valid_id, invalid_id = "a" * 32, "b" * 32
    write_legacy(store, valid_id, legacy_payload(valid_id))
    write_legacy(store, invalid_id, {**legacy_payload(invalid_id), "status": "not-valid"})
    with pytest.raises(ValueError, match="Invalid legacy job"):
        store.import_legacy()
    with store.database.session() as session:
        assert list(session.scalars(select(ReconstructionRecord))) == []
        assert list(session.scalars(select(LegacyImportRecord))) == []
    assert (store.job_dir(valid_id) / "status.json").is_file()


def test_legacy_camera_profile_imports_once_for_initial_admin(settings):
    store = JobStore(settings.jobs_dir, settings.database_url)
    path = store.root.parent / "config" / "camera_calibration.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(PROFILE))
    with store.database.session() as session:
        admin_id = session.scalar(select(User.id).where(User.role == "admin"))
    store.import_legacy(initial_owner_id=admin_id)
    assert store.camera_profile(admin_id) == PROFILE
    store.delete_camera_profile(admin_id)
    store.import_legacy(initial_owner_id=admin_id)
    assert store.camera_profile(admin_id) is None


def test_cookie_auth_requires_csrf_on_reconstruction_submission(client):
    from api.tests.conftest import ADMIN_EMAIL
    login = client.post("/api/auth/login", json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD})
    assert login.status_code == 200
    body = login.json()
    assert client.get("/api/auth/me").json()["user"]["role"] == "admin"
    url = "/api/v1/reconstructions"
    files = {"video": ("scan.mp4", b"synthetic video", "video/mp4")}
    assert client.post(url, files=files).status_code == 403
    assert client.post(url, headers={"X-CSRF-Token": body["csrf_token"]}, files=files).status_code == 202
    assert client.post("/api/auth/logout", headers={"X-CSRF-Token": body["csrf_token"]}).status_code == 204
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer " + body["access_token"]}).status_code == 401


def test_old_static_key_and_disabled_auth_env_do_not_bypass(client, monkeypatch):
    monkeypatch.setenv("API_KEYS", "old-static-key")
    monkeypatch.setenv("API_AUTH_DISABLED", "true")
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer old-static-key"}).status_code == 401
    assert client.get("/api/v1/reconstructions").status_code == 401


def test_postgres_component_credentials_are_encoded_safely(monkeypatch):
    from api.config import load_settings
    from sqlalchemy.engine import make_url
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("API_DATABASE_URL", raising=False)
    monkeypatch.setenv("POSTGRES_HOST", "database.internal")
    monkeypatch.setenv("POSTGRES_PORT", "5433")
    monkeypatch.setenv("POSTGRES_USER", "aruco")
    monkeypatch.setenv("POSTGRES_DB", "workspace")
    fake_password = "test-only@pw:/?#&%"
    monkeypatch.setenv("POSTGRES_PASSWORD", fake_password)
    settings = load_settings()
    url = make_url(settings.database_url)
    assert url.password == fake_password
    assert url.host == "database.internal" and url.port == 5433
    assert url.database == "workspace"
    assert fake_password not in repr(settings)
