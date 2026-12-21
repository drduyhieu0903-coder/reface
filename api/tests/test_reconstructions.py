from __future__ import annotations

import io
import json
import time
import zipfile
from datetime import datetime, timedelta, timezone
from importlib import import_module

from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import text

from api.db import Database

from api.jobs.runner import apply_options
from api.jobs.store import JobStore
from api.jobs.worker import JobWorker
from api.tests.conftest import AUTH, SAMPLE_OBJ, close_client, make_client, submit, wait_for


# ---- auth & health -----------------------------------------------------------
def test_health_needs_no_auth(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["edition"] == "cpu"


def test_missing_or_wrong_session_is_rejected(client):
    assert client.get("/api/v1/reconstructions").status_code == 401
    r = client.get("/api/v1/reconstructions", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"


def test_static_key_environment_cannot_bypass_account_auth(settings, monkeypatch):
    monkeypatch.setenv("API_AUTH_DISABLED", "true")
    monkeypatch.setenv("API_KEYS", "obsolete-static-key")
    c = make_client(settings)
    try:
        assert c.get("/api/v1/reconstructions").status_code == 401
        assert c.get("/api/v1/reconstructions", headers={"Authorization": "Bearer obsolete-static-key"}).status_code == 401
        assert c.get("/api/v1/reconstructions", headers=AUTH).status_code == 200
    finally:
        close_client(c)


def test_startup_fails_without_database_configuration(tmp_path):
    import pytest

    from fastapi.testclient import TestClient

    from api.config import Settings
    from api.main import create_app

    # This guard must work without access to any PostgreSQL test server.
    configured = Settings(data_dir=tmp_path / "data", start_worker=False)
    with pytest.raises((ValueError, RuntimeError), match="DATABASE_URL"):
        with TestClient(create_app(configured)):
            pass


# ---- upload validation ---------------------------------------------------------
def test_rejects_unsupported_extension(client):
    r = submit(client, filename="scan.mkv")
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_file_type"


def test_rejects_invalid_options(client):
    r = submit(client, options=json.dumps({"preset": "ultra"}))
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_options"
    r = submit(client, options=json.dumps({"unknown": 1}))
    assert r.status_code == 422


def test_rejects_empty_and_oversized_video(settings):
    c = make_client(settings, max_video_mb=1)
    try:
        assert submit(c, content=b"").status_code == 422
        r = submit(c, content=b"x" * (1024 * 1024 + 1))
        assert r.status_code == 413
        assert r.json()["error"]["code"] == "file_too_large"
        assert c.get("/api/v1/reconstructions", headers=AUTH).json()["items"] == []
    finally:
        close_client(c)


def test_queue_full_returns_429(settings):
    c = make_client(settings, max_queued_jobs=2)
    try:
        first = submit(c).json()
        assert first["status"] == "queued" and first["queue_position"] == 1
        assert submit(c).json()["queue_position"] == 2
        r = submit(c)
        assert r.status_code == 429
        assert r.json()["error"]["code"] == "queue_full"
    finally:
        close_client(c)


def test_options_are_stored_with_defaults(client, monkeypatch):
    monkeypatch.setattr("api.jobs.store.utcnow", lambda: "2026-11-17T19:00:00+00:00")
    job = submit(client, options=json.dumps({"preset": "fast", "marker_sizes": {"3": 30, "1": 15}})).json()
    assert job["options"]["preset"] == "fast"
    assert job["options"]["marker_sizes"] == {"3": 30.0, "1": 15.0}
    assert job["options"]["forehead_marker_mm"] == 30.0
    assert job["project_name"] == f"Bản quét 18/11 · {job['id'][:8].upper()}"
    assert job["patient_name"] is None


def test_project_name_migration_fills_missing_names_and_preserves_existing(settings):
    database = Database(settings.database_url)
    migration = import_module("api.migrations.versions.0005_project_names")
    original = {"project_name": "Dự án đã đặt tên", "input_filename": "scan.mp4"}
    legacy = {"input_filename": "scan-cu.mp4"}
    records = [
        {"id": "a" * 32, "payload": json.dumps(original)},
        {"id": "b" * 32, "payload": json.dumps(legacy)},
        {"id": "c" * 32, "payload": json.dumps({**legacy, "project_name": None})},
    ]
    try:
        with database.engine.begin() as connection:
            connection.execute(text("""
                INSERT INTO reconstruction_jobs (id, status, payload, created_at, updated_at)
                VALUES (:id, 'succeeded', CAST(:payload AS jsonb), '2026-11-17T19:00:00Z', now())
            """), records)
            with Operations.context(MigrationContext.configure(connection)):
                migration.upgrade()
                migration.upgrade()
            rows = {row.id: row.payload for row in connection.execute(text("SELECT id, payload FROM reconstruction_jobs"))}
            assert rows["a" * 32] == original
            assert rows["b" * 32] == {**legacy, "project_name": "Bản quét 18/11 · BBBBBBBB"}
            assert rows["c" * 32] == {**legacy, "project_name": "Bản quét 18/11 · CCCCCCCC"}
    finally:
        database.engine.dispose()


def test_reconstruction_names_are_stored_and_patient_is_only_in_detail(client):
    response = client.post(
        "/api/v1/reconstructions",
        headers=AUTH,
        files={"video": ("scan.mp4", b"ok", "video/mp4")},
        data={"project_name": "  Mô hình thử nghiệm  ", "patient_name": "  Nguyễn Văn Mẫu  "},
    )
    assert response.status_code == 202, response.text
    created = response.json()
    detail = client.get(f"/api/v1/reconstructions/{created['id']}", headers=AUTH).json()
    listed = client.get("/api/v1/reconstructions", headers=AUTH).json()["items"][0]
    for job in (created, detail):
        assert job["project_name"] == "Mô hình thử nghiệm"
        assert job["patient_name"] == "Nguyễn Văn Mẫu"
        assert job["input_filename"] == "scan.mp4"
    assert listed["project_name"] == detail["project_name"]
    assert "patient_name" not in listed


def test_invalid_reconstruction_name_is_rejected_without_echoing_input(client):
    name = "Tên thử nghiệm " * 10
    response = client.post(
        "/api/v1/reconstructions",
        headers=AUTH,
        files={"video": ("scan.mp4", b"ok", "video/mp4")},
        data={"patient_name": name},
    )
    assert response.status_code == 422
    assert response.json()["error"]["detail"][0]["loc"] == ["patient_name"]
    assert name not in response.text
    assert client.get("/api/v1/reconstructions", headers=AUTH).json()["items"] == []


def test_results_unavailable_until_finished(client):
    job_id = submit(client).json()["id"]
    r = client.get(f"/api/v1/reconstructions/{job_id}/files", headers=AUTH)
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "job_not_finished"


def test_unknown_or_malformed_job_id_is_404(client):
    assert client.get("/api/v1/reconstructions/" + "0" * 32, headers=AUTH).status_code == 404
    assert client.get("/api/v1/reconstructions/..", headers=AUTH).status_code == 404


# ---- full job lifecycle with the fake runner --------------------------------------
def test_successful_job_lifecycle(worker_client):
    c = worker_client
    job_id = submit(c).json()["id"]
    job = wait_for(c, job_id, {"succeeded", "failed"})
    assert job["status"] == "succeeded", job
    assert job["progress"] == 1.0
    assert "report" not in job

    files = c.get(f"/api/v1/reconstructions/{job_id}/files", headers=AUTH).json()["items"]
    names = {f["name"] for f in files}
    assert {"face_model_calibrated.obj", "reconstruction_report.json"} <= names
    assert all(f["url"].endswith(f["name"]) for f in files)

    r = c.get(f"/api/v1/reconstructions/{job_id}/files/face_model_calibrated.obj", headers=AUTH)
    assert r.status_code == 200 and r.content == SAMPLE_OBJ.read_bytes()
    assert c.get(f"/api/v1/reconstructions/{job_id}/files/status.json", headers=AUTH).status_code == 404
    assert c.get(f"/api/v1/reconstructions/{job_id}/files/..%2Fstatus.json", headers=AUTH).status_code == 404

    archive = c.get(f"/api/v1/reconstructions/{job_id}/archive", headers=AUTH)
    assert archive.status_code == 200
    assert set(zipfile.ZipFile(io.BytesIO(archive.content)).namelist()) == names

    # Input video and per-frame images are removed once the job ends.
    store: JobStore = c.app.state.store
    assert not store.input_dir(job_id).exists()
    assert not (store.output_dir(job_id) / "frames").exists()

    preview = store.output_dir(job_id) / "preview_frontal.png"
    preview.write_bytes(b"preview fixture")
    path = f"/api/v1/reconstructions/{job_id}/files/{preview.name}"
    assert c.get(path).status_code == 401
    response = c.get(path, headers=AUTH)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "private, no-store"
    assert response.content == b"preview fixture"

    assert c.delete(f"/api/v1/reconstructions/{job_id}", headers=AUTH).status_code == 204
    assert c.get(f"/api/v1/reconstructions/{job_id}", headers=AUTH).status_code == 404


def test_failed_job_reports_error(worker_client):
    job_id = submit(worker_client, content=b"fail").json()["id"]
    job = wait_for(worker_client, job_id, {"failed"})
    assert job["error"]["code"] == "marker_not_detected"
    assert job["error"]["message"] == "Không phát hiện được thẻ ArUco nào trong video."
    assert job["error"]["detail"]["stage"] == "sfm"
    r = worker_client.get(f"/api/v1/reconstructions/{job_id}/files", headers=AUTH)
    assert r.status_code == 409 and r.json()["error"]["code"] == "job_failed"


def test_crashed_process_is_reported(worker_client):
    job_id = submit(worker_client, content=b"crash").json()["id"]
    job = wait_for(worker_client, job_id, {"failed"})
    assert job["error"]["code"] == "worker_crashed"


def test_delete_cancels_running_job(worker_client):
    c = worker_client
    job_id = submit(c, content=b"sleep").json()["id"]
    wait_for(c, job_id, {"running"})
    started = time.monotonic()
    assert c.delete(f"/api/v1/reconstructions/{job_id}", headers=AUTH).status_code == 204
    assert time.monotonic() - started < 20
    assert c.get(f"/api/v1/reconstructions/{job_id}", headers=AUTH).status_code == 404
    # The worker moves on to the next job.
    next_id = submit(c).json()["id"]
    assert wait_for(c, next_id, {"succeeded"})["status"] == "succeeded"


def test_timeout_fails_job(settings):
    from api.tests.fake_runner import run_job

    c = make_client(settings, target=run_job, job_timeout_min=0.05)  # 3 s
    try:
        job_id = submit(c, content=b"sleep").json()["id"]
        job = wait_for(c, job_id, {"failed"}, timeout=40)
        assert job["error"]["code"] == "timeout"
    finally:
        close_client(c)


# ---- worker housekeeping -----------------------------------------------------------
def test_recover_marks_running_jobs_interrupted(settings):
    store = JobStore(settings.jobs_dir, settings.database_url)
    store.create("a" * 32, "x.mp4", {})
    store.update("a" * 32, status="running")
    store.create("b" * 32, "y.mp4", {})
    JobWorker(store, settings).recover()
    assert store.read("a" * 32)["status"] == "failed"
    assert store.read("a" * 32)["error"]["code"] == "interrupted"
    assert store.read("b" * 32)["status"] == "queued"


def test_retention_sweep_prunes_old_succeeded_jobs(settings):
    store = JobStore(settings.jobs_dir, settings.database_url)
    old = (datetime.now(timezone.utc) - timedelta(days=settings.retention_days + 1)).isoformat()
    recent = datetime.now(timezone.utc).isoformat()
    store.create("a" * 32, "x.mp4", {})
    store.update("a" * 32, status="succeeded", finished_at=old)
    store.create("b" * 32, "y.mp4", {})
    store.update("b" * 32, status="succeeded", finished_at=recent)
    store.create("c" * 32, "z.mp4", {})  # still queued
    assert JobWorker(store, settings).sweep_expired() == 1
    assert store.read("a" * 32)["pruned_at"]
    assert JobWorker(store, settings).sweep_expired() == 0
    assert store.exists("b" * 32) and store.exists("c" * 32)


# ---- option mapping ------------------------------------------------------------------
def test_apply_options_maps_presets_and_flags():
    import argparse

    args = argparse.Namespace(frame_step=16, max_frames=25, texture_size=2048, subdivision=3, max_setting=False,
                              marker_sizes=None, aruco_dicts=None)
    apply_options(args, {"preset": "fast", "marker_sizes": {"3": 30, "1": 15}, "aruco_dicts": "DICT_6X6_250",
                         "pose_binning": True, "expression_mode": "strict", "inpaint_markers": False,
                         "export_3dprint_solid": False})
    # CPU presets follow the original Streamlit modes (⚡ Siêu Tốc here), not the CLI defaults.
    assert (args.frame_step, args.max_frames, args.texture_size, args.subdivision) == (2, 45, 1024, 2)
    assert (args.frame_scale, args.blur_threshold, args.colmap_features) == (0.60, 28.0, 1500)
    assert args.marker_sizes == "3=30.0,1=15.0"
    assert args.aruco_dicts == "DICT_6X6_250"
    assert args.pose_binning is True and args.expression_mode == "strict"
    assert args.no_inpaint is True and args.no_3dprint_solid is True

    # Without explicit filters a CPU job keeps every sharp frame, as the Streamlit app did.
    args = argparse.Namespace(max_setting=False, marker_sizes=None, aruco_dicts=None)
    apply_options(args, {"preset": "balanced"})
    assert args.pose_binning is False and args.expression_mode == "off"
    assert (args.max_frames, args.colmap_features, args.max_setting) == (60, 3500, False)

    # Defaults reproduce the original app's default run: 🔥 COLMAP Chuyên Sâu, markers kept.
    args = argparse.Namespace(max_setting=False, marker_sizes=None, aruco_dicts=None)
    apply_options(args, {})
    assert (args.frame_step, args.frame_scale, args.blur_threshold, args.max_frames) == (1, 0.85, 18.0, 90)
    assert (args.subdivision, args.texture_size, args.colmap_features) == (3, 2048, 8000)
    assert args.no_inpaint is True
    # When markers are removed, the 3D geometry method is the default; inpaint stays selectable.
    assert args.marker_removal == "geometry"
    args = argparse.Namespace(max_setting=False, marker_sizes=None, aruco_dicts=None)
    apply_options(args, {"inpaint_markers": True, "marker_removal": "inpaint"})
    assert args.no_inpaint is False and args.marker_removal == "inpaint"

    args = argparse.Namespace(max_setting=False, marker_sizes=None, aruco_dicts=None)
    apply_options(args, {"preset": "max"})
    assert (args.max_frames, args.texture_size, args.colmap_features) == (80, 4096, 8000)

    args = argparse.Namespace(max_setting=False, marker_sizes=None, aruco_dicts=None)
    apply_options(args, {"engine": "gpu", "preset": "max"})
    assert args.max_setting is True


def test_cpu_sfm_plan_matches_streamlit_controller():
    from api.engines.cpu.run_cpu_pipeline import plan_sfm

    sharp = {"qualified_frames": 31, "mean_sharpness_score": 60.0}
    textured = {"mean_keypoints_per_frame": 600.0}
    assert plan_sfm(sharp, textured, 8000) == {"mode": "hybrid", "enable_colmap": True,
                                               "colmap_features": 8000, "taubin_iterations": 2}
    assert plan_sfm(sharp, textured, 1500)["colmap_features"] == 2000
    blurry = {"qualified_frames": 31, "mean_sharpness_score": 20.0}
    assert plan_sfm(blurry, textured, 3500) == {"mode": "anatomical_only", "enable_colmap": False,
                                                "colmap_features": 3500, "taubin_iterations": 3}
    assert plan_sfm(blurry, textured, 8000)["enable_colmap"] is True


# ---- streaming upload & queue admission ---------------------------------------------
def _multipart(parts: list[tuple[str, str | None, bytes]], boundary: str = "testboundary") -> tuple[bytes, dict]:
    body = b""
    for name, filename, content in parts:
        disp = f'form-data; name="{name}"' + (f'; filename="{filename}"' if filename is not None else "")
        body += f"--{boundary}\r\nContent-Disposition: {disp}\r\n\r\n".encode() + content + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    return body, {**AUTH, "Content-Type": f"multipart/form-data; boundary={boundary}"}


def test_upload_accepts_options_after_video_and_strips_client_path(client):
    body, headers = _multipart([("video", r"C:\Users\bs\scan.MP4", b"ok"), ("options", None, b'{"preset": "fast"}')])
    r = client.post("/api/v1/reconstructions", content=body, headers=headers)
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["input_filename"] == "scan.MP4"
    assert job["options"]["preset"] == "fast"
    store = client.app.state.store
    assert store.input_video(job["id"]).read_bytes() == b"ok"
    assert store.input_video(job["id"]).name == "video.mp4"


def test_upload_without_video_or_not_multipart_is_422(client):
    body, headers = _multipart([("options", None, b"{}")])
    r = client.post("/api/v1/reconstructions", content=body, headers=headers)
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
    r = client.post("/api/v1/reconstructions", json={"video": "x"}, headers=AUTH)
    assert r.status_code == 422
    assert client.get("/api/v1/reconstructions", headers=AUTH).json()["items"] == []


def test_oversized_content_length_is_rejected_before_reading(settings):
    c = make_client(settings, max_video_mb=1)
    try:
        body, headers = _multipart([("video", "scan.mp4", b"ok")])
        headers["Content-Length"] = str(10 * 1024 * 1024)

        def never_sent():
            raise AssertionError("body must not be read")
            yield b""  # pragma: no cover

        r = c.post("/api/v1/reconstructions", content=never_sent(), headers=headers)
        assert r.status_code == 413 and r.json()["error"]["code"] == "file_too_large"
    finally:
        close_client(c)


def test_queue_gate_counts_uploads_in_progress(settings):
    import pytest

    from api.errors import ApiError
    from api.jobs.admission import QueueGate

    store = JobStore(settings.jobs_dir, settings.database_url)
    gate = QueueGate(store, limit=2)
    store.create("a" * 32, "x.mp4", {})  # one queued job
    with gate.reserve():  # a second upload still being received
        with pytest.raises(ApiError) as exc:
            with gate.reserve():  # a third concurrent upload must be refused
                pass
        assert exc.value.status_code == 429
    with gate.reserve():  # slot released once the upload finished
        pass


# ---- stages & failure codes --------------------------------------------------------------
def test_pipeline_reports_only_spec_stages_in_order():
    import re

    from api.schemas import JOB_STAGES
    from api.tests.conftest import REPO

    source = (REPO / "api" / "engines" / "cpu" / "run_cpu_pipeline.py").read_text(encoding="utf-8")
    emitted = re.findall(r'progress\("(\w+)"', source)
    assert set(emitted) <= set(JOB_STAGES)
    ordered = list(dict.fromkeys(emitted))
    assert ordered == [s for s in JOB_STAGES if s in ordered]
    assert set(ordered) == set(JOB_STAGES)


def test_failure_code_prefers_input_code_then_stage():
    from api.jobs.runner import failure_code

    class ReconstructionInputError(Exception):
        def __init__(self, message, code="invalid_input"):
            super().__init__(message)
            self.code = code

    assert failure_code(ReconstructionInputError("x", code="marker_not_detected"), "sfm") == "marker_not_detected"
    assert failure_code(RuntimeError("boom"), "sfm") == "sfm_failed"
    assert failure_code(RuntimeError("boom"), "texturing") == "texturing_failed"
    assert failure_code(RuntimeError("boom"), None) == "reconstruction_failed"
