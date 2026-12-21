"""Engine contract, persisted-job migration, package isolation and CUDA honesty."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from api.engines import registry
from api.jobs import runner
from api.jobs.models import ReconstructionRecord
from api.jobs.store import JobStore
from api.schemas import JOB_STAGES, ReconstructionOptions
from api.tests.conftest import AUTH, REPO, submit


def test_default_and_invalid_engine():
    assert ReconstructionOptions().engine == "cpu"
    assert ReconstructionOptions(engine="gpu").engine == "gpu"
    with pytest.raises(ValueError):
        ReconstructionOptions(engine="tpu")


def test_capabilities_contract_and_auth(client, monkeypatch):
    monkeypatch.setattr(registry, "_probe_gpu", lambda _: {"has_cuda": False})
    assert client.get("/api/v1/capabilities").status_code == 401
    response = client.get("/api/v1/capabilities", headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["default_engine"] == "cpu"
    engines = {entry["id"]: entry for entry in body["engines"]}
    assert engines["cpu"]["available"]
    assert not engines["gpu"]["available"]
    assert "CUDA" in engines["gpu"]["reason"]
    assert body["presets"] == ["fast", "balanced", "deep", "max"]


def test_cpu_submission_does_not_probe_cuda(client, monkeypatch):
    def forbidden(_):
        raise AssertionError("CPU admission must not initialize or probe CUDA")
    monkeypatch.setattr(registry, "_probe_gpu", forbidden)
    body = submit(client).json()
    assert body["engine"] == body["options"]["engine"] == "cpu"


def test_gpu_unavailable_rejected_and_partial_upload_removed(client, monkeypatch):
    monkeypatch.setattr(registry, "_probe_gpu", lambda _: {"has_cuda": False})
    response = submit(client, options='{"engine":"gpu"}')
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "engine_unavailable"
    assert response.json()["error"]["detail"]["engine"] == "gpu"
    assert list(client.app.state.store.root.iterdir()) == []


def test_available_gpu_selection_is_persisted(client, monkeypatch):
    monkeypatch.setattr(registry, "_probe_gpu", lambda _: {
        "has_cuda": True, "colmap_cuda_support": True, "dense_mvs_backend": "pycolmap", "gpu_name": "Test CUDA",
    })
    response = submit(client, options='{"engine":"gpu","preset":"fast"}')
    assert response.status_code == 202
    body = response.json()
    assert body["engine"] == body["options"]["engine"] == "gpu"
    assert client.app.state.store.read(body["id"])["engine"] == "gpu"


def test_old_job_records_default_to_cpu(client):
    store = client.app.state.store
    job_id = "a" * 32
    store.create(job_id, "old.mp4", {})
    # Simulate a pre-engine metadata payload in PostgreSQL. A status.json edit
    # is no longer authoritative once filesystem metadata has been imported.
    with client.app.state.database.session() as session:
        record = session.get(ReconstructionRecord, job_id)
        data = dict(record.payload)
        data.pop("engine", None)
        options = dict(data["options"])
        options.pop("engine", None)
        record.payload = {**data, "options": options}
    response = client.get(f"/api/v1/reconstructions/{job_id}", headers=AUTH)
    assert response.status_code == 200
    assert response.json()["engine"] == response.json()["options"]["engine"] == "cpu"


def test_camera_profile_snapshotted_before_queue(client):
    store = client.app.state.store
    owner_id = client.get("/api/auth/me", headers=AUTH).json()["user"]["id"]
    profile = {"success": True, "image_width": 1920, "image_height": 1080,
               "camera_matrix": [[1200.0, 0, 960], [0, 1200.0, 540], [0, 0, 1]],
               "dist_coeffs": [0, 0, 0, 0, 0]}
    store.set_camera_profile(owner_id, profile)
    first = submit(client).json()
    snapshot = store.input_dir(first["id"]) / "camera_calibration.json"
    assert json.loads(snapshot.read_text()) == profile
    assert store.input_video(first["id"]).suffix == ".mp4"
    changed = {**profile, "camera_matrix": [[1300.0, 0, 960], [0, 1300.0, 540], [0, 0, 1]]}
    store.set_camera_profile(owner_id, changed)
    assert json.loads(snapshot.read_text()) == profile
    second = submit(client).json()
    assert json.loads((store.input_dir(second["id"]) / "camera_calibration.json").read_text()) == changed


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
def test_worker_runs_selected_engine_with_progress_and_calibration(settings, monkeypatch, engine):
    store = JobStore(settings.jobs_dir, settings.database_url)
    job_id = "b" * 32
    store.create(job_id, "scan.mp4", {"engine": engine})
    (store.input_dir(job_id) / "video.mp4").write_bytes(b"video")
    calibration = store.input_dir(job_id) / "camera_calibration.json"
    calibration.write_text("{}")
    selected = []
    stages = []

    def execute(args, progress_cb):
        assert args.calib == str(calibration)
        for index, stage in enumerate(JOB_STAGES):
            progress_cb(stage, index / 10)
            stages.append(stage)
        return {"files": {}, "scientific_result": 42}

    module = SimpleNamespace(default_args=lambda *args: SimpleNamespace(), run_reconstruction=execute)
    monkeypatch.setattr(runner, "load_runner", lambda name: selected.append(name) or module)
    monkeypatch.setattr(runner, "require_available", lambda _: None)
    monkeypatch.setattr(runner, "_redirect_output", lambda _: None)
    monkeypatch.setattr(runner.os, "chdir", lambda _: None)
    runner.run_job(str(store.root), job_id, "cpu", settings.database_url)
    assert selected == [engine]  # job record overrides dispatcher/default argument
    assert stages == list(JOB_STAGES)
    assert store.read(job_id)["status"] == "succeeded"
    report = json.loads((store.output_dir(job_id) / "reconstruction_report.json").read_text())
    assert report["engine"] == engine


def test_worker_preserves_gpu_unavailable_failure(settings, monkeypatch):
    store = JobStore(settings.jobs_dir, settings.database_url)
    job_id = "c" * 32
    store.create(job_id, "scan.mp4", {"engine": "gpu"})
    monkeypatch.setattr(runner, "_redirect_output", lambda _: None)
    def unavailable(_):
        raise registry.EngineUnavailableError("No NVIDIA device")
    monkeypatch.setattr(runner, "require_available", unavailable)
    monkeypatch.setattr(runner, "load_runner", lambda _: pytest.fail("Must not load a fallback CPU runner"))
    runner.run_job(str(store.root), job_id, "gpu", settings.database_url)
    assert store.read(job_id)["error"]["code"] == "engine_unavailable"


def test_package_imports_are_isolated_and_streamlit_free():
    code = '''
import builtins, sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == "streamlit" or name.startswith("streamlit."):
        raise AssertionError("Production imported Streamlit")
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from api.engines.registry import load_runner
cpu = load_runner("cpu")
gpu = load_runner("gpu")
assert cpu.run_cpu_sparse_reconstruction is not gpu.run_cpu_sparse_reconstruction
assert callable(gpu.run_reconstruction)
assert gpu.default_args("input.mp4", "output").enable_dense
assert "pipeline" not in sys.modules
assert "utils" not in sys.modules
assert "asymmetry_engine" not in sys.modules
print("isolated engines OK")
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, text=True, capture_output=True, timeout=90)
    assert result.returncode == 0, result.stderr
    assert "isolated engines OK" in result.stdout


def test_runtime_sources_have_no_streamlit_or_global_engine_imports():
    for path in (REPO / "api" / "engines").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] if node.level == 0 else []
            else:
                continue
            assert not any(name.split(".")[0] in {"streamlit", "pipeline", "utils", "asymmetry_engine"} for name in names), path


def test_gpu_result_guard_rejects_cpu_fallback_and_empty_cloud(tmp_path):
    from api.engines.gpu.run_gpu_pipeline import GPUExecutionError, validate_gpu_result
    for result in ({}, {"stats": {"dense_mvs": {"backend": "cpu", "executed": True, "points_count": 100}}}):
        with pytest.raises(GPUExecutionError):
            validate_gpu_result(result)
    cloud = tmp_path / "fused.ply"
    cloud.write_bytes(b"valid-test-data" * 20)
    execution = {"backend": "cuda", "executed": True, "points_count": 150, "output_path": str(cloud)}
    assert validate_gpu_result({"stats": {"dense_mvs": execution}}) == execution


def test_gpu_callable_reports_unavailable_without_cuda(tmp_path, monkeypatch):
    from api.engines.gpu import run_gpu_pipeline as gpu
    monkeypatch.setattr(gpu, "check_gpu_environment", lambda **_: {"has_cuda": False})
    with pytest.raises(registry.EngineUnavailableError):
        gpu.run_reconstruction(gpu.default_args("input.mp4", str(tmp_path)))


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
def test_preserved_assets_and_stage_contract(engine):
    directory = registry.engine_dir(engine)
    assert list(directory.glob("ARUCO_A4_*.pdf"))
    assert list((directory / "printable_markers").glob("*.png"))
    assert (directory / "pipeline" / "haarcascade_frontalface_default.xml").is_file()
    runner_path = directory / ("run_cpu_pipeline.py" if engine == "cpu" else "run_gpu_pipeline.py")
    import re
    stages = list(dict.fromkeys(re.findall(r'progress\("(\w+)"', runner_path.read_text())))
    assert stages == list(JOB_STAGES)


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
def test_advanced_options_forwarded_to_both_engines(engine):
    module = registry.load_runner(engine)
    options = ReconstructionOptions(
        engine=engine, preset="fast", frame_scale=1.0, frame_step=4,
        max_frames=40, max_image_dimension=None, colmap=True,
        deformity_refiner=True, pathology_mode=True, display_mesh=True,
        relief_gain=8.0, max_protrusion_mm=35.0, swelling_region="left_cheek",
        swelling_height=12.0, swelling_radius=24.0,
        marker_sizes={3: 28, 1: 12}, aruco_dicts="DICT_6X6_250",
        pose_binning=False, expression_mode="strict", marker_removal="inpaint",
    ).model_dump()
    args = runner.apply_options(module.default_args("scan.mp4", "output"), options)
    for name in ("frame_scale", "frame_step", "max_frames", "max_image_dimension", "colmap",
                 "deformity_refiner", "pathology_mode", "display_mesh", "relief_gain",
                 "max_protrusion_mm", "swelling_region", "swelling_height", "swelling_radius",
                 "pose_binning", "expression_mode", "marker_removal"):
        assert getattr(args, name) == options[name]
    assert args.marker_sizes == "3=28.0,1=12.0"


def test_cpu_gpu_marker_size_overrides_match():
    import numpy as np
    from api.engines.cpu.pipeline.module3_aruco import compute_marker_metrics as cpu_metrics
    from api.engines.gpu.pipeline.module3_aruco import compute_marker_metrics as gpu_metrics
    corners = [np.array([[[100, 100], [150, 100], [150, 150], [100, 150]]], dtype=np.float32)]
    ids = np.array([[3]], dtype=np.int32)
    options = dict(image_shape=(500, 500), marker_sizes_by_id={3: 23.0}, marker_keys=["DICT_6X6_250:3"])
    cpu = cpu_metrics(corners, ids, **options)
    gpu = gpu_metrics(corners, ids, **options)
    for result in (cpu, gpu):
        assert result["markers"][3]["nominal_size_mm"] == 23.0
        assert result["markers"][3]["marker_type"] == "explicit_per_job"
        assert result["markers"][3]["mm_per_px"] == 23.0 / 50
    assert cpu["mean_mm_per_px"] == gpu["mean_mm_per_px"]


def test_real_cpu_worker_rejects_unreadable_video(settings):
    from api.tests.conftest import make_client, close_client, wait_for
    client = make_client(settings, target=runner.run_job)
    try:
        response = submit(client, content=b"not-a-video", options='{"preset":"fast"}')
        assert response.status_code == 202
        job = wait_for(client, response.json()["id"], {"succeeded", "failed"}, timeout=90)
        assert job["status"] == "failed"
        assert job["error"]["code"] == "video_unreadable"
    finally:
        close_client(client)


def test_macos_gpu_capability_does_not_launch_native_probe(monkeypatch):
    monkeypatch.setattr(registry.platform, "system", lambda: "Darwin")
    def forbidden(*args, **kwargs):
        raise AssertionError("macOS capabilities must not launch heavyweight native probes")
    monkeypatch.setattr(registry.subprocess, "run", forbidden)
    registry._probe_gpu.cache_clear()
    try:
        result = registry.capabilities()
        gpu = next(item for item in result["engines"] if item["id"] == "gpu")
        assert not gpu["available"] and "macOS" in gpu["reason"]
    finally:
        registry._probe_gpu.cache_clear()


def test_custom_relief_gain_requires_its_computational_stage():
    with pytest.raises(ValueError, match="deformity_refiner"):
        ReconstructionOptions(relief_gain=8.0)
    options = ReconstructionOptions(relief_gain=8.0, deformity_refiner=True, pathology_mode=True)
    assert options.relief_gain == 8.0
    for engine, filename in (("cpu", "run_cpu_pipeline.py"), ("gpu", "run_gpu_pipeline.py")):
        source = (registry.engine_dir(engine) / filename).read_text()
        assert "relief_gain_mm=args.relief_gain if args.pathology_mode else 0.0" in source
        assert "if args.deformity_refiner:" in source
