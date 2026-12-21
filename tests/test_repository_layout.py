"""Architectural acceptance tests for the supported API + React source distribution."""
from pathlib import Path
import importlib.util
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def test_retired_editions_are_not_runtime_directories():
    for name in ("aruco_face_3d_cpu", "aruco_face_3d_gpu", "aruco_face_3d_en", "original_aruco"):
        assert not (ROOT / name).exists()
    for engine in ("cpu", "gpu"):
        assert (ROOT / "api" / "engines" / engine / "pipeline" / "module3_aruco.py").is_file()
    assert (ROOT / "apps" / "package.json").is_file()
    assert not (ROOT / "app.py").exists(), "Retired Streamlit root launcher must not remain active"


def test_api_image_never_copies_legacy_ui_or_excludes_engines():
    dockerfile = (ROOT / "Dockerfile").read_text()
    ignored = (ROOT / ".dockerignore").read_text().splitlines()
    assert "api/legacy" in ignored
    assert "COPY api/ /app/api/" in dockerfile
    assert '"api.main:app"' in dockerfile
    assert '"streamlit"' not in dockerfile
    assert "api/engines" not in ignored
    assert "FROM python:3.11-slim-bookworm" in dockerfile
    assert "platform: ${API_PLATFORM:-linux/amd64}" in (ROOT / "compose.yml").read_text()


def test_source_release_contains_new_app_and_engines_but_not_secrets(tmp_path):
    spec = importlib.util.spec_from_file_location("release_tool", ROOT / "tools" / "build_dist_releases.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    destination = tmp_path / "source.zip"
    assert module.build_release(destination) > 50
    with zipfile.ZipFile(destination) as archive:
        names = set(archive.namelist())
    assert "apps/package.json" in names
    assert "apps/package-lock.json" in names
    assert "api/engines/cpu/run_cpu_pipeline.py" in names
    assert "api/engines/gpu/run_gpu_pipeline.py" in names
    assert ".env.example" in names
    assert ".env" not in names
    assert not any("node_modules/" in name or name.startswith("api/legacy/") for name in names)
    assert not any(part in name.split("/") for name in names for part in (".npm-cache", ".cache", ".taste-skill"))
    assert destination.stat().st_size < 10 * 1024 * 1024, "Source release must not contain dependency/model caches"
    assert not any(name.startswith(("aruco_face_3d_", "original_aruco/")) for name in names)
