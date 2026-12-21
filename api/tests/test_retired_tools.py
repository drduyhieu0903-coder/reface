"""Removed standalone tools must not remain callable through the API."""
import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app


@pytest.mark.parametrize(("method", "path"), [
    ("GET", "/workspace/calibration"),
    ("PUT", "/workspace/calibration"),
    ("DELETE", "/workspace/calibration"),
    ("POST", "/workspace/calibration"),
    ("GET", "/workspace/calibration/target.png"),
    ("POST", "/workspace/markers/inspect"),
    ("POST", "/workspace/frames/inspect"),
    ("POST", "/workspace/repeatability"),
    ("POST", "/studio/mesh"),
    ("POST", "/studio/texture"),
    ("GET", "/analysis/cleft"),
    ("GET", "/analysis/cephalometrics"),
    ("POST", "/analysis/asymmetry"),
    ("GET", "/analysis/asymmetry/report.pdf"),
])
def test_retired_endpoint_is_not_registered(method, path):
    app = create_app(Settings(start_worker=False))
    # No lifespan: route absence does not require a database or a running worker.
    client = TestClient(app)
    url = "/api/v1" + path
    assert client.request(method, url).status_code == 404
    assert url not in app.openapi()["paths"]


def test_reconstruction_viewer_and_retained_tools_remain_registered():
    paths = create_app(Settings(start_worker=False)).openapi()["paths"]
    for path in ("/api/v1/reconstructions", "/api/v1/reconstructions/{job_id}/studio",
                 "/api/v1/markers"):
        assert path in paths


def test_job_detail_does_not_read_or_expose_raw_report(monkeypatch):
    from types import SimpleNamespace
    from api.auth import require_user
    from api.routers import reconstructions

    job_id = "a" * 32
    job = {"id": job_id, "status": "succeeded", "input_filename": "scan.mp4",
           "created_at": "2026-01-01T00:00:00Z", "options": {},
           "report": {"private_internal_path": "/server/report"}}

    def unexpected_artifact_read(*args):
        pytest.fail("Job detail must not hydrate the raw report")

    store = SimpleNamespace(read=lambda _: job, output_file=unexpected_artifact_read)
    monkeypatch.setattr(reconstructions, "get_store", lambda _: store)
    app = create_app(Settings(start_worker=False))
    app.dependency_overrides[require_user] = lambda: None
    response = TestClient(app).get(f"/api/v1/reconstructions/{job_id}")
    assert response.status_code == 200
    assert response.json()["id"] == job_id
    assert "report" not in response.json()
    openapi = app.openapi()
    schema = openapi["paths"]["/api/v1/reconstructions/{job_id}"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
    assert schema["$ref"] == "#/components/schemas/JobDetail"
    assert "report" not in openapi["components"]["schemas"]["JobDetail"]["properties"]
