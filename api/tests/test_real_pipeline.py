"""End-to-end run of the real reconstruction pipeline through the API.

Skipped unless ARUCO_TEST_VIDEO points at a scan video with ArUco markers:
    ARUCO_TEST_VIDEO=path/to/scan.mp4 python -m pytest api/tests -m slow
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from api.jobs.runner import run_job
from api.tests.conftest import AUTH, close_client, make_client, wait_for

VIDEO = os.environ.get("ARUCO_TEST_VIDEO")


@pytest.mark.slow
@pytest.mark.skipif(not VIDEO, reason="set ARUCO_TEST_VIDEO to run the real pipeline")
def test_real_reconstruction(settings):
    c = make_client(settings, target=run_job)
    try:
        video = Path(VIDEO)
        r = c.post(
            "/api/v1/reconstructions",
            headers=AUTH,
            files={"video": (video.name, video.read_bytes(), "video/mp4")},
            data={"options": json.dumps({"preset": "fast"})},
        )
        job_id = r.json()["id"]
        job = wait_for(c, job_id, {"succeeded", "failed"}, timeout=60 * 60)
        assert job["status"] == "succeeded", job.get("error")
        names = {f["name"] for f in c.get(f"/api/v1/reconstructions/{job_id}/files", headers=AUTH).json()["items"]}
        assert {"face_model_calibrated.obj", "reconstruction_report.json"} <= names
    finally:
        close_client(c)
