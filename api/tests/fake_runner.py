"""Stand-in for api.jobs.runner.run_job used by the tests (runs in a spawned process).

Behaviour is chosen by the uploaded video's bytes:
    b"ok"     write a small set of fake outputs and succeed
    b"fail"   record a reconstruction failure
    b"sleep"  sleep (for cancel / timeout tests)
    b"crash"  exit the process without recording anything
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from api.jobs.store import JobStore, utcnow
from api.storage import StorageConfig

SAMPLE_OBJ = Path(__file__).resolve().parents[2] / "tests" / "sample_data" / "face_model_calibrated.obj"


def run_job(jobs_root: str, job_id: str, edition_dir: str, database_url: str,
            storage_state: dict | None = None) -> None:
    store = JobStore(Path(jobs_root), database_url,
                     storage_config=StorageConfig.from_worker_dict(storage_state))
    video = store.input_video(job_id)
    mode = video.read_bytes().strip() if video else b""
    out = store.output_dir(job_id)
    store.update(job_id, stage="sfm", progress=0.3)

    if mode == b"sleep":
        time.sleep(120)
    if mode == b"crash":
        os._exit(3)
    if mode == b"fail":
        store.fail(job_id, "marker_not_detected", detail={"stage": "sfm", "reason": "no markers"})
        return

    (out / "frames").mkdir(exist_ok=True)
    (out / "frames" / "frame_000.jpg").write_bytes(b"jpg")
    obj = out / "face_model_calibrated.obj"
    obj.write_bytes(SAMPLE_OBJ.read_bytes())
    report = {
        "video_input": str(video),
        "clinical_anthropometry": {"cleft_width_mm": 6.8, "philtrum_length_mm": 11.5, "scale_factor_mm_per_px": 1.0},
        "cleft_clinical_metrics": {"cleft_width_mm": 6.8, "is_cleft": True},
        "cephalometrics_farkas_18": {"success": True, "facial_proportions": {"facial_morphotype": "Mesoprosopic"}},
        "metric_dimensions_mm": {"width_x_mm": 140.0},
        "files": {"obj": str(obj), "stl": None},
    }
    (out / "reconstruction_report.json").write_text(json.dumps(report), encoding="utf-8")
    store.update(job_id, status="succeeded", stage=None, progress=1.0, finished_at=utcnow())
