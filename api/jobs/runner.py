"""One reconstruction per spawned child, selected by a persisted engine id.

Neither the API process nor a sibling job shares global pipeline/utils module
aliases. Native crashes and CUDA initialization are confined to this process.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from ..engines.registry import EngineUnavailableError, engine_dir, load_runner, require_available
from ..errors import STAGE_FAILURE_CODES
from .store import JobStore, utcnow

PRESETS: dict[str, dict[str, Any]] = {
    "fast": {"frame_step": 24, "max_frames": 15, "texture_size": 1024, "subdivision": 2},
    "balanced": {},
    "deep": {},  # GPU has no separate deep mode yet; same as balanced
    "max": {"max_setting": True},
}
# CPU presets reproduce the original Streamlit CPU app's modes (⚡ Siêu Tốc, 🎯 Cân Bằng,
# 🔥 COLMAP Chuyên Sâu — the app's default — and 👑 4K Max). The bare CLI defaults keep ~6
# pose-binned frames, too few for multi-view triangulation, so the mesh fell back to a
# monocular estimate.
CPU_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {"frame_step": 2, "frame_scale": 0.60, "blur_threshold": 28.0, "max_frames": 45,
             "subdivision": 2, "texture_size": 1024, "colmap_features": 1500},
    "balanced": {"frame_step": 2, "frame_scale": 0.75, "blur_threshold": 22.0, "max_frames": 60,
                 "subdivision": 2, "texture_size": 2048, "colmap_features": 3500},
    "deep": {"frame_step": 1, "frame_scale": 0.85, "blur_threshold": 18.0, "max_frames": 90,
             "subdivision": 3, "texture_size": 2048, "colmap_features": 8000},
    "max": {"frame_step": 2, "frame_scale": 0.85, "blur_threshold": 20.0, "max_frames": 80,
            "subdivision": 3, "texture_size": 4096, "colmap_features": 8000},
}


def apply_options(args, options: dict[str, Any]):
    presets = CPU_PRESETS if options.get("engine", "cpu") == "cpu" else PRESETS
    for key, value in presets[options.get("preset", "deep")].items():
        setattr(args, key, value)
    args.forehead_marker_mm = float(options.get("forehead_marker_mm", 30.0))
    args.cheek_marker_mm = float(options.get("cheek_marker_mm", 15.0))
    args.chin_marker_mm = float(options.get("chin_marker_mm", 15.0))
    sizes = options.get("marker_sizes")
    if sizes:
        args.marker_sizes = ",".join(f"{int(k)}={float(v)}" for k, v in sizes.items())
    if options.get("aruco_dicts"):
        args.aruco_dicts = options["aruco_dicts"]
    args.pose_binning = bool(options.get("pose_binning", False))
    args.expression_mode = options.get("expression_mode", "off")
    # Off by default like the original app: keeps the markers visible for 1:1 mm checks.
    args.no_inpaint = not options.get("inpaint_markers", False)
    args.marker_removal = options.get("marker_removal") or "geometry"
    args.no_3dprint_solid = not options.get("export_3dprint_solid", True)
    for name in ("frame_scale", "frame_step", "max_frames"):
        if options.get(name) is not None:
            setattr(args, name, options[name])
    for name in ("max_image_dimension", "colmap", "deformity_refiner", "pathology_mode", "display_mesh",
                 "relief_gain", "max_protrusion_mm", "swelling_region", "swelling_height", "swelling_radius"):
        if name in options:
            setattr(args, name, options[name])
    return args


def _redirect_output(log_path: Path) -> None:
    log = open(log_path, "a", encoding="utf-8", buffering=1)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    sys.stdout = log
    sys.stderr = log


def run_job(jobs_root: str, job_id: str, engine: str = "cpu", database_url: str | None = None,
            storage_state: dict[str, Any] | None = None) -> None:
    from ..storage import StorageConfig

    store = JobStore(Path(jobs_root).resolve(), database_url,
                     storage_config=StorageConfig.from_worker_dict(storage_state))
    job_dir = store.job_dir(job_id)
    _redirect_output(job_dir / "log.txt")
    current = {"stage": "extracting_frames"}
    last_write = [0.0]

    def progress_cb(stage: str, progress: float) -> None:
        now = time.monotonic()
        if stage != current["stage"] or now - last_write[0] >= 0.5:
            last_write[0] = now
            current["stage"] = stage
            store.update(job_id, stage=stage, progress=round(min(progress, 0.95), 3))

    try:
        status = store.read(job_id) or {}
        # Persisted options are authoritative, including old jobs migrated as CPU.
        engine = (status.get("options") or {}).get("engine", "cpu")
        source = engine_dir(engine)
        if engine == "gpu":
            require_available(engine)  # recheck in case hardware changed while queued
        os.chdir(source)  # models/config lookups confined to this child's engine
        pipeline = load_runner(engine)
        video = store.input_video(job_id)
        if video is None:
            raise pipeline.ReconstructionInputError("Không tìm thấy video đầu vào của job.", code="video_not_found")
        out_dir = store.output_dir(job_id)
        args = apply_options(pipeline.default_args(str(video), str(out_dir)), status.get("options", {}))
        # Explicit absent path also prevents implicit engine-root profile fallback.
        args.calib = str(store.input_dir(job_id) / "camera_calibration.json")
        report = pipeline.run_reconstruction(args, progress_cb=progress_cb)
        report["engine"] = engine
        from ..services.serialize import to_jsonable
        (out_dir / "reconstruction_report.json").write_text(
            json.dumps(to_jsonable(report), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        progress_cb("analysing", 0.96)
        # Durable publication must succeed before a job is declared succeeded.
        store.publish_outputs(job_id)
        store.update(job_id, status="succeeded", stage=None, progress=1.0, finished_at=utcnow())
    except Exception as exc:
        traceback.print_exc()
        store.fail(job_id, failure_code(exc, current["stage"]),
                   detail={"engine": engine, "stage": current["stage"],
                           "reason": str(exc).replace(str(job_dir), "<job>")[:500]})


def failure_code(exc: Exception, stage: str | None) -> str:
    from ..storage import StorageError

    code = getattr(exc, "code", None)
    if isinstance(exc, StorageError):
        return "storage_unavailable"
    if isinstance(exc, EngineUnavailableError) or code in {"engine_unavailable", "gpu_execution_failed"}:
        return code
    if type(exc).__name__ == "ReconstructionInputError" and code:
        return code
    return STAGE_FAILURE_CODES.get(stage or "", "reconstruction_failed")
