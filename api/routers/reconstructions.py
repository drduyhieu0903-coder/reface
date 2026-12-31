"""Reconstruction jobs: upload a video, poll status, download results."""

from __future__ import annotations

import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import FileResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from ..config import Settings, get_settings
from ..errors import ApiError
from ..engines.registry import EngineUnavailableError, require_available
from ..jobs.admission import QueueGate
from ..jobs.store import ARCHIVE_NAME, JobStore, new_job_id, utcnow as job_utcnow
from ..jobs.worker import JobWorker
from ..schemas import (
    RECONSTRUCTION_NAME_MAX_LENGTH,
    JobDetail,
    JobList,
    OutputFileList,
    ReconstructionNames,
    ReconstructionOptions,
)
from ..services.dicom_import import (
    ALLOWED_DICOM_PRESETS,
    ALLOWED_DICOM_UPLOAD_EXTENSIONS,
    import_dicom_study,
)
from ..services.mesh_import import (
    ALLOWED_IMPORT_EXTENSIONS,
    ALLOWED_ORIENTATION_MODES,
    PRIMARY_MESH_EXTENSIONS,
    import_clinical_meshes,
)
from ..uploads import receive_file_upload, receive_multi_file_upload

router = APIRouter(prefix="/reconstructions", tags=["reconstructions"])

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}


def get_store(request: Request) -> JobStore:
    principal = getattr(request.state, "principal", None)
    if principal is None:
        raise ApiError(401, "unauthorized", message="Vui lòng đăng nhập.")
    return request.app.state.store.scoped(principal.id, principal.is_admin)


def get_worker(request: Request) -> JobWorker | None:
    return getattr(request.app.state, "worker", None)


def load_job(store: JobStore, job_id: str) -> dict[str, Any]:
    data = store.read(job_id)
    if data is None:
        raise ApiError(404, "job_not_found")
    return data


_VALID_OPTION_KEYS = frozenset(ReconstructionOptions.model_fields.keys())


def to_job(store: JobStore, data: dict[str, Any]) -> dict[str, Any]:
    from ..services.studio_viewer import resolve_job_model_type

    out = dict(data)
    if isinstance(out.get("options"), dict):
        out["options"] = {k: v for k, v in out["options"].items() if k in _VALID_OPTION_KEYS}
    out["queue_position"] = store.queue_position(data["id"]) if data.get("status") == "queued" else None
    out["model_type"] = resolve_job_model_type(data)
    out["can_delete"] = can_delete_reconstruction(store, data)
    return out


def require_succeeded(data: dict[str, Any]) -> None:
    if data["status"] == "failed":
        raise ApiError(409, "job_failed", detail=data.get("error"))
    if data["status"] != "succeeded":
        raise ApiError(409, "job_not_finished", detail={"status": data["status"]})


def can_delete_reconstruction(store: JobStore, job: dict[str, Any]) -> bool:
    # Unfinished jobs keep the existing worker-management permissions of the scoped store.
    return job["status"] != "succeeded" or job["owner_id"] == str(store.actor_id)


UPLOAD_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["video"],
                    "properties": {
                        "video": {
                            "type": "string",
                            "format": "binary",
                            "description": "Video quay quanh mặt bệnh nhân (mp4/mov/avi)",
                        },
                        "options": {
                            "type": "string",
                            "default": "{}",
                            "description": "JSON của ReconstructionOptions",
                        },
                        "project_name": {
                            "type": "string",
                            "maxLength": RECONSTRUCTION_NAME_MAX_LENGTH,
                            "description": "Tên dự án (tùy chọn)",
                        },
                        "patient_name": {
                            "type": "string",
                            "maxLength": RECONSTRUCTION_NAME_MAX_LENGTH,
                            "description": "Tên bệnh nhân (tùy chọn)",
                        },
                    },
                }
            }
        },
    }
}


@router.post(
    "",
    status_code=202,
    response_model=JobDetail,
    summary="Tạo job tái tạo 3D từ video",
    openapi_extra=UPLOAD_OPENAPI,
)
async def create_reconstruction(request: Request, settings: Settings = Depends(get_settings)):
    """The body is parsed as a stream (see api/uploads.py): the video goes straight to the job folder."""
    store = get_store(request)
    worker = get_worker(request)
    gate: QueueGate = request.app.state.queue_gate
    job_id = new_job_id()

    with gate.reserve():  # 429 before receiving anything when the queue is full
        try:
            upload = await receive_file_upload(
                request,
                file_field="video",
                dest_dir=store.input_dir(job_id),
                dest_stem="video",
                allowed_extensions=VIDEO_EXTENSIONS,
                max_bytes=settings.max_video_mb * 1024 * 1024,
                max_mb=settings.max_video_mb,
            )
            try:
                opts = ReconstructionOptions.model_validate_json(upload.fields.get("options") or "{}")
            except ValidationError as exc:
                raise ApiError(422, "invalid_options", detail=json.loads(exc.json(include_url=False)))
            try:
                names = ReconstructionNames(
                    project_name=upload.fields.get("project_name", "").strip() or None,
                    patient_name=upload.fields.get("patient_name", "").strip() or None,
                )
            except ValidationError as exc:
                raise ApiError(
                    422, "validation_error",
                    message=f"Tên dự án và tên bệnh nhân phải hợp lệ và không quá {RECONSTRUCTION_NAME_MAX_LENGTH} ký tự.",
                    detail=exc.errors(include_input=False, include_url=False),
                ) from None
            try:
                require_available(opts.engine)
            except EngineUnavailableError as exc:
                raise ApiError(503, "engine_unavailable", detail={"engine": opts.engine, "reason": str(exc)}) from exc
            # A queued job uses the exact camera profile present at submission,
            # never a mutable profile changed while the job waits in the queue.
            calibration = store.camera_profile(store.actor_id)
            if calibration is not None:
                (store.input_dir(job_id) / "camera_calibration.json").write_text(
                    json.dumps(calibration, ensure_ascii=False, allow_nan=False), encoding="utf-8",
                )
            with worker.lock if worker else nullcontext():
                data = store.create(job_id, upload.filename, opts.model_dump(), **names.model_dump())
            if store.storage_enabled:
                store.publish_retained_input(job_id)
        except BaseException:
            store.delete(job_id, strict=False)
            raise
    return {**to_job(store, data), "can_delete": True}


# --- Chunked video upload (videos > ~75 MB stay below any proxy single-request limit) ---
CHUNK_META = ".chunk_upload.json"
CHUNK_BYTES = 25 * 1024 * 1024
MAX_CHUNK_BYTES = 40 * 1024 * 1024


def _chunk_meta(store: JobStore, upload_id: str) -> tuple[dict[str, Any], Path]:
    if not upload_id or "/" in upload_id or "\\" in upload_id or ".." in upload_id:
        raise ApiError(404, "job_not_found")
    meta_path = store.input_dir(upload_id) / CHUNK_META
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ApiError(404, "job_not_found") from None
    if meta.get("owner_id") != str(store.actor_id):
        raise ApiError(404, "job_not_found")
    return meta, store.input_dir(upload_id) / f"video{meta['ext']}"


@router.post("/chunked/init", summary="Bắt đầu tải video theo từng phần")
async def chunked_init(request: Request, settings: Settings = Depends(get_settings)):
    store = get_store(request)
    try:
        body = await request.json()
    except ValueError:
        raise ApiError(422, "validation_error", message="Yêu cầu phải là JSON.") from None
    filename = Path(str(body.get("filename") or "").replace("\\", "/")).name or "upload.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        raise ApiError(415, "unsupported_file_type", detail={"allowed": sorted(VIDEO_EXTENSIONS)})
    size = body.get("size")
    if not isinstance(size, int) or size <= 0:
        raise ApiError(422, "validation_error", message="Kích thước tệp không hợp lệ.")
    if size > settings.max_video_mb * 1024 * 1024:
        raise ApiError(413, "file_too_large", detail={"max_mb": settings.max_video_mb})
    raw_options = body.get("options") or "{}"
    try:
        opts = ReconstructionOptions.model_validate_json(raw_options if isinstance(raw_options, str) else json.dumps(raw_options))
    except ValidationError as exc:
        raise ApiError(422, "invalid_options", detail=json.loads(exc.json(include_url=False)))
    try:
        names = ReconstructionNames(project_name=(body.get("project_name") or "").strip() or None,
                                    patient_name=(body.get("patient_name") or "").strip() or None)
    except ValidationError as exc:
        raise ApiError(422, "validation_error", detail=exc.errors(include_input=False, include_url=False)) from None
    try:
        require_available(opts.engine)
    except EngineUnavailableError as exc:
        raise ApiError(503, "engine_unavailable", detail={"engine": opts.engine, "reason": str(exc)}) from exc
    upload_id = new_job_id()
    folder = store.input_dir(upload_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"video{ext}").write_bytes(b"")
    (folder / CHUNK_META).write_text(json.dumps({
        "owner_id": str(store.actor_id), "filename": filename, "ext": ext, "size": size,
        "options": opts.model_dump(), "names": names.model_dump(),
    }), encoding="utf-8")
    return {"upload_id": upload_id, "chunk_bytes": CHUNK_BYTES}


@router.put("/chunked/{upload_id}", summary="Gửi một phần video")
async def chunked_put(upload_id: str, request: Request, offset: int = 0):
    store = get_store(request)
    meta, video = _chunk_meta(store, upload_id)
    current = video.stat().st_size if video.exists() else 0
    if offset != current:
        raise ApiError(409, "chunk_offset_mismatch", detail={"received": current})
    written = 0
    with open(video, "ab") as fh:
        async for chunk in request.stream():
            written += len(chunk)
            if written > MAX_CHUNK_BYTES or current + written > meta["size"]:
                fh.truncate(current)
                raise ApiError(413, "file_too_large", detail={"max_chunk_mb": MAX_CHUNK_BYTES // (1024 * 1024)})
            fh.write(chunk)
    return {"received": current + written}


@router.post("/chunked/{upload_id}/complete", status_code=202, response_model=JobDetail,
             summary="Hoàn tất tải video theo phần và tạo job")
async def chunked_complete(upload_id: str, request: Request):
    store = get_store(request)
    worker = get_worker(request)
    gate: QueueGate = request.app.state.queue_gate
    meta, video = _chunk_meta(store, upload_id)
    if not video.exists() or video.stat().st_size != meta["size"]:
        raise ApiError(422, "upload_incomplete", detail={"received": video.stat().st_size if video.exists() else 0})
    with gate.reserve():
        try:
            (store.input_dir(upload_id) / CHUNK_META).unlink(missing_ok=True)
            calibration = store.camera_profile(store.actor_id)
            if calibration is not None:
                (store.input_dir(upload_id) / "camera_calibration.json").write_text(
                    json.dumps(calibration, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            with worker.lock if worker else nullcontext():
                data = store.create(upload_id, meta["filename"], meta["options"], **meta["names"])
            if store.storage_enabled:
                store.publish_retained_input(upload_id)
        except BaseException:
            store.delete(upload_id, strict=False)
            raise
    return {**to_job(store, data), "can_delete": True}


@router.post(
    "/import-meshes",
    status_code=201,
    response_model=JobDetail,
    summary="Nhập trực tiếp nhiều tệp 3D (STL / PLY / OBJ / GLB / GLTF + MTL / BIN / texture) từ CBCT, facial scan, IOS hoặc nội tạng 3D",
)
async def import_meshes_job(request: Request, settings: Settings = Depends(get_settings)):
    store = get_store(request)
    job_id = new_job_id()
    try:
        upload = await receive_multi_file_upload(
            request,
            file_field="files",
            dest_dir=store.input_dir(job_id),
            allowed_extensions=ALLOWED_IMPORT_EXTENSIONS,
            required_primary_extensions=PRIMARY_MESH_EXTENSIONS,
            max_files=12,
            max_bytes=settings.max_mesh_mb * 1024 * 1024,
            max_mb=settings.max_mesh_mb,
        )
        try:
            names = ReconstructionNames(
                project_name=upload.fields.get("project_name", "").strip() or None,
                patient_name=upload.fields.get("patient_name", "").strip() or None,
            )
        except ValidationError as exc:
            raise ApiError(
                422, "validation_error",
                message=f"Tên dự án và tên bệnh nhân phải hợp lệ và không quá {RECONSTRUCTION_NAME_MAX_LENGTH} ký tự.",
                detail=exc.errors(include_input=False, include_url=False),
            ) from None
        unit = (upload.fields.get("unit") or "auto").strip().lower()
        if unit not in ("auto", "mm", "cm", "m"):
            raise ApiError(422, "validation_error", message="Đơn vị kích thước không hợp lệ (auto, mm, cm, m).")
        orientation = (upload.fields.get("orientation") or "auto").strip().lower()
        if orientation not in ALLOWED_ORIENTATION_MODES:
            raise ApiError(422, "validation_error", message="Chế độ chuẩn hóa hướng 3D không hợp lệ.")
        model_type_req = (upload.fields.get("model_type") or "auto").strip().lower()
        if model_type_req not in ("auto", "facial", "cbct", "ios", "organ"):
            raise ApiError(422, "validation_error", message="Loại dữ liệu 3D không hợp lệ (auto, facial, cbct, ios, organ).")
        try:
            stats = await run_in_threadpool(
                import_clinical_meshes,
                [item.path for item in upload.files],
                store.output_dir(job_id),
                original_names=[item.filename for item in upload.files],
                unit=unit,  # type: ignore[arg-type]
                orientation=orientation,  # type: ignore[arg-type]
            )
        except ValueError as exc:
            code = "mesh_too_complex" if "tam giác" in str(exc) else "invalid_mesh"
            raise ApiError(422, code, message=str(exc)) from None

        from ..services.studio_viewer import default_render_mode_for_type, detect_model_type

        imported_files = [item.filename for item in upload.files]
        resolved_model_type = (
            model_type_req
            if model_type_req in ("facial", "cbct", "ios", "organ")
            else detect_model_type(
                imported_files,
                has_texture=bool(stats.get("has_texture")),
                has_vertex_colors=(stats.get("color_mode") == "vertex_colors"),
                project_name=names.project_name or "",
                source="mesh_import",
            )
        )
        default_mode = default_render_mode_for_type(
            resolved_model_type,
            has_texture=bool(stats.get("has_texture")),
            has_vertex_colors=(stats.get("color_mode") == "vertex_colors"),
            has_varied_colors=bool(stats.get("has_varied_colors")),
            names=imported_files,
            project_name=names.project_name or "",
        )

        display_name = (
            upload.files[0].filename
            if len(upload.files) == 1
            else f"{upload.files[0].filename} (+{len(upload.files) - 1} tệp)"
        )
        store.create(
            job_id,
            display_name,
            ReconstructionOptions(engine="cpu", preset="deep").model_dump(),
            **names.model_dump(),
        )
        shutil.rmtree(store.input_dir(job_id), ignore_errors=True)
        await run_in_threadpool(store.publish_outputs, job_id)
        now = job_utcnow()
        data = store.update(
            job_id,
            status="succeeded",
            stage=None,
            progress=1.0,
            started_at=now,
            finished_at=now,
            summary={
                **stats,
                "imported_files": imported_files,
                "model_type": resolved_model_type,
                "model_type_requested": model_type_req,
                "default_render_mode": default_mode,
            },
        )
        await run_in_threadpool(request.app.state.canvas_versions.ensure_original, job_id)
    except BaseException:
        store.delete(job_id, strict=False)
        raise
    return {**to_job(store, data), "can_delete": True}


# --- Chunked multi-file 3D mesh import (batches > ~75 MB stay below proxy limits) ---
MESH_CHUNK_META = ".mesh_chunk_upload.json"


def _mesh_chunk_meta(store: JobStore, upload_id: str) -> tuple[dict[str, Any], Path]:
    if not upload_id or "/" in upload_id or "\\" in upload_id or ".." in upload_id:
        raise ApiError(404, "job_not_found")
    folder = store.input_dir(upload_id)
    meta_path = folder / MESH_CHUNK_META
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ApiError(404, "job_not_found") from None
    if meta.get("owner_id") != str(store.actor_id):
        raise ApiError(404, "job_not_found")
    return meta, folder


@router.post("/import-meshes/chunked/init", summary="Bắt đầu tải nhiều tệp 3D theo từng phần")
async def import_meshes_chunked_init(request: Request, settings: Settings = Depends(get_settings)):
    store = get_store(request)
    try:
        body = await request.json()
    except ValueError:
        raise ApiError(422, "validation_error", message="Yêu cầu phải là JSON.") from None
    raw_files = body.get("files")
    if not isinstance(raw_files, list) or not (1 <= len(raw_files) <= 12):
        raise ApiError(422, "validation_error", message="Danh sách tệp 3D không hợp lệ (1–12 tệp).")
    manifest: list[dict[str, Any]] = []
    total_bytes = 0
    has_primary = False
    for idx, entry in enumerate(raw_files):
        if not isinstance(entry, dict):
            raise ApiError(422, "validation_error", message="Thông tin tệp 3D không hợp lệ.")
        filename = Path(str(entry.get("filename") or "").replace("\\", "/")).name or f"model_{idx}.glb"
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_IMPORT_EXTENSIONS:
            raise ApiError(415, "unsupported_file_type", detail={"allowed": sorted(ALLOWED_IMPORT_EXTENSIONS)})
        size = entry.get("size")
        if not isinstance(size, int) or size <= 0:
            raise ApiError(422, "validation_error", message=f"Kích thước tệp không hợp lệ: {filename}.")
        total_bytes += size
        if ext in PRIMARY_MESH_EXTENSIONS:
            has_primary = True
        manifest.append({"index": idx, "filename": filename, "ext": ext, "size": size})
    if not has_primary:
        raise ApiError(422, "validation_error", message="Cần ít nhất một tệp lưới 3D chính (.stl, .ply, .obj, .glb hoặc .gltf).")
    if total_bytes > settings.max_mesh_mb * 1024 * 1024:
        raise ApiError(413, "file_too_large", detail={"max_mb": settings.max_mesh_mb})
    try:
        names = ReconstructionNames(
            project_name=(body.get("project_name") or "").strip() or None,
            patient_name=(body.get("patient_name") or "").strip() or None,
        )
    except ValidationError as exc:
        raise ApiError(
            422, "validation_error",
            message=f"Tên dự án và tên bệnh nhân phải hợp lệ và không quá {RECONSTRUCTION_NAME_MAX_LENGTH} ký tự.",
            detail=exc.errors(include_input=False, include_url=False),
        ) from None
    unit = str(body.get("unit") or "auto").strip().lower()
    if unit not in ("auto", "mm", "cm", "m"):
        raise ApiError(422, "validation_error", message="Đơn vị kích thước không hợp lệ (auto, mm, cm, m).")
    orientation = str(body.get("orientation") or "auto").strip().lower()
    if orientation not in ALLOWED_ORIENTATION_MODES:
        raise ApiError(422, "validation_error", message="Chế độ chuẩn hóa hướng 3D không hợp lệ.")
    model_type_req = str(body.get("model_type") or "auto").strip().lower()
    if model_type_req not in ("auto", "facial", "cbct", "ios", "organ"):
        raise ApiError(422, "validation_error", message="Loại dữ liệu 3D không hợp lệ (auto, facial, cbct, ios, organ).")

    upload_id = new_job_id()
    folder = store.input_dir(upload_id)
    folder.mkdir(parents=True, exist_ok=True)
    for item in manifest:
        (folder / f"file_{item['index']}{item['ext']}").write_bytes(b"")
    (folder / MESH_CHUNK_META).write_text(json.dumps({
        "owner_id": str(store.actor_id),
        "files": manifest,
        "names": names.model_dump(),
        "unit": unit,
        "orientation": orientation,
        "model_type": model_type_req,
    }), encoding="utf-8")
    return {"upload_id": upload_id, "chunk_bytes": CHUNK_BYTES}


@router.put("/import-meshes/chunked/{upload_id}/{file_index}", summary="Gửi một phần của tệp 3D")
async def import_meshes_chunked_put(upload_id: str, file_index: int, request: Request, offset: int = 0):
    store = get_store(request)
    meta, folder = _mesh_chunk_meta(store, upload_id)
    files = meta.get("files") or []
    if not (0 <= file_index < len(files)):
        raise ApiError(404, "job_not_found")
    item = files[file_index]
    target = folder / f"file_{file_index}{item['ext']}"
    current = target.stat().st_size if target.exists() else 0
    if offset != current:
        raise ApiError(409, "chunk_offset_mismatch", detail={"received": current})
    written = 0
    with open(target, "ab") as fh:
        async for chunk in request.stream():
            written += len(chunk)
            if written > MAX_CHUNK_BYTES or current + written > item["size"]:
                fh.truncate(current)
                raise ApiError(413, "file_too_large", detail={"max_chunk_mb": MAX_CHUNK_BYTES // (1024 * 1024)})
            fh.write(chunk)
    return {"received": current + written}


@router.post("/import-meshes/chunked/{upload_id}/complete", status_code=201, response_model=JobDetail,
             summary="Hoàn tất tải tệp 3D theo phần và mở trong 3D Studio")
async def import_meshes_chunked_complete(upload_id: str, request: Request):
    store = get_store(request)
    meta, folder = _mesh_chunk_meta(store, upload_id)
    manifest = meta.get("files") or []
    paths: list[Path] = []
    orig_names: list[str] = []
    for item in manifest:
        target = folder / f"file_{item['index']}{item['ext']}"
        if not target.exists() or target.stat().st_size != item["size"]:
            raise ApiError(422, "upload_incomplete", detail={"file": item["filename"], "received": target.stat().st_size if target.exists() else 0})
        paths.append(target)
        orig_names.append(item["filename"])
    try:
        try:
            stats = await run_in_threadpool(
                import_clinical_meshes,
                paths,
                store.output_dir(upload_id),
                original_names=orig_names,
                unit=meta["unit"],
                orientation=meta["orientation"],
            )
        except ValueError as exc:
            code = "mesh_too_complex" if "tam giác" in str(exc) else "invalid_mesh"
            raise ApiError(422, code, message=str(exc)) from None

        from ..services.studio_viewer import default_render_mode_for_type, detect_model_type

        model_type_req = meta.get("model_type") or "auto"
        names_dict = meta.get("names") or {}
        resolved_model_type = (
            model_type_req
            if model_type_req in ("facial", "cbct", "ios", "organ")
            else detect_model_type(
                orig_names,
                has_texture=bool(stats.get("has_texture")),
                has_vertex_colors=(stats.get("color_mode") == "vertex_colors"),
                project_name=names_dict.get("project_name") or "",
                source="mesh_import",
            )
        )
        default_mode = default_render_mode_for_type(
            resolved_model_type,
            has_texture=bool(stats.get("has_texture")),
            has_vertex_colors=(stats.get("color_mode") == "vertex_colors"),
            has_varied_colors=bool(stats.get("has_varied_colors")),
            names=orig_names,
            project_name=names_dict.get("project_name") or "",
        )
        display_name = orig_names[0] if len(orig_names) == 1 else f"{orig_names[0]} (+{len(orig_names) - 1} tệp)"
        store.create(
            upload_id,
            display_name,
            ReconstructionOptions(engine="cpu", preset="deep").model_dump(),
            **names_dict,
        )
        shutil.rmtree(folder, ignore_errors=True)
        await run_in_threadpool(store.publish_outputs, upload_id)
        now = job_utcnow()
        data = store.update(
            upload_id,
            status="succeeded",
            stage=None,
            progress=1.0,
            started_at=now,
            finished_at=now,
            summary={
                **stats,
                "imported_files": orig_names,
                "model_type": resolved_model_type,
                "model_type_requested": model_type_req,
                "default_render_mode": default_mode,
            },
        )
        await run_in_threadpool(request.app.state.canvas_versions.ensure_original, upload_id)
    except BaseException:
        store.delete(upload_id, strict=False)
        raise
    return {**to_job(store, data), "can_delete": True}


# --- Direct CBCT / CT DICOM import (single/archive & chunked) ----------------
DICOM_CHUNK_META = ".dicom_chunk_upload.json"


def _parse_iso_hu(raw: object) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise ApiError(422, "validation_error", message="Ngưỡng HU (iso_hu) không hợp lệ.") from None
    if val != val or not (-700.0 <= val <= 2500.0):
        raise ApiError(422, "validation_error", message="Ngưỡng HU (iso_hu) phải nằm trong khoảng -700 đến 2500.")
    return val


async def _finalize_dicom_job(
    store: JobStore,
    request: Request,
    job_id: str,
    src_path: Path,
    original_name: str,
    names_dict: dict[str, Any],
    preset: str,
    iso_hu: float | None,
) -> dict[str, Any]:
    try:
        stats = await run_in_threadpool(
            import_dicom_study,
            src_path,
            store.output_dir(job_id),
            original_name=original_name,
            preset=preset,  # type: ignore[arg-type]
            iso_hu=iso_hu,
        )
    except ValueError as exc:
        raise ApiError(422, "invalid_dicom", message=str(exc)) from None

    default_mode = "vertexColor" if stats.get("has_varied_colors") else "boneIvory"
    store.create(
        job_id,
        original_name,
        ReconstructionOptions(engine="cpu", preset="deep").model_dump(),
        **names_dict,
    )
    shutil.rmtree(store.input_dir(job_id), ignore_errors=True)
    await run_in_threadpool(store.publish_outputs, job_id)
    now = job_utcnow()
    data = store.update(
        job_id,
        status="succeeded",
        stage=None,
        progress=1.0,
        started_at=now,
        finished_at=now,
        summary={
            **stats,
            "imported_files": [original_name],
            "model_type": "cbct",
            "model_type_requested": "cbct",
            "default_render_mode": default_mode,
        },
    )
    await run_in_threadpool(request.app.state.canvas_versions.ensure_original, job_id)
    return {**to_job(store, data), "can_delete": True}


def _dicom_chunk_meta(store: JobStore, upload_id: str) -> tuple[dict[str, Any], Path]:
    if not upload_id or "/" in upload_id or "\\" in upload_id or ".." in upload_id:
        raise ApiError(404, "job_not_found")
    folder = store.input_dir(upload_id)
    meta_path = folder / DICOM_CHUNK_META
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ApiError(404, "job_not_found") from None
    if meta.get("owner_id") != str(store.actor_id):
        raise ApiError(404, "job_not_found")
    return meta, folder / f"dicom_input{meta['ext']}"


@router.post(
    "/import-dicom",
    status_code=201,
    response_model=JobDetail,
    summary="Nhập trực tiếp phim CT / CBCT DICOM (.zip, .rar, .tar, .tgz, .dcm) kèm MPR",
)
async def import_dicom_job(request: Request, settings: Settings = Depends(get_settings)):
    store = get_store(request)
    job_id = new_job_id()
    try:
        upload = await receive_file_upload(
            request,
            file_field="file",
            dest_dir=store.input_dir(job_id),
            dest_stem="dicom_input",
            allowed_extensions=ALLOWED_DICOM_UPLOAD_EXTENSIONS,
            max_bytes=settings.max_dicom_mb * 1024 * 1024,
            max_mb=settings.max_dicom_mb,
        )
        try:
            names = ReconstructionNames(
                project_name=upload.fields.get("project_name", "").strip() or None,
                patient_name=upload.fields.get("patient_name", "").strip() or None,
            )
        except ValidationError as exc:
            raise ApiError(
                422, "validation_error",
                message=f"Tên dự án và tên bệnh nhân phải hợp lệ và không quá {RECONSTRUCTION_NAME_MAX_LENGTH} ký tự.",
                detail=exc.errors(include_input=False, include_url=False),
            ) from None
        preset = (upload.fields.get("preset") or "bone").strip().lower()
        if preset not in ALLOWED_DICOM_PRESETS:
            raise ApiError(422, "validation_error", message="Chế độ trích xuất DICOM không hợp lệ.")
        iso_hu = _parse_iso_hu(upload.fields.get("iso_hu"))
        return await _finalize_dicom_job(
            store, request, job_id, upload.path, upload.filename,
            names.model_dump(), preset, iso_hu,
        )
    except BaseException:
        store.delete(job_id, strict=False)
        raise


@router.post("/import-dicom/chunked/init", summary="Bắt đầu tải gói DICOM theo từng phần")
async def import_dicom_chunked_init(request: Request, settings: Settings = Depends(get_settings)):
    store = get_store(request)
    try:
        body = await request.json()
    except ValueError:
        raise ApiError(422, "validation_error", message="Yêu cầu phải là JSON.") from None
    filename = Path(str(body.get("filename") or "").replace("\\", "/")).name or "dicom_series.tar"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_DICOM_UPLOAD_EXTENSIONS:
        raise ApiError(415, "unsupported_file_type", detail={"allowed": sorted(ALLOWED_DICOM_UPLOAD_EXTENSIONS)})
    size = body.get("size")
    if not isinstance(size, int) or size <= 0:
        raise ApiError(422, "validation_error", message="Kích thước tệp DICOM không hợp lệ.")
    if size > settings.max_dicom_mb * 1024 * 1024:
        raise ApiError(413, "file_too_large", detail={"max_mb": settings.max_dicom_mb})
    try:
        names = ReconstructionNames(
            project_name=(body.get("project_name") or "").strip() or None,
            patient_name=(body.get("patient_name") or "").strip() or None,
        )
    except ValidationError as exc:
        raise ApiError(
            422, "validation_error",
            message=f"Tên dự án và tên bệnh nhân phải hợp lệ và không quá {RECONSTRUCTION_NAME_MAX_LENGTH} ký tự.",
            detail=exc.errors(include_input=False, include_url=False),
        ) from None
    preset = str(body.get("preset") or "bone").strip().lower()
    if preset not in ALLOWED_DICOM_PRESETS:
        raise ApiError(422, "validation_error", message="Chế độ trích xuất DICOM không hợp lệ.")
    iso_hu = _parse_iso_hu(body.get("iso_hu"))

    upload_id = new_job_id()
    folder = store.input_dir(upload_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"dicom_input{ext}").write_bytes(b"")
    (folder / DICOM_CHUNK_META).write_text(json.dumps({
        "owner_id": str(store.actor_id),
        "filename": filename,
        "ext": ext,
        "size": size,
        "names": names.model_dump(),
        "preset": preset,
        "iso_hu": iso_hu,
    }), encoding="utf-8")
    return {"upload_id": upload_id, "chunk_bytes": CHUNK_BYTES}


@router.put("/import-dicom/chunked/{upload_id}", summary="Gửi một phần gói DICOM")
async def import_dicom_chunked_put(upload_id: str, request: Request, offset: int = 0):
    store = get_store(request)
    meta, target = _dicom_chunk_meta(store, upload_id)
    current = target.stat().st_size if target.exists() else 0
    if offset != current:
        raise ApiError(409, "chunk_offset_mismatch", detail={"received": current})
    written = 0
    with open(target, "ab") as fh:
        async for chunk in request.stream():
            written += len(chunk)
            if written > MAX_CHUNK_BYTES or current + written > meta["size"]:
                fh.truncate(current)
                raise ApiError(413, "file_too_large", detail={"max_chunk_mb": MAX_CHUNK_BYTES // (1024 * 1024)})
            fh.write(chunk)
    return {"received": current + written}


@router.post("/import-dicom/chunked/{upload_id}/complete", status_code=201, response_model=JobDetail,
             summary="Hoàn tất tải gói DICOM và trích xuất 3D + MPR")
async def import_dicom_chunked_complete(upload_id: str, request: Request):
    store = get_store(request)
    meta, target = _dicom_chunk_meta(store, upload_id)
    if not target.exists() or target.stat().st_size != meta["size"]:
        raise ApiError(422, "upload_incomplete", detail={"received": target.stat().st_size if target.exists() else 0})
    try:
        (store.input_dir(upload_id) / DICOM_CHUNK_META).unlink(missing_ok=True)
        return await _finalize_dicom_job(
            store, request, upload_id, target, meta["filename"],
            meta.get("names") or {}, meta.get("preset") or "bone", meta.get("iso_hu"),
        )
    except BaseException:
        store.delete(upload_id, strict=False)
        raise


@router.get("", response_model=JobList, summary="Liệt kê job (mới nhất trước)")
def list_reconstructions(request: Request):
    store = get_store(request)
    return {"items": [to_job(store, j) for j in reversed(store.all())]}


@router.get("/{job_id}", response_model=JobDetail, summary="Trạng thái và tiến độ của job")
def get_reconstruction(job_id: str, request: Request):
    store = get_store(request)
    data = to_job(store, load_job(store, job_id))
    data["can_delete"] = can_delete_reconstruction(store, data)
    return data


@router.get("/{job_id}/files", response_model=OutputFileList, summary="Danh sách tệp kết quả")
def list_files(job_id: str, request: Request):
    store = get_store(request)
    data = load_job(store, job_id)
    require_succeeded(data)
    base = str(request.url_for("download_file", job_id=job_id, name="__name__"))
    return {
        "items": [
            {"name": item["name"], "size_bytes": item["size_bytes"], "url": base.replace("__name__", item["name"])}
            for item in store.output_metadata(job_id)
        ]
    }


@router.get("/{job_id}/files/{name}", name="download_file", summary="Tải một tệp kết quả")
def download_file(job_id: str, name: str, request: Request):
    if name == ARCHIVE_NAME:
        return download_archive(job_id, request)
    store = get_store(request)
    require_succeeded(load_job(store, job_id))
    path = store.output_file(job_id, name)  # only names from the listing: no path traversal
    if path is None:
        raise ApiError(404, "file_not_found")
    headers = {"Cache-Control": "private, no-store"} if name == "preview_frontal.png" else None
    return FileResponse(path, filename=path.name, headers=headers)


@router.get("/{job_id}/archive", summary="Tải toàn bộ kết quả (ZIP)")
def download_archive(job_id: str, request: Request):
    store = get_store(request)
    require_succeeded(load_job(store, job_id))
    archive = store.archive_file(job_id)
    return FileResponse(archive, filename=f"aruco_{job_id[:8]}_results.zip", media_type="application/zip")


@router.get("/{job_id}/input-video", summary="Tải video đầu vào nếu chính sách lưu giữ cho phép")
def download_input_video(job_id: str, request: Request):
    store = get_store(request)
    data = load_job(store, job_id)
    if not store.retain_input_video:
        raise ApiError(404, "file_not_found", message="Video đầu vào không được lưu giữ cho phiên này.")
    path = store.retained_input_video(job_id)
    if path is None:
        raise ApiError(404, "file_not_found", message="Video đầu vào không còn trong kho lưu trữ.")
    return FileResponse(path, filename=Path(data.get("input_filename") or path.name).name)


async def delete_project(job_id: str, request: Request, *, studio_only: bool = False) -> Response:
    from .studio_page import _save_lock

    store = get_store(request)
    worker = get_worker(request)

    def authorize() -> None:
        job = load_job(store, job_id)
        if studio_only:
            require_succeeded(job)
        if not can_delete_reconstruction(store, job):
            raise ApiError(403, "forbidden", "Chỉ người tạo mới có thể xóa dự án này.")

    def delete_files() -> None:
        with _save_lock(job_id):
            authorize()
            store.delete(job_id)

    def delete() -> None:
        if worker is None:
            delete_files()
            return
        authorize()
        # Retry if the worker starts the job between cancel() and acquiring its lock.
        for _ in range(3):
            if worker.cancel(job_id):
                with worker.lock:
                    if worker.current_job_id != job_id:
                        delete_files()
                        return
        raise ApiError(503, "internal_error", "Không dừng được job đang chạy, vui lòng thử lại.")

    await request.app.state.canvas_hub.delete_canvas(job_id, delete)
    return Response(status_code=204)


@router.delete("/{job_id}", status_code=204, summary="Xóa job (hủy nếu đang chạy)")
async def delete_reconstruction(job_id: str, request: Request):
    return await delete_project(job_id, request)
