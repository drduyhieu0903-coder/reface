"""The original Three.js Studio (61edf04) for a finished job, and saving its projects."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from ..collab.docs import project_marks
from ..collab.hub import Snapshot
from ..collab.models import CanvasDocRecord
from ..config import Settings, get_settings
from ..errors import ApiError
from ..services import studio_viewer as viewer
from ..services.dicom_import import DICOM_META_FILENAME, DICOM_VOLUME_FILENAME
from .reconstructions import load_job, require_succeeded
from ..sharing.access import require_canvas
from ..sharing.service import record, resolve_public_canvas

router = APIRouter(prefix="/reconstructions", tags=["studio"])
public_router = APIRouter(prefix="/public/canvas", tags=["public canvas"])

# Opened directly in a tab, the page still runs without the app origin's cookies.
PAGE_CSP = "sandbox allow-scripts allow-downloads allow-modals allow-popups"


_save_locks: dict[str, threading.Lock] = {}
_save_locks_guard = threading.Lock()


def _save_lock(job_id: str) -> threading.Lock:
    with _save_locks_guard:
        return _save_locks.setdefault(job_id, threading.Lock())


def _current_saved_at(store, job_id: str) -> str | None:
    return viewer.saved_at(_text(store.output_file(job_id, viewer.STUDIO_OBJ)))


def _text(path: Path | None) -> str:
    return path.read_text(encoding="utf-8", errors="ignore") if path else ""


_studio_html_cache: OrderedDict[tuple[str, ...], bytes] = OrderedDict()
_studio_html_cache_bytes = 0
_studio_html_cache_lock = threading.Lock()
_STUDIO_CACHE_MAX_ITEMS = 6
_STUDIO_CACHE_MAX_BYTES = 24 * 1024 * 1024


def _sha_prefix(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=12).hexdigest()


def render_studio_response(
    request: Request, obj_text: str, mtl_text: str, texture: bytes | None, state: dict | None,
    extra_headers: dict[str, str], *, height: int = viewer.DEFAULT_HEIGHT, guest: bool = False,
) -> Response:
    wants_gzip = "gzip" in request.headers.get("accept-encoding", "").lower()
    state_bytes = json.dumps(state, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii") if state else b""
    cache_key = (
        _sha_prefix(obj_text.encode("utf-8")),
        _sha_prefix(mtl_text.encode("utf-8")),
        _sha_prefix(texture) if texture else "",
        _sha_prefix(state_bytes),
        str(int(height)),
        "1" if guest else "0",
        "gz" if wants_gzip else "raw",
    )
    global _studio_html_cache_bytes
    with _studio_html_cache_lock:
        cached = _studio_html_cache.get(cache_key)
        if cached is not None:
            _studio_html_cache.move_to_end(cache_key)
    if cached is not None:
        headers = {"Cache-Control": "no-store", "Content-Security-Policy": PAGE_CSP,
                   "Vary": "Accept-Encoding", **extra_headers}
        if wants_gzip:
            headers["Content-Encoding"] = "gzip"
        return Response(cached, media_type="text/html; charset=utf-8", headers=headers)

    page = viewer.render_studio_html(obj_text, mtl_text, texture, height=height, state=state, guest=guest).encode("utf-8")
    headers = {"Cache-Control": "no-store", "Content-Security-Policy": PAGE_CSP,
               "Vary": "Accept-Encoding", **extra_headers}
    if wants_gzip:
        page = gzip.compress(page, compresslevel=5)
        headers["Content-Encoding"] = "gzip"

    if len(page) <= _STUDIO_CACHE_MAX_BYTES:
        with _studio_html_cache_lock:
            existing = _studio_html_cache.pop(cache_key, None)
            if existing is not None:
                _studio_html_cache_bytes -= len(existing)
            while _studio_html_cache and (
                len(_studio_html_cache) >= _STUDIO_CACHE_MAX_ITEMS
                or _studio_html_cache_bytes + len(page) > _STUDIO_CACHE_MAX_BYTES
            ):
                _, dropped = _studio_html_cache.popitem(last=False)
                _studio_html_cache_bytes -= len(dropped)
            _studio_html_cache[cache_key] = page
            _studio_html_cache_bytes += len(page)

    return Response(page, media_type="text/html; charset=utf-8", headers=headers)


def _studio_assets(store, job_id: str, source: str = "auto"):
    names = {item["name"] for item in store.output_metadata(job_id)}
    has_saved = viewer.STUDIO_OBJ in names
    if source == "saved" and not has_saved:
        raise ApiError(404, "file_not_found", message="Chưa có Project Studio đã lưu cho job này.")
    use_saved = has_saved and source != "original"
    obj_name, mtl_name = ((viewer.STUDIO_OBJ, viewer.STUDIO_MTL) if use_saved
                          else (viewer.ORIGINAL_OBJ, viewer.ORIGINAL_MTL))
    obj_path = store.output_file(job_id, obj_name) if obj_name in names else None
    if obj_path is None:
        raise ApiError(404, "result_not_available", message="Job này không có mô hình 3D để mở Studio.")
    obj_text = _text(obj_path)
    mtl_text = _text(store.output_file(job_id, mtl_name) if mtl_name in names else None)
    texture_name = viewer.texture_name_from_mtl(mtl_text)
    texture_path = store.output_file(job_id, texture_name) if texture_name in names else None
    texture = texture_path.read_bytes() if texture_path else None
    project_raw = None
    if use_saved and viewer.STUDIO_PROJECT in names:
        project_raw = store.output_file(job_id, viewer.STUDIO_PROJECT).read_bytes()
    return obj_text, mtl_text, texture, project_raw, use_saved, has_saved


_PUBLIC_HEADERS = {"Cache-Control": "private, no-store", "Referrer-Policy": "no-referrer",
                   "X-Robots-Tag": "noindex, nofollow, noarchive"}


def _public_job(request: Request, authorization: str | None) -> str | None:
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        return None
    with request.app.state.database.session() as session:
        return resolve_public_canvas(session, token)


@public_router.head("/studio")
def public_studio_access(request: Request, authorization: str | None = Header(None)):
    return Response(status_code=204 if _public_job(request, authorization) else 404, headers=_PUBLIC_HEADERS)


@public_router.get("/studio")
def public_studio(request: Request, authorization: str | None = Header(None),
                  model_id: str | None = Query(None),
                  height: int = Query(viewer.DEFAULT_HEIGHT, ge=480, le=1600)):
    room_job_id = _public_job(request, authorization)
    if room_job_id is None:
        return Response(status_code=404, headers=_PUBLIC_HEADERS)
    target_job_id = room_job_id
    if model_id and model_id != room_job_id:
        if not request.app.state.canvas_hub.is_active_model(room_job_id, model_id):
            return Response(status_code=404, headers=_PUBLIC_HEADERS)
        target_job_id = model_id
    with _save_lock(target_job_id):
        job_data = request.app.state.store.read(target_job_id)
        obj, mtl, texture, project, use_saved, _ = _studio_assets(request.app.state.store, target_job_id)
        latest = request.app.state.canvas_versions.latest(target_job_id)
        with request.app.state.database.session() as session:
            doc = session.get(CanvasDocRecord, target_job_id)
            marks = list(doc.marks.values()) if doc else None
    default_lighting = viewer.default_lighting_for_job(job_data, has_texture=texture is not None)
    state = viewer.studio_state(project or b"{}", marks=marks, default_lighting=default_lighting)
    headers = {**_PUBLIC_HEADERS, "Content-Security-Policy": f"sandbox allow-scripts; {viewer.GUEST_CSP}",
               "X-Canvas-Files-Version": str(latest.files_version if use_saved and latest else 0)}
    return render_studio_response(request, obj, mtl, texture, state, headers, height=height, guest=True)


def _resolve_public_model(request: Request, authorization: str | None, model_id: str | None) -> str | None:
    room_job_id = _public_job(request, authorization)
    if room_job_id is None:
        return None
    if model_id and model_id != room_job_id:
        if not request.app.state.canvas_hub.is_active_model(room_job_id, model_id):
            return None
        return model_id
    return room_job_id


@public_router.get("/dicom-meta")
def public_dicom_meta(request: Request, authorization: str | None = Header(None),
                      model_id: str | None = Query(None)):
    target_job_id = _resolve_public_model(request, authorization, model_id)
    if target_job_id is None:
        return Response(status_code=404, headers=_PUBLIC_HEADERS)
    path = request.app.state.store.output_file(target_job_id, DICOM_META_FILENAME)
    if path is None or not path.is_file():
        return Response(
            content=json.dumps({"has_volume": False}),
            media_type="application/json",
            headers=_PUBLIC_HEADERS,
        )
    return Response(content=path.read_text(encoding="utf-8"), media_type="application/json", headers=_PUBLIC_HEADERS)


@public_router.get("/dicom-volume")
def public_dicom_volume(request: Request, authorization: str | None = Header(None),
                        model_id: str | None = Query(None)):
    target_job_id = _resolve_public_model(request, authorization, model_id)
    if target_job_id is None:
        return Response(status_code=404, headers=_PUBLIC_HEADERS)
    path = request.app.state.store.output_file(target_job_id, DICOM_VOLUME_FILENAME)
    if path is None or not path.is_file():
        return Response(status_code=404, headers=_PUBLIC_HEADERS)
    gz_bytes = path.read_bytes()
    wants_gzip = "gzip" in request.headers.get("accept-encoding", "").lower()
    headers = {**_PUBLIC_HEADERS, "Vary": "Accept-Encoding"}
    if wants_gzip:
        headers["Content-Encoding"] = "gzip"
        return Response(gz_bytes, media_type="application/octet-stream", headers=headers)
    return Response(gzip.decompress(gz_bytes), media_type="application/octet-stream", headers=headers)


@router.get("/{job_id}/studio", summary="Trang Studio 3D (Three.js) đã nhúng mô hình, MTL và texture của job")
def studio_page(
    job_id: str,
    request: Request,
    source: Literal["auto", "saved", "original"] = Query(
        "auto", description="auto: bản đã lưu từ Studio nếu có, nếu không thì kết quả tái tạo gốc"),
    height: int = Query(viewer.DEFAULT_HEIGHT, ge=480, le=1600),
):
    require_canvas(request, job_id)
    store = request.app.state.store
    job_data = load_job(store, job_id)
    require_succeeded(job_data)
    with _save_lock(job_id):
        obj_text, mtl_text, texture, project_raw, use_saved, has_saved = _studio_assets(store, job_id, source)
        current_stamp = _current_saved_at(store, job_id)
        latest = request.app.state.canvas_versions.latest(job_id)
        doc = request.app.state.canvas_hub.docs.load(job_id)

    default_lighting = viewer.default_lighting_for_job(job_data, has_texture=texture is not None)
    state = viewer.studio_state(project_raw or b"{}", marks=list(doc.marks.values()), default_lighting=default_lighting)
    headers = {
        "X-Studio-Source": "saved" if use_saved else "original",
        "X-Studio-Has-Saved": "true" if has_saved else "false",
        "X-Canvas-Files-Version": str(latest.files_version if use_saved and latest else 0),
    }
    stamp = viewer.saved_at(obj_text) if use_saved else None
    if stamp:
        headers["X-Studio-Saved-At"] = stamp
    if current_stamp:
        headers["X-Studio-Current-Saved-At"] = current_stamp
    with request.app.state.database.session() as session:
        record(session, job_id, request.state.principal, "canvas_opened")
    return render_studio_response(request, obj_text, mtl_text, texture, state, headers, height=height)


@router.put("/{job_id}/studio/project", summary="Lưu Project Studio (lưới đã cắt/làm mịn, texture đã vá) vào kết quả job")
async def save_studio_project(job_id: str, request: Request, settings: Settings = Depends(get_settings)):
    await run_in_threadpool(require_canvas, request, job_id, edit=True)
    store = request.app.state.store
    require_succeeded(await run_in_threadpool(load_job, store, job_id))
    hub = request.app.state.canvas_hub
    versions = request.app.state.canvas_versions
    actor = request.state.principal
    token = request.headers.get("x-canvas-lock")

    def authorize() -> str | None:
        status = hub.check_lock(job_id, token)
        if status == "free":
            return None
        if status == "required":
            raise ApiError(428, "canvas_lock_required")
        holder = hub.lock_holder(job_id)
        if status != "ok" or holder is None or holder.user_id != actor.id:
            raise ApiError(423, "canvas_locked")
        return holder.conn

    holder_conn = authorize()
    try:
        reason = request.headers.get("x-canvas-reason", "refine")
        if reason not in ("refine", "crop", "weld", "heal"):
            raise ApiError(422, "invalid_canvas_reason", message="Loại chỉnh sửa canvas không hợp lệ.")
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            raise ApiError(415, "unsupported_file_type", message="Project Studio phải gửi dạng application/json.")
        limit = settings.max_mesh_mb * 1024 * 1024
        too_large = ApiError(413, "file_too_large", detail={"max_mb": settings.max_mesh_mb})
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            raise too_large
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > limit:
                raise too_large
            body.extend(chunk)

        def save():
            with _save_lock(job_id):
                require_canvas(request, job_id, edit=True)
                base = request.headers.get("x-studio-base-saved-at")
                if token is None and base is not None:
                    current = _current_saved_at(store, job_id)
                    if base != (current or "original"):
                        raise ApiError(409, "studio_conflict", detail={"saved_at": current})
                doc = hub.docs.load(job_id)
                marks = list(doc.marks.values())
                try:
                    outputs = viewer.prepare_project_outputs(bytes(body), marks_override=project_marks(marks),
                                                             include_lighting=token is None)
                except viewer.StudioProjectError as exc:
                    raise ApiError(422, exc.code, message=exc.message) from None
                versions.ensure_studio_baseline(job_id, marks=marks, doc_seq=doc.seq)
                version = versions.create(job_id, reason=reason, files=outputs.files, marks=marks, doc_seq=doc.seq,
                    actor=actor, saved_at=outputs.saved_at, publish=lambda: store.save_outputs(job_id, outputs.files))
                with request.app.state.database.session() as session:
                    record(session, job_id, actor, "studio_saved", {"saved_at": outputs.saved_at})
                    record(session, job_id, actor, "mesh_snapshot", {"version": version, "reason": reason})
                return Snapshot(version, outputs.saved_at), {
                    "version": version,
                    "saved_at": outputs.saved_at,
                    "vertices": outputs.vertices,
                    "faces": outputs.faces,
                    "has_texture": outputs.has_texture,
                    "files": sorted(outputs.files),
                }

        return await hub.commit_snapshot(job_id, authorize=authorize, write=save, token=token)
    finally:
        if holder_conn is not None and token is not None:
            await hub.release(job_id, token)
