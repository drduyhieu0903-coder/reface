"""Canvas-only access; reconstruction details and downloads remain owner scoped."""
from fastapi import APIRouter, Header, Query, Request, Response
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from sqlalchemy import select

from api.collab.docs import project_marks
from api.collab.hub import Snapshot
from api.collab.marks import Mark
from api.collab.versions import VersionStore
from api.errors import ApiError
from api.jobs.models import ReconstructionRecord
from api.jobs.store import JobStore
from api.models import User
import gzip
import json

from api.schemas import (AuditList, CanvasInfo, CanvasPublicLink, CanvasPublicLinkInput, CanvasRestoreResult,
                         CanvasUpdateInput, CanvasVersionList, RevokeInput, ShareInput, ShareItem, ShareList,
                         SharedCanvasList)
from api.services.dicom_import import DICOM_META_FILENAME, DICOM_VOLUME_FILENAME
from api.services import studio_viewer as viewer
from api.sharing.access import require_canvas
from api.sharing import service
from .reconstructions import delete_project, load_job, require_succeeded
from .studio_page import _save_lock, _text, render_studio_response

router = APIRouter(prefix="/canvases", tags=["canvases"])


@router.get("/shared-with-me", response_model=SharedCanvasList)
def shared_with_me(request: Request):
    with request.app.state.database.session() as session:
        return {"items": service.shared_with(session, request.state.principal)}


@router.get("/{job_id}", response_model=CanvasInfo)
def canvas_info(job_id: str, request: Request):
    access = require_canvas(request, job_id)
    with request.app.state.database.session() as session:
        job = session.get(ReconstructionRecord, job_id)
        if job is None:
            raise ApiError(404, "job_not_found")
        owner = session.get(User, job.owner_id) if job.owner_id else None
        is_owner = job.owner_id == request.state.principal.id
        return {"id": job.id, "project_name": job.payload.get("project_name"),
                "patient_name": job.payload.get("patient_name") if is_owner else None,
                "status": job.status,
                "role": access.role, "owner_name": (owner.name or owner.email) if owner else "",
                "model_type": viewer.resolve_job_model_type(job.payload),
                "created_at": job.created_at,
                "can_delete": job.status == "succeeded" and is_owner}


@router.patch("/{job_id}", response_model=CanvasInfo, summary="Cập nhật tên, loại file 3D và áp bộ lọc màu tương ứng")
def update_canvas(job_id: str, body: CanvasUpdateInput, request: Request):
    access = require_canvas(request, job_id)
    principal = request.state.principal
    with request.app.state.database.session() as session:
        job = session.get(ReconstructionRecord, job_id)
        if job is None:
            raise ApiError(404, "job_not_found")
        if job.owner_id != principal.id:
            raise ApiError(403, "forbidden", message="Chỉ chủ sở hữu mới có thể chỉnh sửa dự án này.")
        payload = dict(job.payload)
        fields_set = body.model_fields_set
        if "project_name" in fields_set:
            clean_name = (body.project_name or "").strip()
            if not clean_name:
                raise ApiError(422, "validation_error", message="Tên dự án không được để trống.")
            payload["project_name"] = clean_name
        if "patient_name" in fields_set:
            clean_patient = (body.patient_name or "").strip()
            payload["patient_name"] = clean_patient or None

        summary = dict(payload.get("summary") or {})
        if body.model_type is not None:
            has_tex = bool(summary.get("has_texture"))
            has_vcol = summary.get("color_mode") == "vertex_colors"
            has_varied = bool(summary.get("has_varied_colors"))
            organ_names: list[str] = []
            if isinstance(payload.get("input_filename"), str):
                organ_names.append(payload["input_filename"])
            for key in ("imported_files", "layer_names"):
                raw_list = summary.get(key)
                if isinstance(raw_list, list):
                    organ_names.extend(str(item) for item in raw_list if item)
            default_mode = viewer.default_render_mode_for_type(
                body.model_type,
                has_texture=has_tex,
                has_vertex_colors=has_vcol,
                has_varied_colors=has_varied,
                names=organ_names,
                project_name=str(payload.get("project_name") or ""),
            )
            summary["model_type"] = body.model_type
            summary["model_type_requested"] = body.model_type
            summary["default_render_mode"] = default_mode
            payload["summary"] = summary

            if body.apply_color_filter:
                store = request.app.state.store
                with _save_lock(job_id):
                    proj_path = store.output_file(job_id, viewer.STUDIO_PROJECT)
                    if proj_path is not None and proj_path.is_file():
                        try:
                            proj_data = json.loads(proj_path.read_text(encoding="utf-8"))
                            if isinstance(proj_data, dict):
                                ls = dict(proj_data.get("lightingSettings") or {})
                                ls["renderMode"] = default_mode
                                if body.model_type == "cbct":
                                    ls["brightness"] = 0.25
                                    ls["contrast"] = 1.50
                                elif body.model_type == "ios":
                                    ls["brightness"] = 0.75
                                    ls["contrast"] = 0.30
                                    ls.setdefault("iosArch", 0)
                                    ls.setdefault("iosGumLevel", 0.48)
                                elif body.model_type == "organ":
                                    ls["brightness"] = 0.88
                                    ls["contrast"] = 0.85
                                else:
                                    ls["brightness"] = 1.0
                                    ls["contrast"] = 1.0
                                proj_data["lightingSettings"] = ls
                                proj_path.write_text(json.dumps(proj_data, ensure_ascii=False), encoding="utf-8")
                                if store.storage_enabled:
                                    store.publish_outputs(job_id)
                        except (OSError, ValueError):
                            pass

        job.payload = payload
        owner = session.get(User, job.owner_id) if job.owner_id else None
        result = {
            "id": job.id,
            "project_name": job.payload.get("project_name"),
            "patient_name": job.payload.get("patient_name"),
            "status": job.status,
            "role": access.role,
            "owner_name": (owner.name or owner.email) if owner else "",
            "model_type": viewer.resolve_job_model_type(job.payload),
            "created_at": job.created_at,
            "can_delete": job.status == "succeeded" and job.owner_id == principal.id,
        }
    return result


@router.delete("/{job_id}", status_code=204, summary="Xóa dự án Studio đã hoàn tất")
async def delete_canvas(job_id: str, request: Request):
    return await delete_project(job_id, request, studio_only=True)


@router.get("/{job_id}/preview")
def canvas_preview(job_id: str, request: Request):
    require_canvas(request, job_id)
    path = request.app.state.store.output_file(job_id, "preview_frontal.png")
    if path is None:
        raise ApiError(404, "file_not_found")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, no-store"})


@router.get("/{job_id}/dicom-meta")
def canvas_dicom_meta(job_id: str, request: Request):
    require_canvas(request, job_id)
    path = request.app.state.store.output_file(job_id, DICOM_META_FILENAME)
    if path is None or not path.is_file():
        return {"has_volume": False}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"has_volume": False}


@router.get("/{job_id}/dicom-volume")
def canvas_dicom_volume(job_id: str, request: Request):
    require_canvas(request, job_id)
    path = request.app.state.store.output_file(job_id, DICOM_VOLUME_FILENAME)
    if path is None or not path.is_file():
        raise ApiError(404, "file_not_found", message="Ca này không có dữ liệu thể tích DICOM MPR.")
    gz_bytes = path.read_bytes()
    wants_gzip = "gzip" in request.headers.get("accept-encoding", "").lower()
    headers = {"Vary": "Accept-Encoding", "Cache-Control": "private, max-age=3600"}
    if wants_gzip:
        headers["Content-Encoding"] = "gzip"
        return Response(gz_bytes, media_type="application/octet-stream", headers=headers)
    return Response(gzip.decompress(gz_bytes), media_type="application/octet-stream", headers=headers)


def _get_version(versions: VersionStore, job_id: str, number: int):
    if number == 0:
        versions.ensure_original(job_id)
    entry = versions.get(job_id, number)
    if entry is None:
        raise ApiError(404, "version_not_found")
    return entry


@router.get("/{job_id}/versions", response_model=CanvasVersionList)
def canvas_versions(job_id: str, request: Request):
    require_canvas(request, job_id)
    require_succeeded(load_job(request.app.state.store, job_id))
    versions = request.app.state.canvas_versions
    with _save_lock(job_id):
        doc = request.app.state.canvas_hub.docs.load(job_id)
        versions.ensure_studio_baseline(job_id, marks=list(doc.marks.values()), doc_seq=doc.seq)
        items = versions.list(job_id)
    actor = request.state.principal
    return {"items": [{
        "version": item.version, "reason": item.reason, "detail": item.detail,
        "created_by_name": item.created_by_name, "created_at": item.created_at,
        "files_version": item.files_version, "mine": item.created_by == actor.id,
    } for item in items]}


@router.get("/{job_id}/versions/{number}/studio")
def view_version(job_id: str, number: int, request: Request,
                 height: int = Query(viewer.DEFAULT_HEIGHT, ge=480, le=1600)):
    require_canvas(request, job_id)
    require_succeeded(load_job(request.app.state.store, job_id))
    versions = request.app.state.canvas_versions
    version, marks = _get_version(versions, job_id, number)
    original = version.files_version == 0
    try:
        files = versions.files(job_id, number)
        obj = files.get(viewer.ORIGINAL_OBJ if original else viewer.STUDIO_OBJ)
        if obj is None:
            raise ApiError(404, "version_not_found")
        obj_text = _text(obj)
        mtl_text = _text(files.get(viewer.ORIGINAL_MTL if original else viewer.STUDIO_MTL))
        texture_name = viewer.texture_name_from_mtl(mtl_text)
        texture = files[texture_name].read_bytes() if texture_name in files else None
        project = files[viewer.STUDIO_PROJECT].read_bytes() if viewer.STUDIO_PROJECT in files else b"{}"
    except (FileNotFoundError, KeyError):
        raise ApiError(404, "version_not_found") from None
    state = viewer.studio_state(project, marks=marks)
    return render_studio_response(request, obj_text, mtl_text, texture, state,
                                  {"X-Studio-Source": "original" if original else "saved"}, height=height)


def _restore_files(store: JobStore, versions: VersionStore, job_id: str, number: int, original: bool,
                   live_marks: list[Mark] | None) -> str | None:
    if original:
        original_mtl = _text(store.output_file(job_id, viewer.ORIGINAL_MTL))
        removed = {viewer.STUDIO_OBJ, viewer.STUDIO_MTL, viewer.STUDIO_PROJECT}
        if viewer.texture_name_from_mtl(original_mtl) != viewer.STUDIO_TEXTURE:
            removed.add(viewer.STUDIO_TEXTURE)
        keep = frozenset(item["name"] for item in store.output_metadata(job_id)) - removed
        store.prune_outputs(job_id, keep)
        return None

    paths = versions.files(job_id, number)
    if viewer.STUDIO_OBJ not in paths:
        raise ApiError(404, "version_not_found")
    if live_marks is not None:
        if viewer.STUDIO_PROJECT not in paths:
            raise ApiError(404, "version_not_found")
        try:
            outputs = viewer.prepare_project_outputs(paths[viewer.STUDIO_PROJECT].read_bytes(),
                                                    marks_override=project_marks(live_marks))
        except viewer.StudioProjectError as exc:
            raise ApiError(422, exc.code, message=exc.message) from None
        store.save_outputs(job_id, outputs.files)
        return outputs.saved_at
    store.save_outputs(job_id, {name: path.read_bytes() for name, path in paths.items()})
    return viewer.saved_at(_text(paths[viewer.STUDIO_OBJ]))


@router.post("/{job_id}/versions/{number}/restore", response_model=CanvasRestoreResult)
async def restore_version(job_id: str, number: int, request: Request, keep_marks: bool = False,
                          expected_files: int | None = Header(None, alias="X-Canvas-Expect-Files")):
    await run_in_threadpool(require_canvas, request, job_id, edit=True)
    store = request.app.state.store
    require_succeeded(await run_in_threadpool(load_job, store, job_id))
    versions = request.app.state.canvas_versions
    hub = request.app.state.canvas_hub
    actor = request.state.principal
    await run_in_threadpool(_get_version, versions, job_id, number)

    def authorize() -> None:
        holder = hub.lock_holder(job_id)
        if holder is not None:
            raise ApiError(423, "canvas_locked", detail={"by": holder.payload()})

    def write():
        with _save_lock(job_id):
            require_canvas(request, job_id, edit=True)
            target, saved_marks = _get_version(versions, job_id, number)
            doc = hub.docs.load(job_id)
            current_marks = list(doc.marks.values())
            versions.ensure_studio_baseline(job_id, marks=current_marks, doc_seq=doc.seq)
            latest = versions.latest(job_id)
            if expected_files is not None and expected_files != latest.files_version:
                raise ApiError(409, "version_conflict")
            stamp = _restore_files(store, versions, job_id, number, target.files_version == 0,
                                   current_marks if keep_marks else None)
            if not keep_marks and doc.seq > latest.doc_seq:
                # Defer retention until the restore has recorded its reference to the target.
                versions.create(job_id, reason="periodic", actor=None, files_from=latest.version,
                                marks=current_marks, doc_seq=doc.seq, detail={"before_restore": True}, prune=False)
            reset = None if keep_marks else hub.docs.reset(job_id, saved_marks, actor.id)
            version = versions.create(job_id, reason="restore", actor=actor, files_from=number,
                marks=current_marks if keep_marks else saved_marks, doc_seq=doc.seq if reset is None else reset.seq,
                saved_at=stamp, detail={"from": number, "undo": keep_marks})
            with request.app.state.database.session() as session:
                service.record(session, job_id, actor, "version_restored", {"from": number, "version": version})
            return Snapshot(version, stamp or "original", reset), {"version": version}

    return await hub.commit_snapshot(job_id, authorize=authorize, write=write)


@router.get("/{job_id}/shares", response_model=ShareList)
def shares(job_id: str, request: Request):
    require_canvas(request, job_id, manage=True)
    with request.app.state.database.session() as session:
        return {"items": service.list_shares(session, job_id)}


@router.get("/{job_id}/public-link", response_model=CanvasPublicLink)
def get_public_link(job_id: str, request: Request, response: Response):
    require_canvas(request, job_id, manage=True)
    response.headers["Cache-Control"] = "private, no-store"
    with request.app.state.database.session() as session:
        return {"token": service.public_link_token(session, job_id)}


@router.put("/{job_id}/public-link", response_model=CanvasPublicLink)
async def update_public_link(job_id: str, body: CanvasPublicLinkInput, request: Request, response: Response):
    def write():
        require_canvas(request, job_id, manage=True)
        with request.app.state.database.session() as session:
            return service.set_public_link(session, job_id, body.enabled, request.state.principal)

    response.headers["Cache-Control"] = "private, no-store"
    hub = request.app.state.canvas_hub
    async with hub._locked(job_id) as room:
        token = await run_in_threadpool(write)
        if token is None:
            await hub.close_guests(room, 4404)
    return {"token": token}


@router.post("/{job_id}/shares", response_model=ShareItem)
async def put_share(job_id: str, body: ShareInput, request: Request):
    def write():
        require_canvas(request, job_id, manage=True)
        with request.app.state.database.session() as session:
            service.put_share(session, job_id, body.email, body.role, request.state.principal)
            session.flush()
            item = next(item for item in service.list_shares(session, job_id) if item["email"] == body.email)
            user = session.scalar(select(User).where(User.email == body.email))
            role = "viewer" if user and user.role == "patient" else body.role
        return item, role
    hub = request.app.state.canvas_hub
    async with hub._locked(job_id) as room:
        item, role = await run_in_threadpool(write)
        await hub._set_role(room, body.email, role)
    return item


@router.post("/{job_id}/shares/revoke", status_code=204)
async def revoke_share(job_id: str, body: RevokeInput, request: Request):
    def write():
        require_canvas(request, job_id, manage=True)
        with request.app.state.database.session() as session:
            if not service.revoke_share(session, job_id, body.email, request.state.principal):
                raise ApiError(404, "share_not_found")
    hub = request.app.state.canvas_hub
    async with hub._locked(job_id) as room:
        await run_in_threadpool(write)
        await hub._kick(room, body.email, 4403)
    return Response(status_code=204)


@router.get("/{job_id}/audit", response_model=AuditList)
def audit(job_id: str, request: Request):
    require_canvas(request, job_id, manage=True)
    with request.app.state.database.session() as session:
        return {"items": service.audit_log(session, job_id)}
