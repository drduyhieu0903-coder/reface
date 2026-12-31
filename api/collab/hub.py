"""Single-process live rooms; room locks cover persistence AND broadcast order."""
from __future__ import annotations

import asyncio
import logging
import math
import re
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal, TypeVar

from anyio import BrokenResourceError, ClosedResourceError
from fastapi import WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from api.sharing.access import CanvasRole, resolve_canvas_access
from api.auth import Principal
from api.jobs.models import ReconstructionRecord
from api.models import User, utcnow
from api.sharing.service import resolve_public_canvas
from .docs import Applied, DocStore
from .marks import InvalidOp, parse_client_op
from .versions import VersionStore

ROOM_CAPACITY = 10
FLUSH_IDLE_SECONDS = 30
LOCK_TTL_SECONDS = 120
PERIODIC_VERSION_SECONDS = 600
PLAN_PHASES = ("preop", "osteotomy", "fixation", "postop", "note")
PLAN_STATUSES = ("proposed", "approved", "done")
MODEL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
PEER_COLORS = ("#2349F0", "#E5484D", "#30A46C", "#F76B15", "#8E4EC6", "#0090FF", "#D6409F", "#12A594", "#FFB224", "#6E56CF")
log = logging.getLogger(__name__)
SnapshotResult = TypeVar("SnapshotResult")
PEER_DISCONNECTED = (RuntimeError, OSError, WebSocketDisconnect, BrokenResourceError, ClosedResourceError)


@dataclass
class Peer:
    conn: str
    user_id: uuid.UUID
    email: str
    name: str
    role: CanvasRole
    color: str
    websocket: WebSocket

    def payload(self):
        return {"conn": self.conn, "name": self.name, "color": self.color, "role": self.role}


@dataclass
class GuestPeer:
    conn: str
    name: str
    color: str
    websocket: WebSocket
    role: CanvasRole = "viewer"

    def payload(self):
        return {"conn": self.conn, "name": self.name, "color": self.color, "role": "viewer", "guest": True}


class RoomFull(Exception):
    pass


@dataclass
class CanvasLock:
    token: str
    conn: str
    kind: Literal["mesh", "texture"]
    expires_at: float


@dataclass(frozen=True)
class Snapshot:
    version: int
    saved_at: str
    reset: Applied | None = None


@dataclass
class _Room:
    peers: dict[str, Peer] = field(default_factory=dict)
    guests: set[WebSocket] = field(default_factory=set)
    guest_peers: dict[str, GuestPeer] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    idle: asyncio.Task | None = None
    lease: CanvasLock | None = None
    lease_timer: asyncio.Task | None = None
    periodic: asyncio.Task | None = None
    last_version_at: float = 0.0
    chat: list[dict] = field(default_factory=list)
    chat_seq: int = 0
    plan: list[dict] = field(default_factory=list)
    plan_seq: int = 0
    active_model: dict | None = None
    dicom_state: dict | None = None
    rtc_peers: dict[str, dict] = field(default_factory=dict)
    hands: set[str] = field(default_factory=set)


_DICOM_CLIP_AXES = ("none", "axial", "coronal", "sagittal")
_DICOM_VIEW_MODES = ("2x2", "3d_slices", "row", "3d", "axial", "coronal", "sagittal", "panoramic", "ceph", "tmj", "transverse")
_DICOM_FILTERS = ("normal", "sharpen", "contrast")
_DICOM_CEPH_ORIENTS = ("lateral", "lateral_r", "lateral_l", "frontal")
_DICOM_CEPH_MODES = ("radiograph", "mip", "soft")
_DICOM_RENDER3D_MODES = ("bone", "ivory", "teeth", "soft_bone", "xray", "airway")


def _clean_pano_curve(raw: object) -> list[list[float]] | None:
    if not isinstance(raw, list) or not (3 <= len(raw) <= 16):
        return None
    pts: list[list[float]] = []
    for item in raw:
        if not isinstance(item, list) or len(item) != 2:
            return None
        fx, fz = item
        if isinstance(fx, bool) or isinstance(fz, bool) or not isinstance(fx, (int, float)) or not isinstance(fz, (int, float)):
            return None
        if not (math.isfinite(fx) and math.isfinite(fz)):
            return None
        pts.append([float(max(0.01, min(0.99, fx))), float(max(0.01, min(0.99, fz)))])
    return pts


def _clean_dicom_state(value: object) -> dict | None:
    if not isinstance(value, dict):
        return None
    def clamp_float(key: str, lo: float, hi: float, default: float) -> float | None:
        raw = value.get(key, default)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            return None
        return float(max(lo, min(hi, raw)))

    axial = clamp_float("axial", 0.0, 1.0, 0.5)
    coronal = clamp_float("coronal", 0.0, 1.0, 0.5)
    sagittal = clamp_float("sagittal", 0.0, 1.0, 0.5)
    wl = clamp_float("wl", -1500.0, 4000.0, 500.0)
    ww = clamp_float("ww", 1.0, 8000.0, 2000.0)
    pano_thickness_mm = clamp_float("pano_thickness_mm", 1.0, 50.0, 20.0)
    pano_pos = clamp_float("pano_pos", 0.0, 1.0, 0.5)
    ceph_tilt = clamp_float("ceph_tilt", -25.0, 25.0, 0.0)
    tmj_angle = clamp_float("tmj_angle", 0.0, 60.0, 22.0)
    tmj_offset = clamp_float("tmj_offset", -1.0, 1.0, 0.0)
    render3d_thresh = clamp_float("render3d_thresh", -500.0, 2200.0, 460.0)
    render3d_opacity = clamp_float("render3d_opacity", 0.05, 1.0, 0.35)
    if None in (axial, coronal, sagittal, wl, ww, pano_thickness_mm, pano_pos, ceph_tilt, tmj_angle, tmj_offset, render3d_thresh, render3d_opacity):
        return None
    clip_axis = value.get("clip_axis", "none")
    if clip_axis not in _DICOM_CLIP_AXES:
        clip_axis = "none"
    view_mode = value.get("view_mode", "2x2")
    if view_mode not in _DICOM_VIEW_MODES:
        view_mode = "2x2"
    filt = value.get("filter", "normal")
    if filt not in _DICOM_FILTERS:
        filt = "normal"
    ceph_orient = value.get("ceph_orient", "lateral")
    if ceph_orient not in _DICOM_CEPH_ORIENTS:
        ceph_orient = "lateral"
    ceph_mode = value.get("ceph_mode", "radiograph")
    if ceph_mode not in _DICOM_CEPH_MODES:
        ceph_mode = "radiograph"
    render3d_mode = value.get("render3d_mode", "bone")
    if render3d_mode not in _DICOM_RENDER3D_MODES:
        render3d_mode = "bone"
    raw_preset = value.get("preset", "bone")
    preset = raw_preset.strip()[:32] if isinstance(raw_preset, str) and raw_preset.strip() else "bone"
    return {
        "axial": axial,
        "coronal": coronal,
        "sagittal": sagittal,
        "wl": wl,
        "ww": ww,
        "preset": preset,
        "clip_axis": clip_axis,
        "clip_flip": bool(value.get("clip_flip", False)),
        "show_planes": bool(value.get("show_planes", False)),
        "mip": bool(value.get("mip", False)),
        "view_mode": view_mode,
        "crosshairs": bool(value.get("crosshairs", True)),
        "invert": bool(value.get("invert", False)),
        "filter": filt,
        "pano_curve": _clean_pano_curve(value.get("pano_curve")),
        "pano_thickness_mm": pano_thickness_mm,
        "pano_mip": bool(value.get("pano_mip", False)),
        "pano_pos": pano_pos,
        "ceph_orient": ceph_orient,
        "ceph_mode": ceph_mode,
        "ceph_tilt": ceph_tilt,
        "tmj_angle": tmj_angle,
        "tmj_offset": tmj_offset,
        "render3d_mode": render3d_mode,
        "render3d_thresh": render3d_thresh,
        "render3d_opacity": render3d_opacity,
        "use_mesh_studio": bool(value.get("use_mesh_studio", False)),
    }


def _valid_vec3(value: object) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 3:
        return None
    out: list[float] = []
    for v in value:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 1e6:
            return None
        out.append(float(v))
    return out


def _clean_camera(value: object) -> dict | None:
    if not isinstance(value, dict):
        return None
    position = _valid_vec3(value.get("position"))
    target = _valid_vec3(value.get("target"))
    zoom = value.get("zoom")
    if position is None or target is None:
        return None
    if isinstance(zoom, bool) or not isinstance(zoom, (int, float)) or not math.isfinite(zoom) or not (0 < zoom <= 1e7):
        return None
    return {"position": position, "target": target, "zoom": float(zoom)}


class CanvasHub:
    def __init__(self, docs: DocStore, *, versions: VersionStore, flush_idle_seconds: float = FLUSH_IDLE_SECONDS,
                 clock: Callable[[], float] = time.monotonic,
                 periodic_seconds: float = PERIODIC_VERSION_SECONDS, check_seconds: float = 60):
        self.docs = docs
        self.versions = versions
        self.flush_idle_seconds = flush_idle_seconds
        self.clock = clock
        self.periodic_seconds = periodic_seconds
        self.check_seconds = check_seconds
        self.rooms: dict[str, _Room] = {}

    @asynccontextmanager
    async def _locked(self, job_id: str):
        # A waiter may hold an old room after the last peer leaves. Retry the
        # registry lookup under its lock so joins cannot create split rooms.
        while True:
            room = self.rooms.setdefault(job_id, _Room())
            await room.lock.acquire()
            if self.rooms.get(job_id) is room:
                break
            room.lock.release()
        try:
            yield room
        finally:
            if not room.peers and not room.guests and room.idle is None and self.rooms.get(job_id) is room:
                self.rooms.pop(job_id, None)
            room.lock.release()

    def _all_participants(self, room: _Room) -> list[dict]:
        return [p.payload() for p in room.peers.values()] + [g.payload() for g in room.guest_peers.values()]

    async def _send_signal(self, room: _Room, to_conn: str, payload: dict) -> None:
        target = room.peers.get(to_conn) or room.guest_peers.get(to_conn)
        if target is None:
            return
        try:
            await target.websocket.send_json(payload)
        except PEER_DISCONNECTED:
            pass

    async def _broadcast(self, room, message, *, exclude=None):
        kind = message["t"]
        fields = {"op": ("t", "seq", "op"), "snapshot": ("t", "version")}.get(kind)
        if fields:
            event = {key: message[key] for key in fields}
            for guest in list(room.guests):
                try:
                    await guest.send_json(event)
                except PEER_DISCONNECTED:
                    room.guests.discard(guest)
        elif kind in ("presence", "chat.msg", "rtc.peers", "rtc.signal", "rtc.relay", "rtc.hands", "rtc.mute_all", "camera.sync", "dicom.sync", "cursor", "model.switch", "plan.add", "plan.update", "plan.delete"):
            for gpeer in list(room.guest_peers.values()):
                if gpeer.conn != exclude:
                    try:
                        await gpeer.websocket.send_json(message)
                    except PEER_DISCONNECTED:
                        pass
        for peer in list(room.peers.values()):
            if peer.conn != exclude:
                try:
                    await peer.websocket.send_json(message)
                except PEER_DISCONNECTED:
                    # The endpoint's finally removes the disconnected peer.
                    pass

    async def _presence(self, room):
        await self._broadcast(room, {"t": "presence", "peers": self._all_participants(room)})

    def _active_lease(self, room: _Room) -> CanvasLock | None:
        lease = room.lease
        holder = room.peers.get(lease.conn) if lease else None
        if holder and holder.role != "viewer" and lease.expires_at > self.clock():
            return lease
        return None

    def check_lock(self, job_id: str, token: str | None) -> Literal["ok", "locked", "required", "free"]:
        room = self.rooms.get(job_id)
        if token is None:
            return "required" if room and room.peers else "free"
        lease = self._active_lease(room) if room else None
        return "ok" if lease and lease.token == token else "locked"

    def lock_holder(self, job_id: str) -> Peer | None:
        room = self.rooms.get(job_id)
        if room and (lease := self._active_lease(room)):
            return room.peers[lease.conn]
        return None

    def is_active_model(self, room_job_id: str, model_id: str) -> bool:
        if model_id == room_job_id:
            return True
        room = self.rooms.get(room_job_id)
        if not room or not room.active_model:
            return False
        return room.active_model.get("job_id") == model_id

    def _lock_message(self, room: _Room) -> dict:
        lease = self._active_lease(room)
        return {"t": "lock", "by": room.peers[lease.conn].payload() if lease else None,
                "kind": lease.kind if lease else None}

    def _cancel_lease_timer(self, room: _Room) -> None:
        if room.lease_timer is not None:
            if room.lease_timer is not asyncio.current_task():
                room.lease_timer.cancel()
            room.lease_timer = None

    async def _clear_lease(self, room: _Room) -> None:
        room.lease = None
        self._cancel_lease_timer(room)
        await self._broadcast(room, self._lock_message(room))

    async def _expire_lease(self, room: _Room) -> None:
        if room.lease and self._active_lease(room) is None:
            await self._clear_lease(room)

    def _schedule_lease_timer(self, job_id: str, room: _Room, lease: CanvasLock) -> None:
        self._cancel_lease_timer(room)

        async def expire():
            while (delay := lease.expires_at - self.clock()) > 0:
                await asyncio.sleep(delay)
            async with self._locked(job_id) as current:
                if current is room and current.lease is lease:
                    await self._expire_lease(current)

        room.lease_timer = asyncio.create_task(expire())

    async def _handle_lock(self, job_id: str, room: _Room, peer: Peer, message: dict) -> None:
        await self._expire_lease(room)
        lease = room.lease
        action = message["t"]
        if action == "lock.request":
            kind = message.get("kind")
            if peer.role == "viewer" or kind not in ("mesh", "texture"):
                reason = "forbidden" if peer.role == "viewer" else "invalid"
                await peer.websocket.send_json({"t": "nack", "cid": "", "reason": reason})
                return
            if lease and (lease.conn != peer.conn or lease.kind != kind):
                holder = room.peers[lease.conn]
                await peer.websocket.send_json({"t": "lock.denied", "by": holder.payload()})
                return
            if lease is None:
                lease = room.lease = CanvasLock(uuid.uuid4().hex, peer.conn, kind, self.clock() + LOCK_TTL_SECONDS)
                self._schedule_lease_timer(job_id, room, lease)
            await peer.websocket.send_json({"t": "lock.granted", "token": lease.token, "kind": lease.kind})
            await self._broadcast(room, self._lock_message(room))
        elif lease and lease.conn == peer.conn and message.get("token") == lease.token:
            if action == "lock.release":
                await self._clear_lease(room)
            else:
                lease.expires_at = self.clock() + LOCK_TTL_SECONDS
                self._schedule_lease_timer(job_id, room, lease)

    async def release(self, job_id: str, token: str) -> None:
        async with self._locked(job_id) as room:
            if room.lease and room.lease.token == token:
                await self._clear_lease(room)

    async def broadcast_snapshot(self, job_id: str, version: int, saved_at: str, by: str | None) -> None:
        async with self._locked(job_id) as room:
            await self._emit_snapshot(room, Snapshot(version, saved_at), by)

    async def _emit_snapshot(self, room: _Room, snapshot: Snapshot, by: str | None) -> None:
        room.last_version_at = self.clock()
        await self._broadcast(room, {"t": "snapshot", "version": snapshot.version,
                                     "saved_at": snapshot.saved_at, "by": by})

    async def broadcast_reset(self, job_id: str, applied: Applied) -> None:
        async with self._locked(job_id) as room:
            await self._emit_reset(job_id, room, applied)

    async def _emit_reset(self, job_id: str, room: _Room, applied: Applied) -> None:
        await self._broadcast(room, {"t": "op", "seq": applied.seq, "actor": None, "cid": "", "op": applied.op})
        if room.peers:
            self._schedule_flush(job_id, room)

    async def commit_snapshot(self, job_id: str, *, authorize: Callable[[], str | None],
                              write: Callable[[], tuple[Snapshot, SnapshotResult]],
                              token: str | None = None) -> SnapshotResult:
        """Order model changes, mark operations, and notifications for one canvas."""
        async with self._locked(job_id) as room:
            by = authorize()
            snapshot, result = await run_in_threadpool(write)
            if token is not None and room.lease and room.lease.token == token:
                await self._clear_lease(room)
            if snapshot.reset is not None:
                await self._emit_reset(job_id, room, snapshot.reset)
            await self._emit_snapshot(room, snapshot, by)
            return result

    async def tick(self, job_id: str) -> int | None:
        async with self._locked(job_id) as room:
            if not room.peers or self.clock() - room.last_version_at < self.periodic_seconds:
                return None

            def save_periodic():
                doc = self.docs.load(job_id)
                latest = self.versions.latest(job_id)
                if doc.seq <= (latest.doc_seq if latest else 0):
                    return None
                marks = list(doc.marks.values())
                if latest is None or latest.version == 0:
                    legacy = self.versions.ensure_studio_baseline(job_id, marks=marks, doc_seq=doc.seq)
                    if legacy is not None:
                        return legacy
                return self.versions.create(job_id, reason="periodic", marks=marks, doc_seq=doc.seq, actor=None)

            version = await run_in_threadpool(save_periodic)
            if version is not None:
                room.last_version_at = self.clock()
            return version

    def _schedule_periodic(self, job_id: str, room: _Room) -> None:
        room.last_version_at = self.clock()

        async def check():
            while True:
                await asyncio.sleep(self.check_seconds)
                try:
                    await self.tick(job_id)
                except Exception:
                    log.exception("Could not create periodic version for canvas %s", job_id)

        room.periodic = asyncio.create_task(check())

    def _cancel_periodic(self, room: _Room) -> None:
        if room.periodic is not None:
            room.periodic.cancel()
            room.periodic = None

    async def join(self, job_id: str, peer: Peer) -> None:
        async with self._locked(job_id) as room:
            if len(room.peers) >= ROOM_CAPACITY:
                raise RoomFull
            doc = await run_in_threadpool(self.docs.load, job_id)
            def current_access():
                with self.docs.database.session() as session:
                    user = session.get(User, peer.user_id)
                    if user is None or not user.is_active:
                        return None
                    principal = Principal(user.id, user.email, user.role, uuid.UUID(int=0), utcnow(), user.is_active, user.created_at)
                    return resolve_canvas_access(session, job_id, principal)
            access = await run_in_threadpool(current_access)
            if access is None:
                raise PermissionError
            peer.role = access.role
            peer.color = next((c for c in PEER_COLORS if c not in {p.color for p in room.peers.values()} | {g.color for g in room.guest_peers.values()}), PEER_COLORS[0])
            await self._expire_lease(room)
            latest = await run_in_threadpool(self.versions.latest, job_id)
            room.peers[peer.conn] = peer
            await peer.websocket.send_json({"t": "welcome", "you": peer.payload(), "seq": doc.seq,
                "marks": list(doc.marks.values()), "peers": self._all_participants(room),
                "files_version": latest.files_version if latest else 0,
                "chat": list(room.chat),
                "plan": list(room.plan),
                "active_model": room.active_model,
                "dicom_state": room.dicom_state,
                "rtc_peers": dict(room.rtc_peers),
                "rtc_hands": sorted(room.hands)})
            if self._active_lease(room):
                await peer.websocket.send_json(self._lock_message(room))
            await self._presence(room)
            if room.periodic is None:
                self._schedule_periodic(job_id, room)

    async def join_guest(self, job_id: str, token: str, websocket: WebSocket, name: str = "Bác sĩ khách") -> GuestPeer:
        clean_name = (name or "").strip()[:40] or "Bác sĩ khách"
        async with self._locked(job_id) as room:
            def current_access():
                with self.docs.database.session() as session:
                    return resolve_public_canvas(session, token)
            if await run_in_threadpool(current_access) != job_id:
                raise PermissionError
            if len(room.guests) >= ROOM_CAPACITY:
                raise RoomFull
            doc = await run_in_threadpool(self.docs.load, job_id)
            latest = await run_in_threadpool(self.versions.latest, job_id)
            used_colors = {p.color for p in room.peers.values()} | {g.color for g in room.guest_peers.values()}
            color = next((c for c in PEER_COLORS if c not in used_colors), PEER_COLORS[len(room.guest_peers) % len(PEER_COLORS)])
            guest = GuestPeer(f"g_{uuid.uuid4().hex[:12]}", clean_name, color, websocket)
            room.guests.add(websocket)
            room.guest_peers[guest.conn] = guest
            marks = [{key: mark[key] for key in ("id", "kind", "data")} for mark in doc.marks.values()]
            await websocket.send_json({
                "t": "welcome",
                "you": guest.payload(),
                "seq": doc.seq,
                "marks": marks,
                "peers": self._all_participants(room),
                "files_version": latest.files_version if latest else 0,
                "chat": list(room.chat),
                "plan": list(room.plan),
                "active_model": room.active_model,
                "dicom_state": room.dicom_state,
                "rtc_peers": dict(room.rtc_peers),
                "rtc_hands": sorted(room.hands),
            })
            await self._presence(room)
            return guest

    async def handle_guest(self, job_id: str, guest: GuestPeer, message: dict) -> None:
        async with self._locked(job_id) as room:
            if guest.conn not in room.guest_peers:
                return
            kind = message.get("t")
            if kind == "guest.name":
                raw = message.get("name")
                if isinstance(raw, str):
                    clean = raw.strip()[:40]
                    if clean and clean != guest.name:
                        guest.name = clean
                        await self._presence(room)
            elif kind == "chat.send":
                raw_text = message.get("text")
                if not isinstance(raw_text, str):
                    await guest.websocket.close(4400)
                    return
                text = raw_text.strip()[:800]
                if not text:
                    return
                room.chat_seq += 1
                msg = {
                    "id": room.chat_seq,
                    "conn": guest.conn,
                    "name": guest.name,
                    "color": guest.color,
                    "role": "viewer",
                    "guest": True,
                    "text": text,
                    "at": utcnow().isoformat(),
                }
                room.chat.append(msg)
                if len(room.chat) > 200:
                    del room.chat[:-200]
                await self._broadcast(room, {"t": "chat.msg", "msg": msg})
            elif kind == "plan.add":
                raw_text = message.get("text")
                if not isinstance(raw_text, str):
                    await guest.websocket.close(4400)
                    return
                text = raw_text.strip()[:500]
                if not text:
                    return
                phase = message.get("phase") if message.get("phase") in PLAN_PHASES else "note"
                raw_model = message.get("model_label")
                model_label = raw_model.strip()[:80] if isinstance(raw_model, str) and raw_model.strip() else None
                room.plan_seq += 1
                item = {
                    "id": room.plan_seq,
                    "conn": guest.conn,
                    "name": guest.name,
                    "color": guest.color,
                    "role": "viewer",
                    "guest": True,
                    "phase": phase,
                    "text": text,
                    "status": "proposed",
                    "model_label": model_label,
                    "at": utcnow().isoformat(),
                }
                room.plan.append(item)
                if len(room.plan) > 200:
                    del room.plan[:-200]
                await self._broadcast(room, {"t": "plan.add", "item": item})
            elif kind == "plan.update":
                item_id = message.get("id")
                target = next((it for it in room.plan if it["id"] == item_id), None)
                if target is None or target.get("conn") != guest.conn:
                    return
                raw_text = message.get("text")
                if isinstance(raw_text, str) and raw_text.strip():
                    target["text"] = raw_text.strip()[:500]
                if message.get("phase") in PLAN_PHASES:
                    target["phase"] = message["phase"]
                await self._broadcast(room, {"t": "plan.update", "item": dict(target)})
            elif kind == "plan.delete":
                item_id = message.get("id")
                target = next((it for it in room.plan if it["id"] == item_id), None)
                if target is None or target.get("conn") != guest.conn:
                    return
                room.plan.remove(target)
                await self._broadcast(room, {"t": "plan.delete", "id": item_id})
            elif kind == "rtc.state":
                if bool(message.get("active")):
                    room.rtc_peers[guest.conn] = {
                        "audio": bool(message.get("audio")),
                        "video": bool(message.get("video")),
                    }
                else:
                    room.rtc_peers.pop(guest.conn, None)
                await self._broadcast(room, {"t": "rtc.peers", "peers": dict(room.rtc_peers)})
            elif kind == "rtc.hand":
                raised = bool(message.get("raised"))
                if raised:
                    room.hands.add(guest.conn)
                else:
                    room.hands.discard(guest.conn)
                await self._broadcast(room, {
                    "t": "rtc.hands",
                    "hands": sorted(room.hands),
                    "by": guest.name,
                    "conn": guest.conn,
                    "raised": raised,
                })
            elif kind == "rtc.signal":
                sig_kind = message.get("kind")
                to_conn = message.get("to")
                payload = message.get("payload")
                if sig_kind not in ("offer", "answer", "candidate", "leave") or not isinstance(payload, (dict, type(None))):
                    await guest.websocket.close(4400)
                    return
                if sig_kind == "leave":
                    room.rtc_peers.pop(guest.conn, None)
                    await self._broadcast(room, {"t": "rtc.signal", "from": guest.conn, "kind": "leave", "payload": None}, exclude=guest.conn)
                    await self._broadcast(room, {"t": "rtc.peers", "peers": dict(room.rtc_peers)})
                elif isinstance(to_conn, str) and to_conn != guest.conn and (to_conn in room.peers or to_conn in room.guest_peers):
                    await self._send_signal(room, to_conn, {
                        "t": "rtc.signal",
                        "from": guest.conn,
                        "kind": sig_kind,
                        "payload": payload,
                    })
            elif kind == "rtc.relay":
                relay_kind = message.get("kind")
                to_conn = message.get("to")
                data = message.get("data")
                sr = message.get("sr")
                if (
                    relay_kind not in ("video", "audio")
                    or not isinstance(data, str)
                    or not (0 < len(data) <= 65536)
                    or not isinstance(to_conn, str)
                    or to_conn == guest.conn
                ):
                    return
                if relay_kind == "video" and not data.startswith("data:image/jpeg;base64,"):
                    return
                if to_conn == "*":
                    msg: dict = {"t": "rtc.relay", "from": guest.conn, "kind": relay_kind, "data": data}
                    if relay_kind == "audio" and isinstance(sr, int) and 8000 <= sr <= 48000:
                        msg["sr"] = sr
                    await self._broadcast(room, msg, exclude=guest.conn)
                elif to_conn in room.peers or to_conn in room.guest_peers:
                    msg = {"t": "rtc.relay", "from": guest.conn, "kind": relay_kind, "data": data}
                    if relay_kind == "audio" and isinstance(sr, int) and 8000 <= sr <= 48000:
                        msg["sr"] = sr
                    await self._send_signal(room, to_conn, msg)

    async def leave_guest(self, job_id: str, websocket: WebSocket, conn: str | None = None) -> None:
        if job_id not in self.rooms:
            return
        async with self._locked(job_id) as room:
            room.guests.discard(websocket)
            if conn is None:
                conn = next((k for k, g in room.guest_peers.items() if g.websocket is websocket), None)
            had_rtc = False
            had_hand = False
            if conn is not None:
                room.guest_peers.pop(conn, None)
                had_rtc = room.rtc_peers.pop(conn, None) is not None
                had_hand = conn in room.hands
                room.hands.discard(conn)
            if room.peers or room.guest_peers:
                if had_rtc and conn is not None:
                    await self._broadcast(room, {"t": "rtc.signal", "from": conn, "kind": "leave", "payload": None})
                    await self._broadcast(room, {"t": "rtc.peers", "peers": dict(room.rtc_peers)})
                if had_hand:
                    await self._broadcast(room, {"t": "rtc.hands", "hands": sorted(room.hands)})
                await self._presence(room)

    async def close_guests(self, room: _Room, code: int) -> None:
        removed_conns = list(room.guest_peers.keys())
        for guest in list(room.guests):
            try:
                await guest.close(code)
            except PEER_DISCONNECTED:
                pass
        room.guests.clear()
        room.guest_peers.clear()
        had_rtc = False
        had_hand = False
        for conn in removed_conns:
            if conn in room.hands:
                room.hands.discard(conn)
                had_hand = True
            if room.rtc_peers.pop(conn, None) is not None:
                had_rtc = True
                if room.peers:
                    await self._broadcast(room, {"t": "rtc.signal", "from": conn, "kind": "leave", "payload": None})
        if room.peers:
            if had_rtc:
                await self._broadcast(room, {"t": "rtc.peers", "peers": dict(room.rtc_peers)})
            if had_hand:
                await self._broadcast(room, {"t": "rtc.hands", "hands": sorted(room.hands)})
            await self._presence(room)

    def _cancel_idle(self, room):
        if room.idle is not None:
            room.idle.cancel()
            room.idle = None

    def _schedule_flush(self, job_id, room):
        self._cancel_idle(room)

        async def flush_later():
            try:
                await asyncio.sleep(self.flush_idle_seconds)
                async with self._locked(job_id) as current:
                    if current is room:
                        await run_in_threadpool(self.docs.flush, job_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Could not flush live canvas %s", job_id)
        room.idle = asyncio.create_task(flush_later())

    async def leave(self, job_id: str, conn: str) -> None:
        if job_id not in self.rooms:
            return
        async with self._locked(job_id) as room:
            room.peers.pop(conn, None)
            had_rtc = room.rtc_peers.pop(conn, None) is not None
            had_hand = conn in room.hands
            room.hands.discard(conn)
            await self._expire_lease(room)
            if room.peers or room.guest_peers:
                if had_rtc:
                    await self._broadcast(room, {"t": "rtc.signal", "from": conn, "kind": "leave", "payload": None})
                    await self._broadcast(room, {"t": "rtc.peers", "peers": dict(room.rtc_peers)})
                if had_hand:
                    await self._broadcast(room, {"t": "rtc.hands", "hands": sorted(room.hands)})
                await self._presence(room)
            else:
                self._cancel_idle(room)
                self._cancel_periodic(room)
                try:
                    await run_in_threadpool(self.docs.flush, job_id)
                finally:
                    if not room.guests:
                        self.rooms.pop(job_id, None)

    async def handle(self, job_id: str, peer: Peer, message: dict) -> None:
        async with self._locked(job_id) as room:
            if peer.conn not in room.peers:
                return
            kind = message.get("t")
            if kind in ("lock.request", "lock.release", "lock.renew"):
                await self._handle_lock(job_id, room, peer, message)
            elif kind == "op":
                cid, expect = message.get("cid"), message.get("expect")
                if not isinstance(cid, str):
                    await peer.websocket.close(4400)
                    return
                reason = None
                if peer.role == "viewer":
                    reason = "forbidden"
                elif expect is not None and (type(expect) is not int or expect < -1):
                    reason = "invalid"
                else:
                    try:
                        op = parse_client_op(message.get("op"))
                    except InvalidOp:
                        reason = "invalid"
                    else:
                        result = await run_in_threadpool(self.docs.apply, job_id, op, expect=expect,
                                                          actor_id=peer.user_id, by=peer.conn)
                        if isinstance(result, Applied):
                            await self._broadcast(room, {"t": "op", "seq": result.seq, "actor": peer.conn,
                                                          "cid": cid, "op": result.op})
                            self._schedule_flush(job_id, room)
                        else:
                            reason = result.reason
                if reason:
                    await peer.websocket.send_json({"t": "nack", "cid": cid, "reason": reason})
            elif kind == "cursor":
                p = message.get("p")
                if p is not None and (not isinstance(p, list) or len(p) != 3 or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 1e6 for v in p)):
                    await peer.websocket.close(4400)
                    return
                await self._broadcast(room, {"t": "cursor", "conn": peer.conn, "p": p}, exclude=peer.conn)
            elif kind == "chat.send":
                raw_text = message.get("text")
                if not isinstance(raw_text, str):
                    await peer.websocket.close(4400)
                    return
                text = raw_text.strip()[:800]
                if not text:
                    return
                room.chat_seq += 1
                msg = {
                    "id": room.chat_seq,
                    "conn": peer.conn,
                    "name": peer.name,
                    "color": peer.color,
                    "role": peer.role,
                    "text": text,
                    "at": utcnow().isoformat(),
                }
                room.chat.append(msg)
                if len(room.chat) > 200:
                    del room.chat[:-200]
                await self._broadcast(room, {"t": "chat.msg", "msg": msg})
            elif kind == "plan.add":
                raw_text = message.get("text")
                if not isinstance(raw_text, str):
                    await peer.websocket.close(4400)
                    return
                text = raw_text.strip()[:500]
                if not text:
                    return
                phase = message.get("phase") if message.get("phase") in PLAN_PHASES else "osteotomy"
                raw_model = message.get("model_label")
                model_label = raw_model.strip()[:80] if isinstance(raw_model, str) and raw_model.strip() else None
                initial_status = "approved" if peer.role in ("owner", "editor") and message.get("status") == "approved" else "proposed"
                room.plan_seq += 1
                item = {
                    "id": room.plan_seq,
                    "conn": peer.conn,
                    "name": peer.name,
                    "color": peer.color,
                    "role": peer.role,
                    "phase": phase,
                    "text": text,
                    "status": initial_status,
                    "model_label": model_label,
                    "at": utcnow().isoformat(),
                }
                room.plan.append(item)
                if len(room.plan) > 200:
                    del room.plan[:-200]
                await self._broadcast(room, {"t": "plan.add", "item": item})
            elif kind == "plan.update":
                item_id = message.get("id")
                target = next((it for it in room.plan if it["id"] == item_id), None)
                if target is None:
                    return
                is_mod = peer.role in ("owner", "editor")
                if not is_mod and target.get("conn") != peer.conn:
                    return
                raw_text = message.get("text")
                if isinstance(raw_text, str) and raw_text.strip():
                    target["text"] = raw_text.strip()[:500]
                if message.get("phase") in PLAN_PHASES:
                    target["phase"] = message["phase"]
                if is_mod and message.get("status") in PLAN_STATUSES:
                    target["status"] = message["status"]
                await self._broadcast(room, {"t": "plan.update", "item": dict(target)})
            elif kind == "plan.delete":
                item_id = message.get("id")
                target = next((it for it in room.plan if it["id"] == item_id), None)
                if target is None:
                    return
                if peer.role not in ("owner", "editor") and target.get("conn") != peer.conn:
                    return
                room.plan.remove(target)
                await self._broadcast(room, {"t": "plan.delete", "id": item_id})
            elif kind == "model.switch":
                if peer.role not in ("owner", "editor"):
                    return
                raw_id = message.get("job_id")
                target_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else job_id
                if target_id == job_id:
                    room.active_model = None
                    room.dicom_state = None
                    raw_title = message.get("title")
                    title = raw_title.strip()[:120] if isinstance(raw_title, str) and raw_title.strip() else "Ca chính"
                    await self._broadcast(room, {"t": "model.switch", "job_id": job_id, "title": title, "by": peer.name})
                    return
                if not MODEL_ID_RE.fullmatch(target_id):
                    return
                def verify_target():
                    with self.docs.database.session() as session:
                        user = session.get(User, peer.user_id)
                        if user is None or not user.is_active:
                            return None
                        principal = Principal(user.id, user.email, user.role, uuid.UUID(int=0), utcnow(), user.is_active, user.created_at)
                        if resolve_canvas_access(session, target_id, principal) is None:
                            return None
                        rec = session.get(ReconstructionRecord, target_id)
                        if rec is None or rec.status != "succeeded":
                            return None
                        return (rec.payload or {}).get("project_name") or target_id
                verified_title = await run_in_threadpool(verify_target)
                if verified_title is None:
                    return
                room.active_model = {"job_id": target_id, "title": str(verified_title)[:120]}
                room.dicom_state = None
                await self._broadcast(room, {"t": "model.switch", "job_id": target_id, "title": room.active_model["title"], "by": peer.name})
            elif kind == "rtc.state":
                active = bool(message.get("active"))
                if active:
                    room.rtc_peers[peer.conn] = {
                        "audio": bool(message.get("audio")),
                        "video": bool(message.get("video")),
                    }
                else:
                    room.rtc_peers.pop(peer.conn, None)
                await self._broadcast(room, {"t": "rtc.peers", "peers": dict(room.rtc_peers)})
            elif kind == "rtc.hand":
                raised = bool(message.get("raised"))
                if raised:
                    room.hands.add(peer.conn)
                else:
                    room.hands.discard(peer.conn)
                await self._broadcast(room, {
                    "t": "rtc.hands",
                    "hands": sorted(room.hands),
                    "by": peer.name,
                    "conn": peer.conn,
                    "raised": raised,
                })
            elif kind == "rtc.mute_all":
                if peer.role not in ("owner", "editor"):
                    return
                for other_conn, state in list(room.rtc_peers.items()):
                    if other_conn != peer.conn:
                        room.rtc_peers[other_conn] = {**state, "audio": False}
                await self._broadcast(room, {"t": "rtc.mute_all", "by": peer.name, "from": peer.conn}, exclude=peer.conn)
                await self._broadcast(room, {"t": "rtc.peers", "peers": dict(room.rtc_peers)})
            elif kind == "camera.sync":
                if peer.role not in ("owner", "editor"):
                    return
                clean_cam = _clean_camera(message.get("camera"))
                if clean_cam is None:
                    return
                await self._broadcast(room, {
                    "t": "camera.sync",
                    "from": peer.conn,
                    "by": peer.name,
                    "camera": clean_cam,
                }, exclude=peer.conn)
            elif kind == "dicom.sync":
                if peer.role not in ("owner", "editor"):
                    return
                clean_state = _clean_dicom_state(message.get("state"))
                if clean_state is None:
                    return
                room.dicom_state = clean_state
                await self._broadcast(room, {
                    "t": "dicom.sync",
                    "from": peer.conn,
                    "by": peer.name,
                    "state": clean_state,
                }, exclude=peer.conn)
            elif kind == "rtc.signal":
                sig_kind = message.get("kind")
                to_conn = message.get("to")
                payload = message.get("payload")
                if sig_kind not in ("offer", "answer", "candidate", "leave") or not isinstance(payload, (dict, type(None))):
                    await peer.websocket.close(4400)
                    return
                if sig_kind == "leave":
                    room.rtc_peers.pop(peer.conn, None)
                    await self._broadcast(room, {"t": "rtc.signal", "from": peer.conn, "kind": "leave", "payload": None}, exclude=peer.conn)
                    await self._broadcast(room, {"t": "rtc.peers", "peers": dict(room.rtc_peers)})
                elif isinstance(to_conn, str) and to_conn != peer.conn and (to_conn in room.peers or to_conn in room.guest_peers):
                    await self._send_signal(room, to_conn, {
                        "t": "rtc.signal",
                        "from": peer.conn,
                        "kind": sig_kind,
                        "payload": payload,
                    })
            elif kind == "rtc.relay":
                relay_kind = message.get("kind")
                to_conn = message.get("to")
                data = message.get("data")
                sr = message.get("sr")
                if (
                    relay_kind not in ("video", "audio")
                    or not isinstance(data, str)
                    or not (0 < len(data) <= 65536)
                    or not isinstance(to_conn, str)
                    or to_conn == peer.conn
                ):
                    return
                if relay_kind == "video" and not data.startswith("data:image/jpeg;base64,"):
                    return
                if to_conn == "*":
                    msg = {"t": "rtc.relay", "from": peer.conn, "kind": relay_kind, "data": data}
                    if relay_kind == "audio" and isinstance(sr, int) and 8000 <= sr <= 48000:
                        msg["sr"] = sr
                    await self._broadcast(room, msg, exclude=peer.conn)
                elif to_conn in room.peers or to_conn in room.guest_peers:
                    msg = {"t": "rtc.relay", "from": peer.conn, "kind": relay_kind, "data": data}
                    if relay_kind == "audio" and isinstance(sr, int) and 8000 <= sr <= 48000:
                        msg["sr"] = sr
                    await self._send_signal(room, to_conn, msg)
            else:
                await peer.websocket.close(4400)

    async def _kick(self, room, email, code):
        count = 0
        for conn, peer in list(room.peers.items()):
            if peer.email == email:
                room.peers.pop(conn)
                room.rtc_peers.pop(conn, None)
                room.hands.discard(conn)
                try:
                    await peer.websocket.close(code)
                except PEER_DISCONNECTED:
                    pass
                count += 1
        await self._expire_lease(room)
        if not room.peers:
            self._cancel_periodic(room)
        else:
            await self._broadcast(room, {"t": "rtc.peers", "peers": dict(room.rtc_peers)})
            await self._broadcast(room, {"t": "rtc.hands", "hands": sorted(room.hands)})
        await self._presence(room)
        return count

    async def kick(self, job_id: str, email: str, code: int = 4403) -> int:
        async with self._locked(job_id) as room:
            return await self._kick(room, email, code)

    async def _set_role(self, room, email, role):
        for peer in room.peers.values():
            if peer.email == email and peer.role != "owner":
                peer.role = role
                try:
                    await peer.websocket.send_json({"t": "role", "role": role})
                except PEER_DISCONNECTED:
                    pass
        await self._expire_lease(room)
        await self._presence(room)

    async def set_role(self, job_id: str, email: str, role: Literal["viewer", "editor"]) -> None:
        async with self._locked(job_id) as room:
            await self._set_role(room, email, role)

    async def _close_room(self, job_id: str, room: _Room, code: int) -> None:
        self._cancel_idle(room)
        self._cancel_lease_timer(room)
        self._cancel_periodic(room)
        await self.close_guests(room, code)
        for peer in list(room.peers.values()):
            try:
                await peer.websocket.close(code)
            except PEER_DISCONNECTED:
                pass
        room.peers.clear()
        self.rooms.pop(job_id, None)

    async def delete_canvas(self, job_id: str, delete: Callable[[], None]) -> None:
        async with self._locked(job_id) as room:
            await run_in_threadpool(delete)
            await self._close_room(job_id, room, 4404)

    async def close_room(self, job_id: str, code: int = 4404) -> None:
        async with self._locked(job_id) as room:
            await self._close_room(job_id, room, code)

    async def shutdown(self) -> None:
        for job_id in list(self.rooms):
            await self.close_room(job_id, code=1001)
            await run_in_threadpool(self.docs.flush, job_id)
