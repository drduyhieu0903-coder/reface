"""PostgreSQL job metadata with filesystem or private R2-backed scientific artifacts.

No video, mesh, texture or log bytes are stored in the database. A scoped store
is used by HTTP callers; the dispatcher uses an unscoped internal store.

When R2 is configured, object storage is authoritative for artifact bytes and the
job directory is a working cache. A missing object is reported, never recreated.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import uuid
import zipfile
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..db import Database
from ..storage import (StorageConfig, StorageError, StorageObjectMissing, StoredObject,
                       build_storage, classify_artifact, object_key, safe_name)
from .models import ArtifactRecord, CameraProfileRecord, LegacyImportRecord, ReconstructionRecord

JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
TERMINAL = {"succeeded", "failed", "cancelled"}
INPUT_VIDEO_SUFFIXES = {".mp4", ".mov", ".avi"}
ARCHIVE_NAME = "results.zip"
RETIRED_OUTPUT_NAMES = frozenset({"asymmetry.json", "asymmetry_report.pdf", "asymmetry_heatmap.ply"})
# Intermediate processing directories never become durable artifacts.
INTERMEDIATE_DIRS = {"frames", "sfm"}

log = logging.getLogger("api.store")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_job_id() -> str:
    return uuid.uuid4().hex


def _timestamp(value: str | datetime) -> datetime:
    value = datetime.fromisoformat(value) if isinstance(value, str) else value
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


def _default_project_name(job_id: str, created_at: datetime) -> str:
    local_date = created_at.astimezone(timezone(timedelta(hours=7)))
    return f"Bản quét {local_date:%d/%m} · {job_id[:8].upper()}"


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class JobStore:
    def __init__(
        self,
        root: Path,
        database_url: str | None = None,
        *,
        database: Database | None = None,
        storage_config: StorageConfig | None = None,
        storage: Any | None = None,
    ):
        if database is None:
            if database_url is None:
                from ..config import get_settings
                database_url = get_settings().database_url
            database = Database(database_url)
        self.database = database
        self.database_url = database.engine.url.render_as_string(hide_password=False)
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        if storage_config is None and storage is None:
            storage_config = StorageConfig()
        self.storage_config = storage_config
        self.storage = storage if storage is not None else build_storage(storage_config)
        if self.storage is not None and storage_config is None:
            storage_config = getattr(self.storage, "config", None)
            self.storage_config = storage_config
        self.actor_id: uuid.UUID | None = None
        self.is_admin = True  # only the dispatcher receives this internal, unscoped store

    # ---- scoping / storage helpers -------------------------------------------
    @property
    def storage_enabled(self) -> bool:
        return self.storage is not None

    @property
    def retain_input_video(self) -> bool:
        return bool(self.storage_config and self.storage_config.retain_input_video)

    def scoped(self, user_id: uuid.UUID | str, is_admin: bool) -> JobStore:
        scoped = JobStore(self.root, database=self.database, storage_config=self.storage_config,
                          storage=self.storage)
        scoped.actor_id = uuid.UUID(str(user_id))
        scoped.is_admin = is_admin
        return scoped

    def worker_state(self) -> dict[str, Any] | None:
        """Secrets are passed to the isolated child in memory, never persisted."""
        return self.storage_config.to_worker_dict() if self.storage_config else None

    def _visible(self, row: ReconstructionRecord) -> bool:
        return self.is_admin or (self.actor_id is not None and row.owner_id == self.actor_id)

    def job_dir(self, job_id: str) -> Path:
        if not JOB_ID_RE.fullmatch(job_id):
            raise KeyError(job_id)
        path = self.root / job_id
        if path.resolve() != path:
            raise KeyError(job_id)  # never follow a storage-directory symlink
        return path

    def input_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "input"

    def output_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "output"

    @staticmethod
    def _payload(row: ReconstructionRecord) -> dict[str, Any]:
        data = dict(row.payload)
        options = dict(data.get("options") or {})
        options.setdefault("engine", data.get("engine", "cpu"))
        data["options"] = options
        data["engine"] = options["engine"]
        data["owner_id"] = str(row.owner_id) if row.owner_id else None
        return data

    # ---- job records ----------------------------------------------------------
    def exists(self, job_id: str) -> bool:
        return self.read(job_id) is not None

    def read(self, job_id: str) -> dict[str, Any] | None:
        try:
            self.job_dir(job_id)
        except KeyError:
            return None
        with self.database.session() as session:
            row = session.get(ReconstructionRecord, job_id)
            return self._payload(row) if row is not None and self._visible(row) else None

    def write(self, job_id: str, data: dict[str, Any]) -> None:
        self.job_dir(job_id)
        with self.database.session() as session:
            row = session.scalar(select(ReconstructionRecord).where(ReconstructionRecord.id == job_id).with_for_update())
            if row is not None and not self._visible(row):
                raise KeyError(job_id)
            payload = dict(data)
            payload.pop("owner_id", None)  # ownership is trusted relational data, never a JSON override
            if row is None:
                row = ReconstructionRecord(id=job_id, owner_id=self.actor_id,
                    status=payload["status"], payload=payload,
                    created_at=_timestamp(payload["created_at"]), updated_at=_timestamp(utcnow()))
                session.add(row)
            else:
                row.payload = payload
                row.status = payload["status"]
                row.updated_at = _timestamp(utcnow())
            session.flush()
            if row.status in TERMINAL:
                self._index_artifacts(session, job_id)

    def update(self, job_id: str, **fields: Any) -> dict[str, Any]:
        with self.database.session() as session:
            row = session.scalar(select(ReconstructionRecord).where(ReconstructionRecord.id == job_id).with_for_update())
            if row is None or not self._visible(row):
                raise KeyError(job_id)
            payload = dict(row.payload)
            fields.pop("owner_id", None)
            payload.update(fields)
            row.payload = payload
            row.status = payload["status"]
            row.updated_at = _timestamp(utcnow())
            if row.status in TERMINAL:
                self._index_artifacts(session, job_id)
            return self._payload(row)

    def fail(self, job_id: str, code: str, detail: Any = None, message: str | None = None) -> dict[str, Any]:
        from ..errors import MESSAGES
        return self.update(job_id, status="failed", finished_at=utcnow(), error={
            "code": code, "message": message or MESSAGES.get(code, code), "detail": detail,
        })

    def create(
        self, job_id: str, input_filename: str, options: dict[str, Any], *,
        project_name: str | None = None, patient_name: str | None = None,
    ) -> dict[str, Any]:
        self.input_dir(job_id).mkdir(parents=True, exist_ok=True)
        self.output_dir(job_id).mkdir(parents=True, exist_ok=True)
        created_at = utcnow()
        data = {"id": job_id, "status": "queued", "stage": None, "progress": 0.0,
            "input_filename": input_filename, "engine": options.get("engine", "cpu"),
            "project_name": project_name or _default_project_name(job_id, _timestamp(created_at)),
            "patient_name": patient_name, "options": {"engine": "cpu", **options}, "created_at": created_at,
            "started_at": None, "finished_at": None, "error": None}
        calibration = self.input_dir(job_id) / "camera_calibration.json"
        if calibration.is_file() and not calibration.is_symlink():
            # Preserve the small metadata snapshot after ephemeral inputs are purged.
            data["camera_calibration"] = json.loads(calibration.read_text(encoding="utf-8"))
        self.write(job_id, data)
        with self.database.session() as session:
            self._index_artifacts(session, job_id)
        return self.read(job_id)

    def all(self) -> list[dict[str, Any]]:
        query = select(ReconstructionRecord).order_by(ReconstructionRecord.created_at, ReconstructionRecord.id)
        if not self.is_admin:
            query = query.where(ReconstructionRecord.owner_id == self.actor_id)
        with self.database.session() as session:
            return [self._payload(row) for row in session.scalars(query)]

    def with_status(self, status: str) -> list[dict[str, Any]]:
        query = select(ReconstructionRecord).where(ReconstructionRecord.status == status).order_by(ReconstructionRecord.created_at)
        if not self.is_admin:
            query = query.where(ReconstructionRecord.owner_id == self.actor_id)
        with self.database.session() as session:
            return [self._payload(row) for row in session.scalars(query)]

    def queue_position(self, job_id: str) -> int | None:
        queued = [job["id"] for job in self.with_status("queued")]
        return queued.index(job_id) + 1 if job_id in queued else None

    # ---- filesystem view ------------------------------------------------------
    def input_video(self, job_id: str) -> Path | None:
        folder = self.input_dir(job_id)
        files = sorted(p for p in folder.iterdir() if p.is_file() and not p.is_symlink() and p.suffix.lower() in INPUT_VIDEO_SUFFIXES) if folder.is_dir() else []
        return files[0] if files else None

    def output_files(self, job_id: str) -> list[Path]:
        folder = self.output_dir(job_id)
        if folder.is_symlink():
            return []
        return sorted(p for p in folder.iterdir()
                      if p.name not in RETIRED_OUTPUT_NAMES and p.is_file() and not p.is_symlink()) if folder.is_dir() else []

    def output_file(self, job_id: str, name: str) -> Path | None:
        if name in RETIRED_OUTPUT_NAMES:
            return None
        cached = next((path for path in self.output_files(job_id) if path.name == name), None)
        if cached is not None or not self.storage_enabled:
            return cached
        row = self._row_for(job_id, name, kind="output")
        if row is None or row.storage_state != "ready" or not row.present or not row.object_key:
            return None
        return self._download(job_id, row)

    def _version_dir(self, job_id: str, version: int) -> Path:
        if version < 0:
            raise ValueError("Invalid canvas version")
        folder = self.job_dir(job_id) / "versions" / f"{version:04d}"
        if folder.resolve() != folder:
            raise KeyError(job_id)
        return folder

    def save_version_files(self, job_id: str, version: int, files: dict[str, bytes]) -> None:
        with self.database.session() as session:
            self.lock_versions(session, job_id)
            self._write_version_files(session, job_id, version, files)

    def lock_versions(self, session: Session, job_id: str) -> None:
        job = session.scalar(select(ReconstructionRecord).where(
            ReconstructionRecord.id == job_id).with_for_update(key_share=True))
        if job is None or not self._visible(job):
            raise KeyError(job_id)

    def _write_version_files(self, session: Session, job_id: str, version: int, files: dict[str, bytes],
                             publish: Callable[[], None] | None = None) -> None:
        folder = self._version_dir(job_id, version)
        names = {safe_name(name): data for name, data in files.items()}
        prefix = f"versions/{folder.name}/"
        if session.scalar(select(ArtifactRecord.name).where(
                ArtifactRecord.job_id == job_id, ArtifactRecord.kind == "version",
                ArtifactRecord.name.startswith(prefix)).limit(1)) is not None:
            raise StorageError("Version files already exist.")
        folder.parent.mkdir(parents=True, exist_ok=True)
        object_keys = []
        try:
            with TemporaryDirectory(dir=folder.parent) as temporary:
                staging = Path(temporary) / folder.name
                staging.mkdir()
                for name, data in names.items():
                    path = staging / name
                    path.write_bytes(data)
                    artifact_name = prefix + name
                    row = ArtifactRecord(job_id=job_id,
                        relative_path=(folder / name).relative_to(self.root.parent).as_posix(),
                        name=artifact_name, kind="version", size_bytes=len(data), present=True)
                    if self.storage_enabled:
                        key = object_key(job_id, artifact_name, "version")
                        object_keys.append(key)
                        stored = self.storage.upload_file(path, key)
                        row.storage_backend, row.storage_state = "r2", "ready"
                        row.bucket, row.object_key, row.sha256 = stored.bucket, stored.key, stored.sha256
                        row.content_type, row.size_bytes = stored.content_type, stored.size_bytes
                    session.add(row)
                session.flush()
                if publish is not None:
                    publish()
                # An interrupted transaction may have left a directory without indexed files.
                if folder.exists():
                    shutil.rmtree(folder)
                staging.replace(folder)
        except Exception:
            for key in object_keys:
                try:
                    self.storage.delete_object(key)
                except StorageError:
                    log.warning("Version upload cleanup failed for %s", key)
            raise

    def _version_rows(self, job_id: str, version: int) -> list[ArtifactRecord]:
        prefix = f"versions/{version:04d}/"
        with self.database.session() as session:
            return list(session.scalars(select(ArtifactRecord).where(
                ArtifactRecord.job_id == job_id, ArtifactRecord.kind == "version",
                ArtifactRecord.name.startswith(prefix))))

    def version_file(self, job_id: str, version: int, name: str) -> Path | None:
        name = safe_name(name)
        folder = self._version_dir(job_id, version)
        path = folder / name
        if path.is_file() and not path.is_symlink():
            return path
        if self.storage_enabled:
            row = self._row_for(job_id, f"versions/{folder.name}/{name}", kind="version")
            if row and row.present and row.storage_state == "ready":
                return self._download(job_id, row, destination=path)
        return None

    def version_files(self, job_id: str, version: int) -> dict[str, Path]:
        files = {}
        for row in self._version_rows(job_id, version):
            if row.present:
                name = Path(row.name).name
                path = self.version_file(job_id, version, name)
                if path is not None:
                    files[name] = path
        return files

    def delete_version_files(self, job_id: str, version: int) -> None:
        folder = self._version_dir(job_id, version)
        rows = self._version_rows(job_id, version)
        self._delete_objects(rows)
        if folder.is_dir():
            shutil.rmtree(folder)
        if rows:
            with self.database.session() as session:
                session.execute(delete(ArtifactRecord).where(
                    ArtifactRecord.job_id == job_id, ArtifactRecord.kind == "version",
                    ArtifactRecord.name.startswith(f"versions/{folder.name}/")))

    def versions_pending_cleanup(self, session: Session, job_id: str,
                                 removed: set[int], retained: set[int]) -> set[int]:
        pending = set(removed)
        rows = session.scalars(select(ArtifactRecord).where(
            ArtifactRecord.job_id == job_id, ArtifactRecord.kind == "version"))
        for row in rows:
            number = int(row.name.split("/", 2)[1])
            if number in retained:
                continue
            if number in removed:
                row.storage_state = "delete_pending"
            if row.storage_state in {"delete_pending", "deleted"}:
                pending.add(number)
        return pending

    # ---- artifact metadata ----------------------------------------------------
    def _index_artifacts(self, session, job_id: str) -> None:
        paths = [(path, "output", path.name) for path in self.output_files(job_id)]
        inputs = self.input_dir(job_id)
        if inputs.is_dir() and not inputs.is_symlink():
            paths.extend((path, "input", path.name) for path in inputs.iterdir()
                         if path.is_file() and not path.is_symlink())
        versions = self.job_dir(job_id) / "versions"
        if versions.is_dir() and not versions.is_symlink():
            for folder in versions.iterdir():
                if folder.is_dir() and not folder.is_symlink() and re.fullmatch(r"[0-9]{4,}", folder.name):
                    paths.extend((path, "version", f"versions/{folder.name}/{path.name}")
                                 for path in folder.iterdir() if path.is_file() and not path.is_symlink())
        existing = {row.relative_path: row for row in session.scalars(select(ArtifactRecord).where(ArtifactRecord.job_id == job_id))}
        for row in existing.values():
            if row.storage_state in {"ready", "delete_pending"}:
                continue  # durable object state is not inferred from the local cache
            row.present = False
        for path, kind, name in paths:
            relative = path.relative_to(self.root.parent).as_posix()
            row = existing.get(relative)
            if row is None:
                row = ArtifactRecord(job_id=job_id, relative_path=relative, name=name, kind=kind,
                    size_bytes=0, present=True, storage_backend="r2" if self.storage_enabled else "local",
                    storage_state="pending" if self.storage_enabled else "local")
                session.add(row)
            try:
                row.size_bytes = path.stat().st_size
                row.present = True
            except FileNotFoundError:
                row.present = False
            if self.storage_enabled and row.storage_state in {"local", None}:
                row.storage_backend, row.storage_state = "r2", "pending"

    def _artifact_rows(self, job_id: str, *, kind: str | None = None) -> list[ArtifactRecord]:
        query = select(ArtifactRecord).where(ArtifactRecord.job_id == job_id)
        if kind:
            query = query.where(ArtifactRecord.kind == kind)
        with self.database.session() as session:
            return list(session.scalars(query.order_by(ArtifactRecord.name)))

    def _mark(self, job_id: str, name: str, *, required: bool = False, **fields: Any) -> None:
        with self.database.session() as session:
            row = session.scalar(select(ArtifactRecord).where(
                ArtifactRecord.job_id == job_id, ArtifactRecord.name == name).with_for_update())
            if row is None:
                if required:
                    raise StorageError(f"Artifact {name} is not indexed; upload cannot be recorded.")
                return
            for key, value in fields.items():
                setattr(row, key, value)

    def upload(self, job_id: str, path: Path, name: str, kind: str = "output") -> StoredObject:
        """Upload one file and persist its key/checksum; failure is recorded, not hidden."""
        if not self.storage_enabled:
            raise StorageError("Object storage is not configured.")
        key = object_key(job_id, name, kind)
        try:
            stored = self.storage.upload_file(path, key)
        except StorageError as exc:
            self._mark(job_id, name, storage_state="error", last_error=exc.code, present=path.is_file())
            raise
        self._mark(job_id, name, required=True, storage_backend="r2", bucket=stored.bucket, object_key=stored.key,
                   sha256=stored.sha256, content_type=stored.content_type, size_bytes=stored.size_bytes,
                   storage_state="ready", last_error=None)
        return stored

    def publish_outputs(self, job_id: str) -> int:
        """Persist every produced output. Runs before the job is marked succeeded."""
        if not self.storage_enabled:
            return 0
        # The runner publishes before the job turns terminal, so the artifact rows
        # do not exist yet; without them upload() could not record "ready".
        with self.database.session() as session:
            self._index_artifacts(session, job_id)
        published = 0
        for path in self.output_files(job_id):
            self.upload(job_id, path, path.name, "output")
            published += 1
        return published

    def save_outputs(self, job_id: str, files: dict[str, bytes]) -> None:
        """Stage the full replacement before changing the live output set."""
        folder = self.output_dir(job_id)
        if folder.is_symlink() or not folder.is_dir():
            raise StorageError("Job output folder is not available.")
        names = {safe_name(name): data for name, data in files.items()}
        generation = uuid.uuid4().hex
        archive = self.job_dir(job_id) / ARCHIVE_NAME
        with TemporaryDirectory(dir=folder.parent) as temporary:
            staging = Path(temporary)
            incoming = staging / "incoming"
            previous = staging / "previous"
            incoming.mkdir()
            previous.mkdir()
            replaced: dict[Path, Path] = {}
            installed: list[Path] = []
            object_keys: list[str] = []
            uploaded: dict[str, StoredObject] = {}
            try:
                for name, data in names.items():
                    path = incoming / name
                    path.write_bytes(data)
                    if self.storage_enabled:
                        prefix, _ = object_key(job_id, name).rsplit("/", 1)
                        key = f"{prefix}/studio/{generation}/{name}"
                        object_keys.append(key)
                        uploaded[name] = self.storage.upload_file(path, key)
                with (self.database.session() if self.storage_enabled else nullcontext()) as session:
                    if session is not None:
                        self._stage_output_index(session, job_id, folder, generation, uploaded)
                    for name in names:
                        target = folder / name
                        if target.exists() or target.is_symlink():
                            backup = target.replace(previous / name)
                            replaced[target] = backup
                        (incoming / name).replace(target)
                        installed.append(target)
                    if archive.exists() or archive.is_symlink():
                        replaced[archive] = archive.replace(staging / "archive-backup")
            except Exception:
                for target in installed:
                    target.unlink(missing_ok=True)
                for target, backup in replaced.items():
                    backup.replace(target)
                for key in object_keys:
                    try:
                        self.storage.delete_object(key)
                    except StorageError:
                        log.warning("Could not clean up interrupted output upload for %s", job_id)
                raise
        if self.storage_enabled:
            self._clean_replaced_outputs(job_id)

    def _stage_output_index(self, session: Session, job_id: str, folder: Path, generation: str,
                            uploaded: dict[str, StoredObject]) -> None:
        for name, stored in uploaded.items():
            relative = (folder / name).relative_to(self.root.parent).as_posix()
            row = session.get(ArtifactRecord, (job_id, relative), with_for_update=True)
            if row is None:
                row = ArtifactRecord(job_id=job_id, relative_path=relative, name=name,
                                     kind="output", size_bytes=stored.size_bytes)
                session.add(row)
            elif row.object_key:
                obsolete = f".obsolete/{generation}/{name}"
                session.add(ArtifactRecord(job_id=job_id, relative_path=f"{job_id}/{obsolete}",
                    name=obsolete, kind="obsolete-output", storage_backend="r2", storage_state="delete_pending",
                    present=False, size_bytes=row.size_bytes, bucket=row.bucket, object_key=row.object_key))
            row.size_bytes, row.bucket, row.object_key = stored.size_bytes, stored.bucket, stored.key
            row.sha256, row.content_type = stored.sha256, stored.content_type
            row.storage_backend, row.storage_state, row.present = "r2", "ready", True
            row.last_error = None

    def _clean_replaced_outputs(self, job_id: str) -> None:
        rows = self._artifact_rows(job_id, kind="obsolete-output")
        try:
            self._delete_objects(rows)
        except StorageError:
            log.warning("Output cleanup deferred for %s", job_id)
            return
        if rows:
            with self.database.session() as session:
                session.execute(delete(ArtifactRecord).where(ArtifactRecord.job_id == job_id,
                    ArtifactRecord.relative_path.in_([row.relative_path for row in rows])))

    def publish_retained_input(self, job_id: str) -> StoredObject | None:
        if not (self.storage_enabled and self.retain_input_video):
            return None
        video = self.input_video(job_id)
        if video is None:
            return None
        return self.upload(job_id, video, video.name, "input")

    def output_metadata(self, job_id: str) -> list[dict[str, Any]]:
        """Names/sizes for listing without downloading object bytes."""
        if not self.storage_enabled:
            return [{"name": p.name, "size_bytes": p.stat().st_size} for p in self.output_files(job_id)]
        rows = [row for row in self._artifact_rows(job_id, kind="output")
                if row.storage_state == "ready" and row.present and row.name not in RETIRED_OUTPUT_NAMES]
        return [{"name": row.name, "size_bytes": row.size_bytes} for row in rows]

    def _row_for(self, job_id: str, name: str, *, kind: str | None = None) -> ArtifactRecord | None:
        for row in self._artifact_rows(job_id, kind=kind):
            if row.name == name:
                return row
        return None

    def _download(self, job_id: str, row: ArtifactRecord, *, destination: Path | None = None) -> Path:
        if not self.storage_enabled:
            raise StorageObjectMissing()
        if not row.object_key:
            raise StorageObjectMissing()
        if destination is None:
            folder = self.input_dir(job_id) if row.kind == "input" else self.output_dir(job_id)
            destination = folder / safe_name(row.name)
        try:
            return self.storage.download_file(row.object_key, destination,
                                              expected_sha256=row.sha256, expected_size=row.size_bytes)
        except StorageObjectMissing:
            self._mark(job_id, row.name, present=False, last_error="storage_object_missing")
            raise
        except StorageError as exc:
            self._mark(job_id, row.name, last_error=exc.code)
            raise

    def ensure_outputs_local(self, job_id: str) -> Path:
        """Hydrate all durable outputs for scientific code that needs local files."""
        if self.storage_enabled:
            for row in self._artifact_rows(job_id, kind="output"):
                if (row.storage_state != "ready" or not row.present
                        or row.name in RETIRED_OUTPUT_NAMES or row.name == ARCHIVE_NAME):
                    continue
                cached = self.output_dir(job_id) / row.name
                if cached.is_file() and cached.stat().st_size == row.size_bytes:
                    continue
                self._download(job_id, row)
        return self.output_dir(job_id)

    def retained_input_video(self, job_id: str) -> Path | None:
        """Only an explicitly retained input may be served; ephemeral uploads stay private."""
        if not self.storage_enabled:
            return None
        row = self._row_for(job_id, next((r.name for r in self._artifact_rows(job_id, kind="input")
                                         if r.storage_state == "ready"), ""), kind="input")
        if row is None or row.storage_state != "ready" or not row.object_key:
            return None
        cached = self.input_dir(job_id) / row.name
        if cached.is_file() and cached.stat().st_size == row.size_bytes:
            return cached
        return self._download(job_id, row)

    def archive_file(self, job_id: str) -> Path:
        """Build the ZIP once and persist it as a report artifact when R2 is in use."""
        archive = self.job_dir(job_id) / ARCHIVE_NAME
        if archive.is_file():
            # A cached ZIP may predate the retirement of standalone analysis.
            try:
                with zipfile.ZipFile(archive) as cached:
                    if RETIRED_OUTPUT_NAMES.isdisjoint(cached.namelist()):
                        return archive
            except zipfile.BadZipFile:
                pass
        self.ensure_outputs_local(job_id)
        with TemporaryDirectory(dir=archive.parent) as working_dir:
            tmp = Path(working_dir) / ARCHIVE_NAME
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for path in self.output_files(job_id):
                    if path.name != ARCHIVE_NAME:
                        zf.write(path, arcname=path.name)
            tmp.replace(archive)
        if self.storage_enabled:
            with self.database.session() as session:
                row = session.scalar(select(ArtifactRecord).where(
                    ArtifactRecord.job_id == job_id, ArtifactRecord.name == archive.name))
                if row is None:
                    session.add(ArtifactRecord(job_id=job_id, name=archive.name, kind="output", size_bytes=0,
                        present=True, storage_backend="r2", storage_state="pending",
                        relative_path=archive.relative_to(self.root.parent).as_posix()))
            self.upload(job_id, archive, archive.name, "output")
        return archive

    # ---- deletion -------------------------------------------------------------
    def _delete_objects(self, rows: Iterable[ArtifactRecord], *, attached: bool = False) -> None:
        if not self.storage_enabled:
            return
        for row in rows:
            if row.storage_state == "deleted" or not row.object_key:
                continue
            self.storage.delete_object(row.object_key)
            if attached:
                row.storage_state, row.present, row.last_error = "deleted", False, None
            else:
                self._mark(row.job_id, row.name, storage_state="deleted", present=False, last_error=None)

    def prune_outputs(self, job_id: str, keep: frozenset[str]) -> list[str]:
        """Remove non-canvas outputs from local storage and the durable index."""
        folder = self.output_dir(job_id)
        if folder.is_symlink():
            raise KeyError(job_id)
        paths = {p.name: p for p in folder.iterdir() if p.is_file() and not p.is_symlink()} if folder.is_dir() else {}
        rows = [row for row in self._artifact_rows(job_id, kind="output")
                if (row.name not in keep or row.name == ARCHIVE_NAME)
                and (row.present or row.storage_state == "delete_pending")]
        names = {name for name in paths if name not in keep or name == ARCHIVE_NAME} | {row.name for row in rows}
        self._delete_objects(rows)
        for name in names:
            path = paths.get(name)
            if path:
                path.unlink(missing_ok=True)
        (self.job_dir(job_id) / ARCHIVE_NAME).unlink(missing_ok=True)
        with self.database.session() as session:
            self._index_artifacts(session, job_id)
            for row in session.scalars(select(ArtifactRecord).where(
                    ArtifactRecord.job_id == job_id, ArtifactRecord.kind == "output")):
                if row.name in names:
                    row.present = False
        return sorted(names)

    def delete(self, job_id: str, *, strict: bool = True) -> None:
        target = self.job_dir(job_id)  # resolved/validated before any recursive removal
        failure = None
        with self.database.session() as session:
            row = session.scalar(select(ReconstructionRecord).where(ReconstructionRecord.id == job_id).with_for_update())
            if row is not None and not self._visible(row):
                raise KeyError(job_id)
            if row is not None and self.storage_enabled:
                artifacts = list(session.scalars(select(ArtifactRecord).where(ArtifactRecord.job_id == job_id)))
                try:
                    self._delete_objects(artifacts, attached=True)
                except StorageError as exc:
                    failure = exc
                    for artifact in artifacts:
                        artifact.storage_state = "delete_pending"
            if failure is None:
                if target.exists():
                    shutil.rmtree(target)
                if row is not None:
                    session.delete(row)
        if failure is not None:
            if strict:
                raise failure
            log.warning("Object cleanup deferred for job %s", job_id[:8])

    def purge_inputs(self, job_id: str) -> list[str]:
        """Expire all inputs, including durable videos retained after processing."""
        folder = self.input_dir(job_id)
        if folder.resolve() != folder or self.job_dir(job_id) not in folder.parents:
            raise KeyError(job_id)
        paths = list(folder.iterdir()) if folder.is_dir() else []
        rows = self._artifact_rows(job_id, kind="input")
        names = {path.name for path in paths if path.is_file() and not path.is_symlink()}
        names.update(row.name for row in rows
                     if row.present or (row.object_key and row.storage_state != "deleted"))
        # Storage failures must stop expiry before local deletion or pruned_at.
        self._delete_objects(rows)
        if folder.exists():
            shutil.rmtree(folder)
        with self.database.session() as session:
            self._index_artifacts(session, job_id)
            for row in session.scalars(select(ArtifactRecord).where(
                    ArtifactRecord.job_id == job_id, ArtifactRecord.kind == "input")):
                row.present = False
        return sorted(names)

    def delete_inputs(self, job_id: str) -> None:
        if self.read(job_id) is None:
            return
        if self.storage_enabled:
            try:
                if self.retain_input_video:
                    self.publish_retained_input(job_id)
                else:
                    self._delete_objects([row for row in self._artifact_rows(job_id, kind="input")
                                          if row.storage_state != "deleted"])
            except StorageError:
                # Never silently discard the only remaining copy of a retained video.
                self._mark(job_id, (self.input_video(job_id) or Path("video.mp4")).name,
                           last_error="storage_unavailable")
                if self.retain_input_video:
                    return
        for target in (self.input_dir(job_id), *[self.output_dir(job_id) / name for name in INTERMEDIATE_DIRS]):
            # Check exact resolved target against the already validated job directory.
            if target.resolve() != target or self.job_dir(job_id) not in target.parents:
                raise KeyError(job_id)
            if target.exists():
                shutil.rmtree(target)
        with self.database.session() as session:
            self._index_artifacts(session, job_id)

    # ---- camera profiles ------------------------------------------------------
    def camera_profile(self, user_id: uuid.UUID | str) -> dict[str, Any] | None:
        with self.database.session() as session:
            row = session.get(CameraProfileRecord, uuid.UUID(str(user_id)))
            return dict(row.payload) if row is not None else None

    def set_camera_profile(self, user_id: uuid.UUID | str, profile: dict[str, Any]) -> dict[str, Any]:
        with self.database.session() as session:
            owner = uuid.UUID(str(user_id))
            row = session.get(CameraProfileRecord, owner)
            if row is None:
                session.add(CameraProfileRecord(owner_id=owner, payload=profile, updated_at=_timestamp(utcnow())))
            else:
                row.payload, row.updated_at = profile, _timestamp(utcnow())
        return profile

    def delete_camera_profile(self, user_id: uuid.UUID | str) -> None:
        with self.database.session() as session:
            session.execute(delete(CameraProfileRecord).where(CameraProfileRecord.owner_id == uuid.UUID(str(user_id))))

    # ---- legacy import --------------------------------------------------------
    def import_legacy(self, initial_owner_id: uuid.UUID | None = None) -> int:
        """One-time, transactional import; unowned historical jobs are admin-only.

        Snapshots are retained for backup, never used as live state after import.
        Invalid records fail startup rather than silently discarding user history.
        """
        key = hashlib.sha256(str(self.root).encode()).hexdigest()
        with self.database.session() as session:
            from sqlalchemy import text
            session.execute(text("SELECT pg_advisory_xact_lock(49801475)"))
            if session.get(LegacyImportRecord, key) is not None:
                return 0
            imported = 0
            for folder in sorted(self.root.iterdir()):
                if not folder.is_dir() or folder.is_symlink() or not JOB_ID_RE.fullmatch(folder.name):
                    continue
                snapshot = folder / "status.json"
                if not snapshot.is_file() or snapshot.is_symlink() or session.get(ReconstructionRecord, folder.name) is not None:
                    continue
                data = json.loads(snapshot.read_text(encoding="utf-8"))
                if data.get("id") != folder.name or data.get("status") not in {"queued", "running", *TERMINAL}:
                    raise ValueError(f"Invalid legacy job metadata: {folder.name}")
                data.pop("owner_id", None)
                options = dict(data.get("options") or {})
                options.setdefault("engine", data.get("engine", "cpu"))
                data.update(options=options, engine=options["engine"])
                created_at = _timestamp(data["created_at"])
                if not (data.get("project_name") or "").strip():
                    data["project_name"] = _default_project_name(folder.name, created_at)
                session.add(ReconstructionRecord(id=folder.name, owner_id=None, status=data["status"],
                    payload=data, created_at=created_at, updated_at=_timestamp(utcnow())))
                session.flush()
                self._index_artifacts(session, folder.name)
                imported += 1
            profile_path = self.root.parent / "config" / "camera_calibration.json"
            if initial_owner_id is not None and profile_path.is_file() and not profile_path.is_symlink():
                from ..services.calibration_profile import CalibrationProfile
                profile = CalibrationProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
                if session.get(CameraProfileRecord, initial_owner_id) is None:
                    session.add(CameraProfileRecord(owner_id=initial_owner_id, payload=profile.model_dump(), updated_at=_timestamp(utcnow())))
            session.add(LegacyImportRecord(storage_key=key, imported_jobs=imported, imported_at=_timestamp(utcnow())))
            return imported
