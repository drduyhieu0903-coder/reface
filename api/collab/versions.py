"""Immutable canvas snapshots and retention of their shared file sets."""
from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, defer

from api.auth import Principal
from api.db import Database
from api.errors import ApiError
from api.jobs.store import JobStore
from api.services import studio_viewer as viewer
from api.storage import StorageError

from .marks import Mark
from .models import CanvasVersionRecord

VERSION_KEEP = 50
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class VersionInfo:
    version: int
    reason: str
    detail: dict | None
    created_by: uuid.UUID | None
    created_by_name: str
    created_at: datetime
    files_version: int
    doc_seq: int


def _info(row: CanvasVersionRecord) -> VersionInfo:
    files_version = row.version if row.files_from is None else row.files_from
    return VersionInfo(row.version, row.reason, row.detail, row.created_by, row.created_by_name,
                       row.created_at, files_version, row.doc_seq)


def _query(job_id: str):
    return (select(CanvasVersionRecord).where(CanvasVersionRecord.job_id == job_id)
            .options(defer(CanvasVersionRecord.marks)).order_by(CanvasVersionRecord.version.desc()))


def _snapshot_marks(marks: list[Mark]) -> list[Mark]:
    return [{"id": mark["id"], "kind": mark["kind"], "data": mark["data"]} for mark in marks]


class VersionStore:
    def __init__(self, database: Database, jobs: JobStore):
        self.database = database
        self.jobs = jobs

    def _ensure_original(self, session: Session, job_id: str) -> None:
        if session.get(CanvasVersionRecord, (job_id, 0)) is not None:
            return
        files = self._collect_files(job_id, viewer.ORIGINAL_OBJ, viewer.ORIGINAL_MTL)
        if not files:
            raise ApiError(404, "result_not_available")
        self.jobs._write_version_files(session, job_id, 0, files)
        session.add(CanvasVersionRecord(job_id=job_id, version=0, reason="original",
                                        created_by_name="Hệ thống", marks=[], doc_seq=0))

    def _collect_files(self, job_id: str, obj_name: str, mtl_name: str) -> dict[str, bytes]:
        obj = self.jobs.output_file(job_id, obj_name)
        if obj is None:
            return {}
        files = {obj_name: obj.read_bytes()}
        mtl = self.jobs.output_file(job_id, mtl_name)
        if mtl is not None:
            files[mtl_name] = mtl.read_bytes()
            texture_name = viewer.texture_name_from_mtl(files[mtl_name].decode("utf-8", errors="ignore"))
            texture = self.jobs.output_file(job_id, texture_name) if texture_name else None
            if texture is not None:
                files[texture_name] = texture.read_bytes()
        return files

    def ensure_original(self, job_id: str) -> None:
        with self.database.session() as session:
            self.jobs.lock_versions(session, job_id)
            self._ensure_original(session, job_id)

    def ensure_studio_baseline(self, job_id: str, *, marks: list[Mark], doc_seq: int) -> int | None:
        """Keep a pre-versioning Studio save before the first change replaces it."""
        with self.database.session() as session:
            self.jobs.lock_versions(session, job_id)
            self._ensure_original(session, job_id)
            if session.scalar(_query(job_id).limit(1)).version != 0:
                return None
            files = self._collect_files(job_id, viewer.STUDIO_OBJ, viewer.STUDIO_MTL)
            if not files:
                return None
            project = self.jobs.output_file(job_id, viewer.STUDIO_PROJECT)
            if project is not None:
                files[viewer.STUDIO_PROJECT] = project.read_bytes()
            self.jobs._write_version_files(session, job_id, 1, files)
            stamp = viewer.saved_at(files[viewer.STUDIO_OBJ].decode("utf-8", errors="ignore"))
            session.add(CanvasVersionRecord(job_id=job_id, version=1, reason="periodic",
                detail={"legacy": True}, created_by_name="Hệ thống", marks=_snapshot_marks(marks),
                doc_seq=doc_seq, saved_at=stamp))
            return 1

    def create(self, job_id: str, *, reason: str, marks: list[Mark], doc_seq: int,
               actor: Principal | None, files: dict[str, bytes] | None = None,
               files_from: int | None = None, detail: dict | None = None,
               saved_at: str | None = None, publish: Callable[[], None] | None = None,
               prune: bool = True) -> int:
        with self.database.session() as session:
            self.jobs.lock_versions(session, job_id)
            self._ensure_original(session, job_id)
            latest = session.scalar(_query(job_id).limit(1))
            version = latest.version + 1
            parent = None
            if files is None:
                source = latest if files_from is None else session.get(CanvasVersionRecord, (job_id, files_from))
                if source is None:
                    raise KeyError((job_id, files_from))
                parent = _info(source).files_version
                if saved_at is None:
                    saved_at = source.saved_at
            session.add(CanvasVersionRecord(
                job_id=job_id, version=version, reason=reason, detail=detail,
                marks=_snapshot_marks(marks), doc_seq=doc_seq,
                created_by=actor.id if actor else None,
                created_by_name=(actor.name or actor.email)[:120] if actor else "Hệ thống",
                files_from=parent, saved_at=saved_at,
            ))
            if files is not None:
                self.jobs._write_version_files(session, job_id, version, files, publish)
        if prune:
            self.prune(job_id)
        return version

    def files_version(self, job_id: str, version: int) -> int:
        with self.database.session() as session:
            row = session.get(CanvasVersionRecord, (job_id, version))
            if row is None:
                raise KeyError((job_id, version))
            return _info(row).files_version

    def list(self, job_id: str) -> list[VersionInfo]:
        with self.database.session() as session:
            return [_info(row) for row in session.scalars(_query(job_id))]

    def files(self, job_id: str, version: int) -> dict[str, Path]:
        return self.jobs.version_files(job_id, self.files_version(job_id, version))

    def get(self, job_id: str, version: int) -> tuple[VersionInfo, list[Mark]] | None:
        with self.database.session() as session:
            row = session.get(CanvasVersionRecord, (job_id, version))
            return (_info(row), row.marks) if row is not None else None

    def latest(self, job_id: str) -> VersionInfo | None:
        with self.database.session() as session:
            row = session.scalar(_query(job_id).limit(1))
            return _info(row) if row is not None else None

    def prune(self, job_id: str) -> list[int]:
        removed = set()
        with self.database.session() as session:
            self.jobs.lock_versions(session, job_id)
            rows = list(session.scalars(_query(job_id)))
            recent = [row for row in rows if row.version != 0][:VERSION_KEEP]
            keep = {0}
            keep.update(row.version for row in recent)
            keep.update(_info(row).files_version for row in recent)
            for row in rows:
                if row.version not in keep:
                    removed.add(row.version)
                    session.delete(row)
            pending = self.jobs.versions_pending_cleanup(session, job_id, removed, keep)
        for version in pending:
            try:
                self.jobs.delete_version_files(job_id, version)
            except (OSError, StorageError):
                # The artifact rows retain the cleanup request for the next pass.
                log.warning("Could not remove canvas files for %s version %d", job_id, version, exc_info=True)
        return sorted(removed)
