"""Transactional live document storage. PostgreSQL is the source of truth."""
from __future__ import annotations

import json
import uuid
from copy import deepcopy
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from api.db import Database
from api.jobs.store import JobStore
from api.models import utcnow
from api.services.studio_viewer import STUDIO_PROJECT
from .marks import Mark, MarkState, apply_op, seed_marks
from .models import CanvasDocRecord, CanvasOpRecord


@dataclass(frozen=True)
class Doc:
    seq: int
    marks: dict[str, MarkState]


@dataclass(frozen=True)
class Applied:
    seq: int
    op: dict


@dataclass(frozen=True)
class Rejected:
    reason: str


def project_marks(marks: list[Mark]) -> dict:
    """Legacy Studio project representation; UUID identity stays in canvas_docs."""
    result = {"version": 1, "strokes": [], "measurements": [], "annotations": []}
    keys = {"stroke": "strokes", "measurement": "measurements", "annotation": "annotations"}
    for mark in marks:
        data = deepcopy(mark["data"])
        if mark["kind"] == "annotation":
            data["id"] = data.pop("number")
        result[keys[mark["kind"]]].append(data)
    return result


class DocStore:
    def __init__(self, database: Database, jobs: JobStore):
        self.database = database
        self.jobs = jobs

    def _ensure(self, session, job_id):
        if session.get(CanvasDocRecord, job_id) is None:
            path = self.jobs.output_file(job_id, STUDIO_PROJECT)
            marks = seed_marks(path.read_bytes() if path else None)
            # Concurrent first readers share the winner's UUIDs, never replace them.
            session.execute(insert(CanvasDocRecord).values(job_id=job_id, seq=0, marks=marks,
                flushed_seq=0, updated_at=utcnow()).on_conflict_do_nothing(index_elements=["job_id"]))

    def load(self, job_id: str) -> Doc:
        with self.database.session() as session:
            self._ensure(session, job_id)
            row = session.get(CanvasDocRecord, job_id)
            return Doc(row.seq, deepcopy(row.marks))

    def apply(self, job_id: str, op: dict, *, expect: int | None,
              actor_id: uuid.UUID | None, by: str | None) -> Applied | Rejected:
        with self.database.session() as session:
            self._ensure(session, job_id)
            row = session.scalar(select(CanvasDocRecord).where(CanvasDocRecord.job_id == job_id)
                                 .with_for_update().execution_options(populate_existing=True))
            marks = deepcopy(row.marks)
            seq = row.seq + 1
            reason = apply_op(marks, op, seq=seq, by=by, expect=expect)
            if reason != "ok":
                return Rejected(reason)
            row.seq, row.marks, row.updated_at = seq, marks, utcnow()
            session.add(CanvasOpRecord(job_id=job_id, seq=seq, actor_id=actor_id, op=deepcopy(op)))
            return Applied(seq, deepcopy(op))

    def reset(self, job_id: str, marks: list[Mark], actor_id: uuid.UUID | None) -> Applied:
        return self.apply(job_id, {"type": "marks.reset", "marks": marks},
                          expect=None, actor_id=actor_id, by=None)

    def marks_for_project(self, job_id: str) -> dict | None:
        return project_marks(list(self.load(job_id).marks.values()))

    def flush(self, job_id: str) -> bool:
        # Same file lock/order as PUT: save lock, then doc row, then artifacts.
        from api.routers.studio_page import _save_lock
        with _save_lock(job_id), self.database.session() as session:
            row = session.scalar(select(CanvasDocRecord).where(CanvasDocRecord.job_id == job_id).with_for_update())
            if row is None or row.seq <= row.flushed_seq:
                return False
            path = self.jobs.output_file(job_id, STUDIO_PROJECT)
            if path is None:
                return False
            project = json.loads(path.read_bytes())
            project["marks"] = project_marks(list(row.marks.values()))
            self.jobs.save_outputs(job_id, {STUDIO_PROJECT: json.dumps(project, ensure_ascii=False).encode()})
            row.flushed_seq = row.seq
            return True
