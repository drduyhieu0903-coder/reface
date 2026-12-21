"""Single-slot job dispatcher running in a background thread of the API process.

It picks the oldest queued job, runs it in a child process (see runner.py), enforces the
timeout, handles cancel requests and periodically deletes expired jobs.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Callable

from ..config import Settings
from .store import JobStore, utcnow

log = logging.getLogger("api.worker")

RETENTION_SWEEP_SECONDS = 3600


class JobWorker:
    def __init__(self, store: JobStore, settings: Settings, target: Callable | None = None, poll_seconds: float = 1.0):
        from .runner import run_job

        self.store = store
        self.settings = settings
        self.target = target or run_job
        self.poll_seconds = poll_seconds
        self.lock = threading.Lock()  # guards picking a job vs. deleting a queued job
        self._ctx = mp.get_context("spawn")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._current_id: str | None = None
        self._current_proc = None
        self._cancel_ids: set[str] = set()
        self._last_sweep = 0.0

    # ---- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        self.recover()
        self._thread = threading.Thread(target=self._loop, name="job-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        proc = self._current_proc
        if proc is not None and proc.is_alive():
            proc.terminate()
        if self._thread is not None:
            self._thread.join(timeout)

    def recover(self) -> None:
        """Jobs left 'running' by a previous API process were interrupted; queued jobs stay queued."""
        for job in self.store.with_status("running"):
            self.store.fail(job["id"], "interrupted", message="Job bị gián đoạn do máy chủ khởi động lại.")
            self.store.delete_inputs(job["id"])

    # ---- control ---------------------------------------------------------------
    @property
    def current_job_id(self) -> str | None:
        return self._current_id

    def cancel(self, job_id: str, wait_seconds: float = 15.0) -> bool:
        """Terminate the job if it is the one running. Returns True once it has stopped."""
        if self._current_id != job_id:
            return True
        self._cancel_ids.add(job_id)
        deadline = time.monotonic() + wait_seconds
        while self._current_id == job_id and time.monotonic() < deadline:
            time.sleep(0.1)
        return self._current_id != job_id

    # ---- loop ----------------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._sweep_if_due()
                with self.lock:
                    queued = self.store.with_status("queued")
                    job_id = queued[0]["id"] if queued else None
                    if job_id:
                        self._current_id = job_id
                        self.store.update(job_id, status="running", stage="extracting_frames", progress=0.0, started_at=utcnow())
                if job_id:
                    self._run(job_id)
                else:
                    self._stop.wait(self.poll_seconds)
            except Exception:  # noqa: BLE001 — the worker thread must never die
                log.exception("job worker loop error")
                self._stop.wait(self.poll_seconds)

    def _run(self, job_id: str) -> None:
        proc = self._ctx.Process(
            target=self.target,
            args=(str(self.store.root.resolve()), job_id, (self.store.read(job_id) or {}).get("engine", "cpu"),
                  self.store.database_url, self.store.worker_state()),
            name=f"job-{job_id[:8]}",
        )
        self._current_proc = proc
        proc.start()
        deadline = time.monotonic() + self.settings.job_timeout_min * 60
        outcome = None
        try:
            while proc.is_alive():
                proc.join(self.poll_seconds)
                if job_id in self._cancel_ids:
                    outcome = "cancelled"
                elif time.monotonic() > deadline:
                    outcome = "timeout"
                elif self._stop.is_set():
                    outcome = "interrupted"
                if outcome and proc.is_alive():
                    proc.terminate()
                    proc.join(10)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(5)
                    break
            self._finalize(job_id, outcome, proc.exitcode)
        finally:
            self._cancel_ids.discard(job_id)
            self._current_proc = None
            self._current_id = None

    def _finalize(self, job_id: str, outcome: str | None, exitcode: int | None) -> None:
        status = self.store.read(job_id) or {}
        if outcome == "cancelled":
            self.store.update(job_id, status="cancelled", finished_at=utcnow())
        elif outcome == "timeout":
            self.store.fail(
                job_id,
                "timeout",
                message=f"Job vượt quá thời gian cho phép ({self.settings.job_timeout_min} phút).",
                detail={"stage": status.get("stage")},
            )
        elif outcome == "interrupted":
            self.store.fail(job_id, "interrupted", message="Job bị gián đoạn do máy chủ dừng.")
        elif status.get("status") == "running":
            # The child exited without recording a result: native crash or kill.
            self.store.fail(job_id, "worker_crashed", detail={"stage": status.get("stage"), "exit_code": exitcode})
        if self.store.exists(job_id):
            self.store.delete_inputs(job_id)

    def _sweep_if_due(self) -> None:
        now = time.monotonic()
        if now - self._last_sweep < RETENTION_SWEEP_SECONDS:
            return
        self._last_sweep = now
        self.sweep_expired()

    def sweep_expired(self) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.settings.retention_days)
        removed = 0
        for job in self.store.all():
            finished = job.get("finished_at")
            if finished and datetime.fromisoformat(finished) < cutoff:
                try:
                    if job["status"] == "succeeded":
                        if job.get("pruned_at"):
                            continue
                        from ..services.studio_viewer import ORIGINAL_MTL, canvas_file_names
                        mtl = self.store.output_file(job["id"], ORIGINAL_MTL)
                        original_mtl = mtl.read_text(encoding="utf-8", errors="ignore") if mtl else None
                        self.store.prune_outputs(job["id"], canvas_file_names(original_mtl))
                        self.store.purge_inputs(job["id"])
                        self.store.update(job["id"], pruned_at=utcnow())
                    else:
                        self.store.delete(job["id"], strict=False)
                except Exception:  # noqa: BLE001 - one failed cleanup must not stop retention
                    log.exception("retention cleanup failed for %s", job["id"][:8])
                    continue
                removed += 1
        return removed
