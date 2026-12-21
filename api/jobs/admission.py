"""Queue admission: enforce API_MAX_QUEUED_JOBS across concurrent uploads."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from ..errors import ApiError
from .store import JobStore


class QueueGate:
    """Counts queued jobs plus uploads still being received.

    Without the reservation, several uploads started while the queue had room would all pass
    the check (the job is only created once its video is stored) and overfill the queue.
    """

    def __init__(self, store: JobStore, limit: int):
        self.store = store
        self.limit = limit
        self._lock = threading.Lock()
        self._pending = 0

    @contextmanager
    def reserve(self) -> Iterator[None]:
        """Hold one queue slot for the duration of an upload; raises 429 when the queue is full.

        Create the job inside the block: once it is 'queued' it is counted by the store, and the
        reservation is released afterwards (briefly counting it twice errs on the safe side).
        """
        with self._lock:
            if len(self.store.with_status("queued")) + self._pending >= self.limit:
                raise ApiError(429, "queue_full")
            self._pending += 1
        try:
            yield
        finally:
            with self._lock:
                self._pending -= 1
