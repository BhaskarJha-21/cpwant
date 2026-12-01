"""Process pool that is replaced by a fresh one every `per_worker * workers` submissions.

openEMS leaks ~1 GB per simulation inside a long-lived worker (23 GB/worker observed on 2026-11-29).
ProcessPoolExecutor(max_tasks_per_child=...) deadlocks on Python 3.11, so recycle the whole pool instead.
Futures from a retired pool still complete (shutdown(wait=True) waits for them).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor


class RecyclingPool:
    def __init__(self, workers: int, per_worker: int = 20):
        self.workers, self.limit, self.k, self.ex = workers, max(1, per_worker * workers), 0, None

    def submit(self, fn, *args, **kw):
        if self.ex is None or self.k >= self.limit:
            if self.ex is not None:
                self.ex.shutdown(wait=True)
            self.ex, self.k = ProcessPoolExecutor(max_workers=self.workers), 0
        self.k += 1
        return self.ex.submit(fn, *args, **kw)

    def map(self, fn, it):
        return iter([f.result() for f in [self.submit(fn, x) for x in it]])

    def shutdown(self, wait: bool = True):
        if self.ex is not None:
            self.ex.shutdown(wait=wait); self.ex = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.shutdown(True)
        return False
