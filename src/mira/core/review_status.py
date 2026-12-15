"""In-memory review status tracker for active/in-flight reviews."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field


@dataclass
class ReviewStatus:
    repo: str  # "owner/repo"
    pr_number: int
    pr_title: str
    pr_url: str
    status: str  # "reviewing", "completed", "failed", "cancelled"
    started_at: float = 0.0
    finished_at: float = 0.0
    error: str = ""
    head_sha: str = ""
    t3_sessions: list[dict] = field(default_factory=list)


class ReviewTracker:
    """Thread-safe tracker for active review jobs with stale-SHA cancellation.

    Completed/failed jobs older than _TTL_SECONDS are evicted from memory
    since they are already persisted in the per-repo review events DB.
    """

    _TTL_SECONDS = 3600  # 1 hour

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, ReviewStatus] = {}
        self._tasks: dict[str, asyncio.Task[object]] = {}

    def _key(self, repo: str, pr_number: int) -> str:
        return f"{repo}#{pr_number}"

    def start(
        self,
        repo: str,
        pr_number: int,
        pr_title: str,
        pr_url: str,
        *,
        head_sha: str = "",
    ) -> None:
        with self._lock:
            key = self._key(repo, pr_number)
            self._jobs[key] = ReviewStatus(
                repo=repo,
                pr_number=pr_number,
                pr_title=pr_title,
                pr_url=pr_url,
                status="reviewing",
                started_at=time.time(),
                head_sha=head_sha,
            )

    def try_start(
        self,
        repo: str,
        pr_number: int,
        pr_title: str,
        pr_url: str,
        *,
        head_sha: str = "",
        task: asyncio.Task[object] | None = None,
    ) -> bool:
        """Atomically claim a review slot.

        - If an in-flight review exists for the same ``head_sha`` (or neither
          specifies a SHA), returns False to preserve webhook idempotency.
        - If an in-flight review exists for an *older* ``head_sha`` and a
          distinct ``head_sha`` arrives, cancels the stale asyncio task (which
          interrupts any active T3 Code thread) and claims the slot for the new
          SHA.
        """
        stale_task: asyncio.Task[object] | None = None
        with self._lock:
            self._evict_old()
            key = self._key(repo, pr_number)
            existing = self._jobs.get(key)
            if existing and existing.status == "reviewing":
                if not head_sha or not existing.head_sha or existing.head_sha == head_sha:
                    return False
                stale_task = self._tasks.pop(key, None)
                existing.status = "cancelled"
                existing.finished_at = time.time()
            self._jobs[key] = ReviewStatus(
                repo=repo,
                pr_number=pr_number,
                pr_title=pr_title,
                pr_url=pr_url,
                status="reviewing",
                started_at=time.time(),
                head_sha=head_sha,
            )
            if task is not None:
                self._tasks[key] = task
        if stale_task is not None and not stale_task.done():
            stale_task.cancel()
        return True

    def attach_task(self, repo: str, pr_number: int, task: asyncio.Task[object]) -> None:
        with self._lock:
            self._tasks[self._key(repo, pr_number)] = task

    def complete(
        self,
        repo: str,
        pr_number: int,
        *,
        head_sha: str = "",
        t3_sessions: list[dict] | None = None,
    ) -> None:
        with self._lock:
            key = self._key(repo, pr_number)
            job = self._jobs.get(key)
            if not job:
                return
            # Ignore completion from a superseded stale SHA so it cannot clobber the active run.
            if head_sha and job.head_sha and job.head_sha != head_sha:
                return
            self._tasks.pop(key, None)
            job.status = "completed"
            job.finished_at = time.time()
            if t3_sessions:
                job.t3_sessions = list(t3_sessions)

    def fail(
        self,
        repo: str,
        pr_number: int,
        error: str = "",
        *,
        head_sha: str = "",
    ) -> None:
        with self._lock:
            key = self._key(repo, pr_number)
            job = self._jobs.get(key)
            if not job:
                return
            if head_sha and job.head_sha and job.head_sha != head_sha:
                return
            self._tasks.pop(key, None)
            job.status = "failed"
            job.error = error
            job.finished_at = time.time()

    def get_active(self) -> list[ReviewStatus]:
        with self._lock:
            self._evict_old()
            return [j for j in self._jobs.values() if j.status == "reviewing"]

    def get_all(self) -> list[ReviewStatus]:
        with self._lock:
            self._evict_old()
            return list(self._jobs.values())

    def _evict_old(self) -> None:
        now = time.time()
        kept: dict[str, ReviewStatus] = {}
        for k, j in self._jobs.items():
            if (
                j.status == "reviewing"
                or j.finished_at == 0
                or (now - j.finished_at) <= self._TTL_SECONDS
            ):
                kept[k] = j
            else:
                self._tasks.pop(k, None)
        self._jobs = kept
        # Drop references to completed tasks even while their status record stays cached.
        for k, task in list(self._tasks.items()):
            if task.done():
                self._tasks.pop(k, None)


tracker = ReviewTracker()
