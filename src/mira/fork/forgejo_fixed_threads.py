"""Forgejo review comments Mira confirmed fixed, kept across restarts.

Forgejo has no API to resolve a review conversation (only its web UI can), so
Mira cannot mark a thread resolved there the way it does on GitHub. When Mira's
own fix verification confirms a thread fixed, its comment id is recorded here
instead, and the Forgejo provider treats it as resolved from then on. Each PR's
ids are one JSON list in the app database's settings table, so they survive a
restart on SQLite and Postgres alike.
"""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

SETTING_PREFIX = "fork.forgejo_fixed_threads"


def _db() -> Any:
    from mira.dashboard.api import _app_db

    return _app_db


def _key(owner: str, repo: str, number: int) -> str:
    return f"{SETTING_PREFIX}:{owner.lower()}/{repo.lower()}#{int(number)}"


def _read(db: Any, key: str) -> set[str]:
    data = json.loads(db.get_setting(key) or "[]")
    if not isinstance(data, list):
        raise ValueError(f"{key} is not a list")
    return {str(i) for i in data if isinstance(i, (str, int)) and str(i)}


def load(owner: str, repo: str, number: int) -> set[str]:
    """Comment ids Mira confirmed fixed on this PR.

    Empty if there are none or they can't be read, so the threads keep blocking.
    """
    try:
        db = _db()
        return set() if db is None else _read(db, _key(owner, repo, number))
    except Exception as exc:
        logger.warning(
            "Could not read Forgejo fixed threads for %s/%s#%s: %s", owner, repo, number, exc
        )
        return set()


def add(owner: str, repo: str, number: int, comment_ids: list[str]) -> int:
    """Record comment ids as fixed. Returns how many were recorded: 0 if saving failed."""
    ids = {str(i) for i in comment_ids if str(i)}
    if not ids:
        return 0
    try:
        db = _db()
        if db is None:
            raise RuntimeError("app database is not available")
        # Read strictly: an unreadable entry is never overwritten with fewer ids.
        key = _key(owner, repo, number)
        db.set_setting(key, json.dumps(sorted(_read(db, key) | ids)))
    except Exception as exc:
        logger.warning(
            "Could not record Forgejo fixed threads for %s/%s#%s: %s", owner, repo, number, exc
        )
        return 0
    return len(ids)
