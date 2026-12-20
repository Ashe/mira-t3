"""Forgejo review comments Mira confirmed fixed, kept across restarts.

Forgejo has no API to resolve a review conversation (only its web UI can), so
Mira cannot mark a thread resolved there the way it does on GitHub. When Mira's
own fix verification confirms a thread fixed, its comment id is recorded here
instead, and the Forgejo provider treats it as resolved from then on.

Each confirmed comment is its own row in the app database's settings table,
keyed by Forgejo instance, repo, PR and comment id. A write is one upsert on
that unique key, so concurrent verifications never overwrite each other's
fixes, and the rows survive a restart on SQLite and Postgres alike. Anything
missing, unreadable or not exactly the marker value counts as not fixed.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote, urlsplit

logger = logging.getLogger(__name__)

SETTING_PREFIX = "fork.forgejo_fixed_threads"
FIXED = "fixed"


def _db() -> Any:
    from mira.dashboard.api import _app_db

    return _app_db


def instance_id(api_url: str) -> str:
    """A Forgejo instance's identity from its API URL: host, port and any subpath.

    ``https://Forge.Example/git/api/v1/`` becomes ``forge.example/git``. The scheme
    and a default port are dropped, since they don't change which instance it is.
    """
    url = urlsplit(api_url.strip())
    host = (url.hostname or "").lower()
    if not host:
        raise ValueError(f"cannot tell the Forgejo instance from {api_url!r}")
    port = url.port
    if port and (url.scheme, port) not in {("http", 80), ("https", 443)}:
        host = f"{host}:{port}"
    path = url.path.rstrip("/").removesuffix("/api/v1").rstrip("/")
    return host + path


def valid_comment_id(value: object) -> str | None:
    """The id as a string if it is a positive integer id, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value) if value > 0 else None
    if isinstance(value, str) and value.isascii() and value.isdigit() and int(value) > 0:
        return str(int(value))
    return None


def _key(instance: str, owner: str, repo: str, number: int, comment_id: str) -> str:
    # Each part is quoted with nothing kept safe, so no value can contain the
    # separators and two different threads can never share a key.
    parts = (instance.lower(), owner.lower(), repo.lower())
    instance_q, owner_q, repo_q = (quote(p, safe="") for p in parts)
    return f"{SETTING_PREFIX}:{instance_q}/{owner_q}/{repo_q}#{int(number)}:{comment_id}"


def load(
    instance: str, owner: str, repo: str, number: int, comment_ids: Iterable[object]
) -> set[str]:
    """Which of ``comment_ids`` Mira confirmed fixed on this PR.

    A missing row means not fixed. A row with any other value than the marker
    is corrupt: it also counts as not fixed, and is logged. If the database
    can't be read at all, nothing counts as fixed, so the threads keep blocking.
    """
    ids = {cid for cid in (valid_comment_id(c) for c in comment_ids) if cid}
    if not ids:
        return set()
    try:
        db = _db()
        if db is None:
            return set()
        fixed: set[str] = set()
        for cid in ids:
            key = _key(instance, owner, repo, number, cid)
            value = db.get_setting(key)
            if value == FIXED:
                fixed.add(cid)
            elif value is not None:
                logger.warning("Ignoring corrupt Forgejo fixed-thread record %s", key)
        return fixed
    except Exception as exc:
        logger.warning(
            "Could not read Forgejo fixed threads for %s/%s#%s: %s", owner, repo, number, exc
        )
        return set()


def add(instance: str, owner: str, repo: str, number: int, comment_ids: Iterable[object]) -> int:
    """Record comment ids as fixed. Returns how many were recorded.

    Ids that aren't positive integers are never recorded, so a thread without a
    usable id can't be marked fixed. A failed write counts as not recorded.
    """
    ids = {cid for cid in (valid_comment_id(c) for c in comment_ids) if cid}
    if not ids:
        return 0
    db = _db()
    if db is None:
        logger.warning("No app database: cannot record Forgejo fixed threads")
        return 0
    saved = 0
    for cid in sorted(ids):
        try:
            db.set_setting(_key(instance, owner, repo, number, cid), FIXED)
            saved += 1
        except Exception as exc:
            logger.warning(
                "Could not record Forgejo fixed thread %s on %s/%s#%s: %s",
                cid,
                owner,
                repo,
                number,
                exc,
            )
    return saved
