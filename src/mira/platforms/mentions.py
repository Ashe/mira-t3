"""Bot @-mention matching, shared across platforms.

Mira answers to its configured ``bot_name`` (e.g. ``@my-reviewer``), its real
account identity (GitHub App slug / GitLab bot username), and the built-in
``@miracodeai`` / ``@mira`` aliases so teammates are never silently ignored
when using a custom App name or default docs handle.
"""

from __future__ import annotations

import re

from mira.platforms.webhook_skips import SkipReason

_DEFAULT_MENTION_ALIASES = ("miracodeai", "mira")


def _mention_pattern(name: str) -> str:
    return rf"(?<![\w.-])@{re.escape(name)}(?![\w-])"


def mention_names(bot_name: str, bot_identity: str | None) -> list[str]:
    """The handles to match: configured name, real identity, and built-in aliases."""
    names: list[str] = []
    seen: set[str] = set()
    for candidate in (bot_name, bot_identity, *_DEFAULT_MENTION_ALIASES):
        if not candidate:
            continue
        key = candidate.lower()
        if key not in seen:
            seen.add(key)
            names.append(candidate)
    return names


def has_mention(text: str, names: list[str]) -> bool:
    return any(re.search(_mention_pattern(n), text, re.IGNORECASE) for n in names)


def strip_mentions(text: str, names: list[str]) -> str:
    out = text
    for n in names:
        out = re.sub(rf"{_mention_pattern(n)}[ \t]*", "", out, flags=re.IGNORECASE)
    return out.strip()


def command_after_mention(text: str, names: list[str]) -> str:
    """The first word following ``@<name>`` for any matched name (lowercased),
    or "" — e.g. "@mira review" → "review"."""
    for n in names:
        m = re.search(rf"{_mention_pattern(n)}\s+(\w+)", text, re.IGNORECASE)
        if m:
            return m.group(1).lower()
    return ""


def author_is_filtered(login: str, allowed: list[str], blocked: list[str]) -> bool:
    return author_filter_reason(login, allowed, blocked) is not None


def author_filter_reason(login: str, allowed: list[str], blocked: list[str]) -> SkipReason | None:
    """Why `login` should be skipped for auto-review, if applicable.

    Precedence (matches GitHub issue #180):
      - empty `login` → never filtered (no sender info → let the
        dispatcher's existing bot-self check do its job);
      - `blocked` wins: matches against the raw login OR the login
        with a trailing `[bot]` stripped (so `dependabot` in `blocked`
        matches `dependabot[bot]` from the webhook);
      - then if `allowed` is non-empty and `login` (raw or stripped)
        is not in it → filtered.
    """
    if not login:
        return None
    variants = {login, login.removesuffix("[bot]")}
    if any(v in blocked for v in variants):
        return SkipReason.BLOCKED
    if allowed and not any(v in allowed for v in variants):
        return SkipReason.NOT_ALLOWED
    return None
