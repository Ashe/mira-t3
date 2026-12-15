"""Review-profile commands like `@mira deep-review` or `@mira review --profile deep` (fork feature)."""

from __future__ import annotations

from mira.platforms.mentions import strip_mentions

_PROFILE_REVIEW_KEYWORDS: dict[str, str] = {
    "fast-review": "fast",
    "fast review": "fast",
    "deep-review": "deep",
    "deep review": "deep",
    "security-review": "security",
    "security review": "security",
    "balanced-review": "balanced",
    "balanced review": "balanced",
}


def extract_review_profile_command(text: str, names: list[str]) -> str | None:
    """Return a requested review profile name from a command like `deep-review` or `review --profile deep`."""
    normalized = strip_mentions(text, names).lower().strip()
    if normalized in _PROFILE_REVIEW_KEYWORDS:
        return _PROFILE_REVIEW_KEYWORDS[normalized]
    parts = normalized.split()
    if len(parts) >= 2 and parts[0] == "review":
        if parts[1] in {"--profile", "-p"} and len(parts) >= 3:
            return parts[2]
        if parts[1].startswith("--profile="):
            return parts[1].split("=", 1)[1]
    return None
