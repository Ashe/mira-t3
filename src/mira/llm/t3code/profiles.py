"""Review profiles layered cleanly on top of Mira's existing review configuration.

Built-in profiles (`fast`, `balanced`, `deep`, `security`) adjust Mira's
existing ``review``, ``filter``, and ``llm`` settings without duplicating the
review pipeline. Deployment configs can also define custom profiles under
``review.profiles``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from mira.config import MiraConfig


class ReviewProfileConfig(BaseModel):
    """Named preset of review depth, filtering, and reasoning settings."""

    description: str = ""
    # ReviewConfig overrides
    self_critique: bool | None = None
    security_pass: bool | None = None
    security_agentic: bool | None = None
    second_look: bool | None = None
    walkthrough: bool | None = None
    walkthrough_sequence_diagram: bool | None = None
    dependency_overlap: bool | None = None
    blast_radius: bool | None = None
    code_context: bool | None = None
    focus_only_on_problems: bool | None = None
    max_chunks_per_review: int | None = Field(default=None, ge=1, le=20)
    ensemble_runs: int | None = Field(default=None, ge=1, le=5)
    # FilterConfig overrides
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    max_comments: int | None = Field(default=None, ge=1, le=100)
    min_severity: str | None = None
    # LLM reasoning override ("off" | "low" | "medium" | "high" | "xhigh" | "max")
    review_reasoning_effort: str | None = None
    # Restrict review to security focus only (skips non-security nitpicks)
    security_only: bool = False


BUILTIN_REVIEW_PROFILES: dict[str, ReviewProfileConfig] = {
    "fast": ReviewProfileConfig(
        description="Single reviewing pass, high-confidence findings, minimal agent usage.",
        self_critique=False,
        security_pass=False,
        second_look=False,
        walkthrough_sequence_diagram=False,
        dependency_overlap=False,
        confidence_threshold=0.8,
        min_severity="warning",
        max_comments=5,
        focus_only_on_problems=True,
        review_reasoning_effort="low",
    ),
    "balanced": ReviewProfileConfig(
        description="Primary review with repository context, security sweep, and self-critique verification.",
        self_critique=True,
        security_pass=True,
        second_look=False,
        walkthrough=True,
        code_context=True,
        dependency_overlap=True,
        confidence_threshold=0.7,
        review_reasoning_effort="medium",
    ),
    "deep": ReviewProfileConfig(
        description="Thorough multi-perspective analysis with security pass, second-look recall, and high reasoning.",
        self_critique=True,
        security_pass=True,
        second_look=True,
        walkthrough=True,
        walkthrough_sequence_diagram=True,
        code_context=True,
        blast_radius=True,
        dependency_overlap=True,
        confidence_threshold=0.65,
        max_comments=10,
        review_reasoning_effort="high",
    ),
    "security": ReviewProfileConfig(
        description="Dedicated security analysis focused on auth, injection, secrets, CVEs, and data exposure.",
        self_critique=True,
        security_pass=True,
        second_look=False,
        walkthrough=True,
        walkthrough_sequence_diagram=False,
        focus_only_on_problems=True,
        confidence_threshold=0.65,
        min_severity="warning",
        max_comments=12,
        review_reasoning_effort="high",
        security_only=True,
    ),
}


def available_profiles(
    custom_profiles: dict[str, ReviewProfileConfig] | None = None,
) -> dict[str, ReviewProfileConfig]:
    """Return merged built-in and deployment-defined custom profiles."""
    merged = dict(BUILTIN_REVIEW_PROFILES)
    if custom_profiles:
        for name, profile in custom_profiles.items():
            merged[name.strip().lower()] = profile
    return merged


def apply_review_profile(config: MiraConfig, profile_name: str | None = None) -> MiraConfig:
    """Return a copy of `config` with the named (or configured) review profile applied.

    Returns `config` unchanged when no profile is active (`None` or `""`).
    """
    active_name = (profile_name or config.review.profile or "").strip().lower()
    if not active_name:
        return config

    profiles = available_profiles(config.review.profiles)
    profile = profiles.get(active_name)
    if profile is None:
        valid = ", ".join(sorted(profiles))
        raise ValueError(f"Unknown review profile {active_name!r}. Available: {valid}")

    review_updates: dict[str, Any] = {"profile": active_name}
    for field_name in (
        "self_critique",
        "security_pass",
        "security_agentic",
        "second_look",
        "walkthrough",
        "walkthrough_sequence_diagram",
        "dependency_overlap",
        "blast_radius",
        "code_context",
        "focus_only_on_problems",
        "max_chunks_per_review",
        "ensemble_runs",
    ):
        val = getattr(profile, field_name)
        if val is not None:
            review_updates[field_name] = val

    filter_updates: dict[str, Any] = {}
    for field_name in ("confidence_threshold", "max_comments", "min_severity"):
        val = getattr(profile, field_name)
        if val is not None:
            filter_updates[field_name] = val

    llm_updates: dict[str, Any] = {}
    if profile.review_reasoning_effort is not None:
        llm_updates["review_reasoning_effort"] = profile.review_reasoning_effort

    new_review = type(config.review).model_validate(
        {**config.review.model_dump(), **review_updates}
    )
    new_filter = (
        type(config.filter).model_validate({**config.filter.model_dump(), **filter_updates})
        if filter_updates
        else config.filter
    )
    new_llm = (
        type(config.llm).model_validate({**config.llm.model_dump(), **llm_updates})
        if llm_updates
        else config.llm
    )
    return config.model_copy(
        update={
            "review": new_review,
            "filter": new_filter,
            "llm": new_llm,
        }
    )


def apply_profile_with_cli_overrides(config: Any, overrides: dict[str, Any]) -> Any:
    """Apply `config.review.profile`, then re-apply explicit CLI flags on top of its defaults."""
    profile_name = config.review.profile
    if not (isinstance(profile_name, str) and profile_name.strip()):
        return config
    config = apply_review_profile(config, profile_name)
    cli_only = {k: v for k, v in overrides.items() if k != "review.profile"}
    if not cli_only:
        return config
    updates = {}
    for section in ("review", "filter", "llm"):
        upd = {k.split(".", 1)[1]: v for k, v in cli_only.items() if k.startswith(f"{section}.")}
        if upd:
            updates[section] = getattr(config, section).model_copy(update=upd)
    return config.model_copy(update=updates) if updates else config
