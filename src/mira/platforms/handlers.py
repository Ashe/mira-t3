"""Platform-neutral webhook handlers — shared by the GitHub and GitLab
webhook layers. Each takes a provider/auth and operates through the engine;
none is tied to a specific platform's payload shape."""

from __future__ import annotations

import asyncio
import fnmatch
import inspect
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from mira.config import load_config
from mira.core.engine import ReviewEngine
from mira.core.review_status import tracker as review_tracker
from mira.dashboard.models_config import llm_config_for
from mira.index.store import IndexStore
from mira.llm import create_llm
from mira.llm.prompts.operator import with_operator_instructions
from mira.llm.prompts.review import build_conversation_prompt
from mira.llm.tool_schemas import SUBMIT_THREAD_REPLY_TOOL
from mira.llm.utils import strip_code_fences, strip_think_blocks
from mira.platforms.command_policy import is_command_allowed
from mira.platforms.mentions import strip_mentions
from mira.platforms.webhook_skips import SkipCallback, SkipReason, noop_skip

logger = logging.getLogger(__name__)

_REVIEW_KEYWORDS = {"review", "review this", "review this pr"}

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

_REJECT_KEYWORDS = {"reject", "dismiss", "resolve", "ignore"}

_REVIEW_REST_KEYWORDS = {"review-rest", "review rest", "rest", "continue"}

_HELP_KEYWORDS = {"help", "?", "commands"}

_THREAD_REPLY_ENV = Environment(
    loader=FileSystemLoader(
        str(Path(__file__).resolve().parents[1] / "llm" / "prompts" / "templates")
    ),
    trim_blocks=True,
    lstrip_blocks=True,
)

_THREAD_REPLY_TEMPLATE = _THREAD_REPLY_ENV.get_template("thread_reply.jinja2")

PAUSE_LABEL = "mira-paused"

_PAUSE_KEYWORDS = {"pause"}

_RESUME_KEYWORDS = {"resume"}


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


def classify_command(text: str, names: list[str], *, inline: bool = False) -> str:
    """Map a comment body to the command key used by command authorization."""
    normalized = strip_mentions(text, names).lower().strip()
    first_word = normalized.split()[0] if normalized.split() else ""
    if inline:
        return "reject" if first_word in _REJECT_KEYWORDS else "ask"
    if normalized in _REVIEW_KEYWORDS or extract_review_profile_command(text, names) is not None:
        return "review"
    if normalized in _REVIEW_REST_KEYWORDS:
        return "review_rest"
    if normalized in _HELP_KEYWORDS:
        return "help"
    if first_word in _PAUSE_KEYWORDS:
        return "pause"
    if first_word in _RESUME_KEYWORDS:
        return "resume"
    return "ask"


def _open_store(owner: str, repo: str, platform: str = "github") -> IndexStore:
    """Open an IndexStore for the given owner/repo."""
    return IndexStore.open(owner, repo, platform=platform)


def _help_message(bot_name: str) -> str:
    """Markdown help comment listing every command Mira understands."""
    if bot_name.lower() not in {"miracodeai", "mira"}:
        intro = (
            f"Mention `@{bot_name}` (preferred for this custom bot) in a PR comment "
            f"followed by one of these verbs (`@miracodeai` and `@mira` also work as aliases):"
        )
    else:
        intro = (
            f"Mention `@{bot_name}` in a PR comment followed by one of these verbs "
            f"(if this instance uses a custom GitHub App name, prefer mentioning that handle; "
            f"`@miracodeai` and `@mira` also work as aliases):"
        )
    return (
        f"### Mira commands\n\n"
        f"{intro}\n\n"
        f"| Command | What it does |\n"
        f"|---|---|\n"
        f"| `@{bot_name} review` | Re-run the full review on this PR. Supports `--profile fast|balanced|deep|security`. |\n"
        f"| `@{bot_name} deep-review` | Run a deep multi-perspective review (aliases: `fast-review`, `security-review`). |\n"
        f"| `@{bot_name} review-rest` | Review files that were skipped or not reviewed because a chunk failed. Aliases: `rest`, `continue`. |\n"
        f"| `@{bot_name} explain` | Ask Mira to explain the PR's changes and architecture. |\n"
        f"| `@{bot_name} pause` | Pause Mira on this PR. No more reviews until you resume. Adds a `mira-paused` label. |\n"
        f"| `@{bot_name} resume` | Resume Mira on a paused PR and re-review the latest diff. |\n"
        f"| `@{bot_name} help` | Show this message. Aliases: `?`, `commands`. |\n"
        f"| `@{bot_name} <anything else>` | Ask a free-form question about the PR. Mira will reply inline using the PR diff as context. |\n\n"
        f"On an inline review comment Mira posted, reply with `@{bot_name} reject` "
        f"(aliases: `dismiss`, `resolve`, `ignore`) to mark the thread resolved and "
        f"teach Mira not to make similar suggestions in the future.\n\n"
        f"To skip a PR entirely, include `@{bot_name} ignore` in the PR body.\n\n"
        f"Full docs: https://docs.miracode.ai/commands"
    )


_T3_PROVIDER_ALIASES = frozenset({"t3code", "t3-code", "t3_code"})


def _is_t3_provider(provider: Any) -> bool:
    return isinstance(provider, str) and provider.strip().lower() in _T3_PROVIDER_ALIASES


def _apply_stage_override(stage_cfg: Any, candidate: Any) -> Any:
    """Apply a cross-model candidate target onto a resolved stage LLMConfig."""
    effort = None if candidate.reasoning_effort == "off" else candidate.reasoning_effort
    updates: dict[str, Any] = {
        "model": candidate.to_model_spec(),
        "reasoning_effort": effort,
        "review_reasoning_effort": effort,
        "t3code_options": dict(candidate.options),
    }
    return stage_cfg.model_copy(update=updates)


def _has_stage_route(config: Any, stage: str, *, use_dashboard: bool = True) -> bool:
    """Return True if a dedicated stage route is set in YAML or dashboard DB."""
    if (
        stage == "verification"
        and isinstance(config.llm.verification_model, str)
        and config.llm.verification_model.strip()
    ):
        return True
    if (
        stage == "summary"
        and isinstance(config.llm.summary_model, str)
        and config.llm.summary_model.strip()
    ):
        return True
    if not _is_t3_provider(config.llm.provider):
        return False
    if stage in config.llm.t3code.routing:
        return True
    if not use_dashboard:
        return False
    from mira.dashboard.models_config import _load_t3_dashboard_overrides

    _eff, db_routing = _load_t3_dashboard_overrides(config.llm, use_dashboard=True)
    return stage in db_routing


def _build_stage_llms(
    config: Any,
    *,
    stage_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build per-stage LLM providers honoring multi-model routing when configured."""
    overrides = stage_overrides or {}
    review_cfg = llm_config_for("review", config.llm)
    if "review" in overrides:
        review_cfg = _apply_stage_override(review_cfg, overrides["review"])
    llm = create_llm(review_cfg)

    indexing_llm = create_llm(llm_config_for("indexing", config.llm))

    security_cfg = llm_config_for("security", config.llm)
    if "security" in overrides:
        security_cfg = _apply_stage_override(security_cfg, overrides["security"])
    security_llm = create_llm(security_cfg)

    verification_llm = (
        create_llm(llm_config_for("verification", config.llm))
        if _has_stage_route(config, "verification")
        else None
    )
    summary_llm = (
        create_llm(llm_config_for("summary", config.llm))
        if _has_stage_route(config, "summary")
        else None
    )
    dependency_llm = (
        create_llm(llm_config_for("dependency", config.llm))
        if _has_stage_route(config, "dependency")
        else None
    )
    return {
        "llm": llm,
        "indexing_llm": indexing_llm,
        "security_llm": security_llm,
        "verification_llm": verification_llm,
        "summary_llm": summary_llm,
        "dependency_llm": dependency_llm,
    }


async def _resolve_cross_model_stage_overrides(
    config: Any,
    *,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    head_branch: str = "",
) -> dict[str, Any]:
    """Best-effort cross-model + usage-aware stage override lookup."""
    if not _is_t3_provider(config.llm.provider) or not config.llm.t3code.cross_model.enabled:
        return {}
    from mira.llm.t3code.cross_model import resolve_cross_model_overrides

    try:
        return await resolve_cross_model_overrides(
            config.llm.t3code,
            owner=owner,
            repo=repo,
            pr_url=pr_url,
            pr_number=number,
            head_branch=head_branch,
        )
    except Exception as exc:
        logger.warning("Cross-model selection failed for %s (using defaults): %s", pr_url, exc)
        return {}


def review_outcome_reaction(result: Any) -> str | None:
    """Choose the PR main-post emoji reaction for a finished review.

    Returns ``"heart"`` for a clean 5/5 review, ``"+1"`` for a positive but
    imperfect review (4/5, or only suggestions/nitpicks when walkthrough is off),
    and ``None`` for negative or incomplete reviews (<=3/5, blockers, or failed
    chunks).
    """
    from mira.models import Severity

    if getattr(result, "failed_chunks", None) or getattr(result, "security_failures", None):
        return None

    comments = getattr(result, "comments", None) or []
    has_blocker = any(getattr(c, "severity", None) == Severity.BLOCKER for c in comments)
    has_warning = any(getattr(c, "severity", None) == Severity.WARNING for c in comments)
    if has_blocker:
        return None

    wt = getattr(result, "walkthrough", None)
    cs = getattr(wt, "confidence_score", None) if wt is not None else None
    score = getattr(cs, "score", None) if cs is not None else None
    if isinstance(score, int) and not isinstance(score, bool):
        if score >= 5 and not has_warning:
            return "heart"
        if score == 4:
            return "+1"
        return None

    if has_warning:
        return None
    return "heart" if not comments else "+1"


def _pr_reaction_ref(
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    *,
    pr_title: str = "",
    head_sha: str = "",
    head_branch: str = "",
) -> Any:
    from mira.models import PRInfo

    return PRInfo(
        title=pr_title,
        description="",
        base_branch="",
        head_branch=head_branch,
        url=pr_url,
        number=number,
        owner=owner,
        repo=repo,
        head_sha=head_sha,
    )


async def _safe_add_reaction(provider: Any, pr_ref: Any, reaction: str) -> None:
    fn = getattr(provider, "add_pr_reaction", None)
    if not callable(fn):
        return
    try:
        res = fn(pr_ref, reaction)
        if inspect.isawaitable(res):
            await res
    except Exception as exc:
        logger.debug("Failed to add %r reaction on %s: %s", reaction, pr_ref.url, exc)


async def _safe_remove_reaction(
    provider: Any, pr_ref: Any, reaction: str, *, bot_name: str
) -> None:
    fn = getattr(provider, "remove_pr_reaction", None)
    if not callable(fn):
        return
    try:
        res = fn(pr_ref, reaction, bot_login=bot_name)
        if inspect.isawaitable(res):
            await res
    except Exception as exc:
        logger.debug("Failed to remove %r reaction on %s: %s", reaction, pr_ref.url, exc)


async def _react_review_started(
    provider: Any, pr_ref: Any, *, bot_name: str, enabled: bool
) -> None:
    if not enabled:
        return
    await asyncio.gather(
        _safe_add_reaction(provider, pr_ref, "eyes"),
        _safe_remove_reaction(provider, pr_ref, "+1", bot_name=bot_name),
        _safe_remove_reaction(provider, pr_ref, "heart", bot_name=bot_name),
        return_exceptions=True,
    )


async def _react_review_finished(
    provider: Any, pr_ref: Any, result: Any, *, bot_name: str, enabled: bool
) -> None:
    if not enabled:
        return
    outcome = review_outcome_reaction(result)
    tasks = [_safe_remove_reaction(provider, pr_ref, "eyes", bot_name=bot_name)]
    if outcome == "heart":
        tasks.append(_safe_add_reaction(provider, pr_ref, "heart"))
        tasks.append(_safe_remove_reaction(provider, pr_ref, "+1", bot_name=bot_name))
    elif outcome == "+1":
        tasks.append(_safe_add_reaction(provider, pr_ref, "+1"))
        tasks.append(_safe_remove_reaction(provider, pr_ref, "heart", bot_name=bot_name))
    else:
        tasks.append(_safe_remove_reaction(provider, pr_ref, "+1", bot_name=bot_name))
        tasks.append(_safe_remove_reaction(provider, pr_ref, "heart", bot_name=bot_name))
    await asyncio.gather(*tasks, return_exceptions=True)


async def _react_review_failed(provider: Any, pr_ref: Any, *, bot_name: str, enabled: bool) -> None:
    if not enabled:
        return
    await _safe_remove_reaction(provider, pr_ref, "eyes", bot_name=bot_name)


async def _react_pr_merged(provider: Any, pr_ref: Any, *, enabled: bool) -> None:
    if not enabled:
        return
    await _safe_add_reaction(provider, pr_ref, "rocket")


async def _maybe_run_auto_merge(
    *,
    config: Any,
    provider: Any,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    head_sha: str,
    result: Any,
    bot_name: str,
    platform: str,
) -> None:
    """Evaluate deployment-only safe auto-approve/auto-merge after a completed review."""
    if config.auto_merge.enabled is not True or platform != "github":
        return
    try:
        from mira.core.auto_merge import maybe_auto_merge

        outcome = await maybe_auto_merge(
            cfg=config.auto_merge,
            provider=provider,
            owner=owner,
            repo=repo,
            number=number,
            pr_url=pr_url,
            head_sha=head_sha,
            result=result,
            bot_name=bot_name,
            platform=platform,
            reviewer_label=result.reviewer_label,
        )
        if outcome.merged:
            pr_ref = _pr_reaction_ref(owner, repo, number, pr_url, head_sha=head_sha)
            await _react_pr_merged(provider, pr_ref, enabled=config.review.pr_reactions is True)
    except Exception as exc:
        logger.warning("Auto-merge evaluation failed for %s: %s", pr_url, exc)


async def run_pr_review(
    provider: Any,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    is_private: bool,
    bot_name: str,
    platform: str = "github",
    pr_title: str = "",
    head_sha: str = "",
    head_branch: str = "",
    on_skip: SkipCallback = noop_skip,
) -> None:
    """Platform-neutral review core: review a PR/MR and post the result.

    Shared by the GitHub and GitLab webhook handlers — everything here goes
    through the ``provider`` abstraction and the engine, so it's the same for
    every platform.
    """
    repo_full = f"{owner}/{repo}"
    current_task = asyncio.current_task()

    skip_globs = load_config().review.skip_branches
    if head_branch and any(fnmatch.fnmatchcase(head_branch, g) for g in skip_globs):
        logger.info("Skipping %s: branch %s matches review.skip_branches", pr_url, head_branch)
        on_skip(SkipReason.SKIP_BRANCH)
        return

    # Atomically claim the slot — skips duplicate deliveries for the same SHA
    # and cancels stale in-flight reviews when a newer head_sha arrives.
    if not review_tracker.try_start(
        repo_full, number, pr_title, pr_url, head_sha=head_sha, task=current_task
    ):
        on_skip(SkipReason.BUSY)
        logger.info("Review already in progress for %s, skipping", pr_url)
        return

    pr_ref = _pr_reaction_ref(
        owner, repo, number, pr_url, pr_title=pr_title, head_sha=head_sha, head_branch=head_branch
    )
    reactions_enabled = False
    try:
        config = load_config()
        reactions_enabled = config.review.pr_reactions is True
        await _react_review_started(provider, pr_ref, bot_name=bot_name, enabled=reactions_enabled)
        if isinstance(config.review.profile, str) and config.review.profile.strip():
            from mira.llm.t3code.profiles import apply_review_profile

            config = apply_review_profile(config, config.review.profile)
        stage_overrides = await _resolve_cross_model_stage_overrides(
            config,
            owner=owner,
            repo=repo,
            number=number,
            pr_url=pr_url,
            head_branch=head_branch,
        )
        stage_llms = _build_stage_llms(config, stage_overrides=stage_overrides)
        engine = ReviewEngine(
            config=config,
            provider=provider,
            bot_name=bot_name,
            **stage_llms,
        )

        from mira.dashboard.api import _app_db

        # Keep visibility current — the blast-radius filter relies on it to avoid
        # naming private repos in a public repo's review.
        try:
            _app_db.set_repo_visibility(owner, repo, is_private, platform=platform)
        except sqlite3.OperationalError as exc:
            logger.debug("set_repo_visibility failed (ignored): %s", exc)

        repo_record = _app_db.get_repo(owner, repo, platform=platform)
        is_indexed = bool(repo_record and repo_record.status == "ready")

        logger.info("Reviewing %s (indexed=%s)", pr_url, is_indexed)
        result = await engine.review_pr(pr_url)
        # Reactions settle before the slot frees, so a newer review never races them.
        await _react_review_finished(
            provider, pr_ref, result, bot_name=bot_name, enabled=reactions_enabled
        )
        review_tracker.complete(
            repo_full, number, head_sha=head_sha, t3_sessions=result.t3_sessions
        )
    except asyncio.CancelledError:
        logger.info("Review cancelled (superseded by newer commit) for %s", pr_url)
        raise
    except Exception as exc:
        await _react_review_failed(provider, pr_ref, bot_name=bot_name, enabled=reactions_enabled)
        review_tracker.fail(repo_full, number, str(exc), head_sha=head_sha)
        raise

    # The walkthrough comment already carries the "more accurate after indexing"
    # nudge for unindexed repos, so we don't post a separate note here — that
    # would repeat on every push.

    logger.info("Review complete for %s", pr_url)

    await _maybe_run_auto_merge(
        config=config,
        provider=provider,
        owner=owner,
        repo=repo,
        number=number,
        pr_url=pr_url,
        head_sha=head_sha,
        result=result,
        bot_name=bot_name,
        platform=platform,
    )

    from mira.models import Severity, build_review_stats
    from mira.outbound_webhooks import (
        REVIEW_COMPLETED,
        REVIEW_HIGH_SEVERITY,
        dispatch_event,
    )

    stats = build_review_stats(result.comments)
    event_data = {
        "repo": repo_full,
        "pr_url": pr_url,
        "number": number,
        "comments": len(result.comments),
        "key_issues": len(result.key_issues),
        "severities": {sev.name.lower(): n for sev, n in stats.items()},
    }
    if result.outcome is not None:
        event_data["outcome"] = json.loads(result.outcome.to_json())
    await dispatch_event(REVIEW_COMPLETED, event_data)
    if any(sev >= Severity.WARNING for sev in stats):
        await dispatch_event(REVIEW_HIGH_SEVERITY, event_data)


async def run_pr_command(
    provider: Any,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    question: str,
    actor: str,
    bot_name: str,
    platform: str = "github",
    pr_title: str = "",
    user_id: int | str | None = None,
    on_skip: SkipCallback = noop_skip,
) -> None:
    """Platform-neutral handler for an @-mention command on a PR/MR.

    Dispatches help / review / review-rest / free-form Q&A through the provider
    and engine. Shared by the GitHub and GitLab comment handlers.
    """
    repo_full = f"{owner}/{repo}"
    config = load_config()

    command = classify_command(question, [])
    if not await is_command_allowed(
        config,
        command,
        actor,
        provider=provider,
        owner=owner,
        repo=repo,
        user_id=user_id,
    ):
        if command in {"review", "review_rest"}:
            on_skip(SkipReason.DENIED)
        return

    # Pause/resume/reject have dedicated handlers; never fall through to a
    # paid free-form answer if one is misrouted here.
    if command not in {"review", "review_rest", "help", "ask"}:
        logger.warning("Command %r cannot run through run_pr_command", command)
        return

    requested_profile = extract_review_profile_command(question, [])
    if requested_profile:
        from mira.llm.t3code.profiles import apply_review_profile

        try:
            config = apply_review_profile(config, requested_profile)
        except ValueError as exc:
            pr_info_err = await provider.get_pr_info(pr_url)
            await provider.post_comment(pr_info_err, f"> @{actor}: {exc}")
            return

    stage_overrides: dict[str, Any] = {}
    if command in {"review", "review_rest"}:
        cmd_branch = ""
        if _is_t3_provider(config.llm.provider) and config.llm.t3code.cross_model.enabled:
            try:
                pr_info_cmd = await provider.get_pr_info(pr_url)
                cmd_branch = getattr(pr_info_cmd, "head_branch", "") or ""
            except Exception:
                cmd_branch = ""
        stage_overrides = await _resolve_cross_model_stage_overrides(
            config,
            owner=owner,
            repo=repo,
            number=number,
            pr_url=pr_url,
            head_branch=cmd_branch,
        )
    stage_llms = _build_stage_llms(config, stage_overrides=stage_overrides)
    llm = stage_llms["llm"]

    is_review = command == "review"
    is_review_rest = command == "review_rest"
    is_help = command == "help"

    if is_help:
        pr_info_for_help = await provider.get_pr_info(pr_url)
        await provider.post_comment(pr_info_for_help, _help_message(bot_name))
        logger.info("Help requested on %s by @%s", pr_url, actor)
        return

    if is_review_rest:
        from mira.dashboard.api import _app_db

        progress = _app_db.get_pr_review_progress(owner, repo, number, platform=platform)
        if not progress or not progress.skipped_paths:
            on_skip(SkipReason.NO_REMAINING)
            pr_info_for_reply = await provider.get_pr_info(pr_url)
            await provider.post_comment(
                pr_info_for_reply,
                f"> @{actor}: nothing left to review — every file in this "
                "PR has already been covered. 🎉",
            )
            return
        engine = ReviewEngine(
            config=config,
            provider=provider,
            bot_name=bot_name,
            **stage_llms,
        )
        engine._review_only_paths = set(progress.skipped_paths)  # type: ignore[attr-defined]
        if not review_tracker.try_start(repo_full, number, pr_title, pr_url):
            on_skip(SkipReason.BUSY)
            logger.info("Review already in progress for %s, skipping", pr_url)
            return
        pr_ref = _pr_reaction_ref(owner, repo, number, pr_url, pr_title=pr_title)
        reactions_enabled = config.review.pr_reactions is True
        await _react_review_started(provider, pr_ref, bot_name=bot_name, enabled=reactions_enabled)
        logger.info(
            "review-rest on %s by @%s — %d file(s)", pr_url, actor, len(progress.skipped_paths)
        )
        try:
            res = await engine.review_pr(pr_url)
            await _react_review_finished(
                provider, pr_ref, res, bot_name=bot_name, enabled=reactions_enabled
            )
            review_tracker.complete(repo_full, number, t3_sessions=res.t3_sessions)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await _react_review_failed(
                provider, pr_ref, bot_name=bot_name, enabled=reactions_enabled
            )
            review_tracker.fail(repo_full, number, str(exc))
            raise
        logger.info("Review complete for %s (review-rest)", pr_url)
    elif is_review:
        engine = ReviewEngine(
            config=config,
            provider=provider,
            bot_name=bot_name,
            **stage_llms,
        )
        if not review_tracker.try_start(repo_full, number, pr_title, pr_url):
            on_skip(SkipReason.BUSY)
            logger.info("Review already in progress for %s, skipping", pr_url)
            return
        pr_ref = _pr_reaction_ref(owner, repo, number, pr_url, pr_title=pr_title)
        reactions_enabled = config.review.pr_reactions is True
        await _react_review_started(provider, pr_ref, bot_name=bot_name, enabled=reactions_enabled)
        logger.info(
            "Re-review triggered for %s by @%s (profile=%s)",
            pr_url,
            actor,
            requested_profile or config.review.profile or "default",
        )
        try:
            res = await engine.review_pr(pr_url)
            await _react_review_finished(
                provider, pr_ref, res, bot_name=bot_name, enabled=reactions_enabled
            )
            review_tracker.complete(repo_full, number, t3_sessions=res.t3_sessions)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await _react_review_failed(
                provider, pr_ref, bot_name=bot_name, enabled=reactions_enabled
            )
            review_tracker.fail(repo_full, number, str(exc))
            raise
        logger.info("Review complete for %s (command)", pr_url)
        # The SHA review_pr fetched before reviewing. Never re-fetch here: a push
        # during the review would pin auto-merge to unreviewed code. Empty fails closed.
        cmd_head_sha = getattr(getattr(engine, "_pr_info", None), "head_sha", "") or ""
        await _maybe_run_auto_merge(
            config=config,
            provider=provider,
            owner=owner,
            repo=repo,
            number=number,
            pr_url=pr_url,
            head_sha=cmd_head_sha,
            result=res,
            bot_name=bot_name,
            platform=platform,
        )
    else:
        chat_llm = (
            create_llm(llm_config_for("chat", config.llm))
            if _has_stage_route(config, "chat")
            else llm
        )
        prompt_question = (
            "Explain the purpose, architecture, key changes, and potential risks of this pull request."
            if question.strip().lower() == "explain"
            else question
        )
        pr_info = await provider.get_pr_info(pr_url)
        diff_text = await provider.get_pr_diff(pr_info)
        messages = build_conversation_prompt(
            question=prompt_question,
            diff_text=diff_text,
            pr_title=pr_info.title,
            pr_description=pr_info.description,
            custom_instructions=config.review.custom_instructions,
        )
        response = await chat_llm.complete(messages, json_mode=False)
        await provider.post_comment(pr_info, f"> @{actor} asked: {question}\n\n{response}")
        logger.info("Replied to comment on %s", pr_url)


async def run_thread_reply(
    provider: Any,
    pr_info: Any,
    human_reply: str,
    comment_id: int,
    *,
    original_suggestion: str = "",
    thread_id: str | None = None,
    comment_node_id: str | None = None,
    comment_path: str = "",
    comment_line: int = 0,
    actor: str = "",
    bot_name: str = "miracodeai",
    platform: str = "github",
    user_id: int | str | None = None,
) -> None:
    """Platform-neutral free-form thread reply with intent classification.

    The LLM classifies the human's message and we respond accordingly:
    ``disagreement`` → reply + resolve the thread + record a ``rejected``
    feedback signal (same learning signal as an explicit reject); ``question``
    → answer, leave open; ``agreement`` / ``other`` → acknowledge, leave open.
    """
    config = load_config()
    if not await is_command_allowed(
        config,
        "ask",
        actor,
        provider=provider,
        owner=pr_info.owner,
        repo=pr_info.repo,
        user_id=user_id,
    ):
        return
    llm = create_llm(llm_config_for("indexing", config.llm))
    prompt = _THREAD_REPLY_TEMPLATE.render(
        user_reply=human_reply or "(empty)",
        original_suggestion=original_suggestion,
    )
    # Tool calling forces a schema-valid result — more reliable than parsing
    # free-form JSON. The provider's tenacity decorator retries transient fails.
    try:
        raw = await llm.complete_with_tools(
            messages=with_operator_instructions(
                [{"role": "user", "content": prompt}], config.review.custom_instructions
            ),
            tools=[SUBMIT_THREAD_REPLY_TOOL],
            temperature=0.0,
        )
        data = json.loads(strip_think_blocks(strip_code_fences(raw))) if raw else {}
    except Exception as exc:
        logger.warning("Free-form thread reply LLM call failed: %s", exc)
        return

    intent = str(data.get("intent", "other")).lower()
    reply_text = str(data.get("reply", "")).strip()
    if not reply_text:
        logger.warning("Free-form thread reply: empty reply (intent=%s). Skipping.", intent)
        return

    try:
        await provider.reply_to_review_comment(pr_info, comment_id, reply_text)
    except Exception as exc:
        logger.warning("Failed to post thread reply: %s", exc)
        return

    # A free-form disagreement is an implicit ``reject``: resolving the thread
    # and recording feedback must honour the reject policy, not just ``ask``.
    if intent == "disagreement" and await is_command_allowed(
        config,
        "reject",
        actor,
        provider=provider,
        owner=pr_info.owner,
        repo=pr_info.repo,
        user_id=user_id,
    ):
        try:
            tid = thread_id
            if tid is None and comment_node_id:
                tid = await provider.get_thread_id_for_comment(comment_node_id, pr_info)
            if tid:
                await provider.resolve_threads(pr_info, [tid])
        except Exception as exc:
            logger.warning("Failed to resolve disagreement thread: %s", exc)
        try:
            store = _open_store(pr_info.owner, pr_info.repo, platform)
            try:
                store.record_feedback(
                    pr_number=pr_info.number,
                    pr_url=pr_info.url,
                    comment_path=comment_path,
                    comment_line=comment_line,
                    comment_category="",
                    comment_severity="",
                    comment_title="",
                    signal="rejected",
                    actor=actor,
                )
            finally:
                store.close()
        except Exception as fb_err:
            logger.debug("Failed to record disagreement feedback: %s", fb_err)

    logger.info("Thread reply (%s) on %s: %s", intent, pr_info.url, reply_text[:80])


async def run_pr_merged_learning(
    provider: Any,
    pr_info: Any,
    bot_name: str,
    merged_by: str,
    platform: str = "github",
) -> None:
    """Platform-neutral merge-time learning: record accept/reject + human-review
    signals and synthesize rules. Shared by GitHub and GitLab."""
    from mira.providers.formatting import parse_bot_comment_metadata

    owner, repo, number, pr_url = pr_info.owner, pr_info.repo, pr_info.number, pr_info.url
    store = _open_store(owner, repo, platform)
    accepted = 0
    human_recorded = 0
    deterministic_rules = 0
    llm_rules = 0
    try:
        existing = store.list_feedback(limit=2000)
        if any(
            e.signal in ("accepted", "human_review") and e.pr_number == number for e in existing
        ):
            logger.info("PR %s already processed for merge-time learning", pr_url)
            return
        rejected_locations = {
            (e.comment_path, e.comment_line)
            for e in existing
            if e.signal == "rejected" and e.pr_number == number
        }

        try:
            bot_threads = await provider.get_all_bot_threads(pr_info)
        except Exception as exc:
            logger.warning("Failed to fetch bot threads for %s: %s", pr_url, exc)
            bot_threads = []

        bot_events: list[dict] = []
        for thread in bot_threads:
            if (thread.path, thread.line) in rejected_locations:
                continue
            meta = parse_bot_comment_metadata(thread.body)
            if not meta["category"]:
                continue
            bot_events.append(
                {
                    "pr_number": number,
                    "pr_url": pr_url,
                    "comment_path": thread.path,
                    "comment_line": thread.line,
                    "comment_category": meta["category"],
                    "comment_severity": meta["severity"],
                    "comment_title": meta["title"],
                    "signal": "accepted",
                    "actor": merged_by,
                    "pr_author": pr_info.author,
                }
            )

        try:
            human_comments = await provider.get_human_review_comments(pr_info, bot_name)
        except Exception as exc:
            logger.warning("Failed to fetch human review comments for %s: %s", pr_url, exc)
            human_comments = []

        human_events: list[dict] = []
        for hc in human_comments:
            body = (hc.body or "").strip()
            if not body:
                continue
            human_events.append(
                {
                    "pr_number": number,
                    "pr_url": pr_url,
                    "comment_path": hc.path,
                    "comment_line": hc.line,
                    "comment_category": "human_review",
                    "comment_severity": "",
                    "comment_title": body[:2000],
                    "signal": "human_review",
                    "actor": hc.author,
                    "pr_author": pr_info.author,
                }
            )

        if bot_events:
            store.record_bulk_feedback(bot_events)
            accepted = len(bot_events)
        if human_events:
            store.record_bulk_feedback(human_events)
            human_recorded = len(human_events)

        from mira.analysis.feedback import synthesize_from_human_reviews, synthesize_rules

        deterministic_rules = synthesize_rules(store)

        if human_recorded > 0:
            try:
                config = load_config()
                from mira.dashboard.models_config import llm_config_for

                indexing_llm = create_llm(llm_config_for("indexing", config.llm))
                llm_rules = await synthesize_from_human_reviews(
                    store, indexing_llm, include_author_metadata=config.llm.include_author_metadata
                )
            except Exception as exc:
                logger.warning("LLM rule synthesis failed for %s: %s", pr_url, exc)
    finally:
        store.close()

    logger.info(
        "PR merged %s: recorded %d accepted + %d human review events; "
        "upserted %d deterministic + %d LLM rules",
        pr_url,
        accepted,
        human_recorded,
        deterministic_rules,
        llm_rules,
    )
