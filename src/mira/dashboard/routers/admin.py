"""Dashboard admin routes"""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import nullcontext

from fastapi import HTTPException, Request
from pydantic import BaseModel

from mira.dashboard import api as _api
from mira.dashboard.api import (
    _ALLOWED_OVERRIDE_SECTIONS,
    BitbucketRepoRegister,
    ForgejoRepoRegister,
    GitLabRepoRegister,
    GlobalSettingsResponse,
    GlobalSettingsUpdate,
    ModelOption,
    ModelsResponse,
    ModelsUpdate,
    PendingUninstallModel,
    SetupRequest,
    WebhookCreate,
    WebhookUpdate,
    _humanize_pydantic_message,
    _require_admin,
    _run_initial_indexing,
    _webhook_public,
    logger,
    router,
)
from mira.index.store import IndexingSuperseded, IndexStore


async def _sync_platform_repos(
    platform: str, env_token: str, auth_class, backfill_fn, default_base_url: str, env_api_url: str
) -> dict:
    token = os.environ.get(env_token, "")
    if not token:
        raise HTTPException(status_code=400, detail=f"{env_token} is not configured")
    base_url = os.environ.get(env_api_url, default_base_url)
    count = await backfill_fn(auth_class(token, base_url))
    return {"registered": count}


async def _register_and_index_repo(platform: str, env_token: str, body: BaseModel) -> dict:
    token = os.environ.get(env_token, "")
    if not token:
        raise HTTPException(status_code=400, detail=f"{env_token} is not configured")
    owner, _, repo = body.project.strip("/").rpartition("/")
    if not owner or not repo:
        raise HTTPException(status_code=400, detail="project must be 'owner/repo'")

    _api._app_db.register_repo(owner, repo, platform=platform)

    async def _index() -> None:
        from mira.index.indexer import IndexingRecoveryPending, index_repo
        from mira.platforms.fetch import EmptyRepoError, make_fetcher

        store = None
        run = None
        try:
            store = IndexStore.open(owner, repo, platform=platform, allow_fallback=False)
            run = store.claim_index_run()
            with store.index_write(run):
                _api._app_db.set_repo_status(owner, repo, "indexing", platform=platform)
            await index_repo(
                owner=owner,
                repo=repo,
                store=store,
                fetcher=make_fetcher(platform, token),
                run=run,
                platform=platform,
            )
            with store.index_write(run):
                _api._app_db.set_repo_status(
                    owner,
                    repo,
                    "ready",
                    files_indexed=len(store.all_paths()),
                    bump_last_indexed=True,
                    platform=platform,
                )
        except IndexingSuperseded:
            logger.info("Indexing superseded for %s/%s", owner, repo)
        except Exception as exc:
            try:
                with store.index_write(run) if store is not None and run else nullcontext():
                    if isinstance(exc, IndexingRecoveryPending):
                        status = "indexing"
                    else:
                        status = "empty" if isinstance(exc, EmptyRepoError) else "failed"
                    _api._app_db.set_repo_status(
                        owner, repo, status, error=str(exc), platform=platform
                    )
                    if status == "failed":
                        logger.exception(
                            "%s indexing failed for %s/%s", platform.title(), owner, repo
                        )
            except IndexingSuperseded:
                logger.info("Indexing superseded for %s/%s", owner, repo)
        finally:
            if store is not None:
                store.close()

    asyncio.create_task(_index())
    return {"status": "indexing", "owner": owner, "repo": repo, "platform": platform}


@router.post("/api/gitlab/sync")
async def sync_gitlab_projects(request: Request) -> dict:
    """Discover every GitLab project the configured token can access and
    register them (status pending), so they appear ready-to-index without
    waiting for a webhook. Idempotent."""
    _require_admin(request)
    from mira.platforms.gitlab.auth import GitLabTokenAuth
    from mira.platforms.gitlab.webhook import backfill_gitlab_projects

    return await _sync_platform_repos(
        "gitlab",
        "MIRA_GITLAB_TOKEN",
        GitLabTokenAuth,
        backfill_gitlab_projects,
        "https://gitlab.com/api/v4",
        "MIRA_GITLAB_API_URL",
    )


@router.post("/api/gitlab/repos")
async def register_gitlab_repo(body: GitLabRepoRegister, request: Request) -> dict:
    """Register a GitLab project and index it in the background.

    GitLab has no installation webhook, so repos are added explicitly. The
    access token comes from MIRA_GITLAB_TOKEN; add a project webhook pointing
    at ``/gitlab/webhook`` to get auto-review on new MRs.
    """
    _require_admin(request)
    return await _register_and_index_repo("gitlab", "MIRA_GITLAB_TOKEN", body)


@router.post("/api/forgejo/sync")
async def sync_forgejo_repos(request: Request) -> dict:
    """Discover every Forgejo repo the configured token can access and
    register them (status pending), so they appear ready-to-index without
    waiting for a webhook. Idempotent."""
    _require_admin(request)
    from mira.platforms.forgejo.auth import ForgejoTokenAuth
    from mira.platforms.forgejo.webhook import backfill_forgejo_repos

    return await _sync_platform_repos(
        "forgejo",
        "MIRA_FORGEJO_TOKEN",
        ForgejoTokenAuth,
        backfill_forgejo_repos,
        "https://codeberg.org/api/v1",
        "MIRA_FORGEJO_API_URL",
    )


@router.post("/api/forgejo/repos")
async def register_forgejo_repo(body: ForgejoRepoRegister, request: Request) -> dict:
    """Register a Forgejo repo and index it in the background.

    Forgejo has no installation webhook, so repos are added explicitly. The
    access token comes from MIRA_FORGEJO_TOKEN; add a repo webhook pointing
    at ``/forgejo/webhook`` to get auto-review on new PRs.
    """
    _require_admin(request)
    return await _register_and_index_repo("forgejo", "MIRA_FORGEJO_TOKEN", body)


@router.post("/api/bitbucket/sync")
async def sync_bitbucket_repos(request: Request) -> dict:
    """Discover every Bitbucket repo the configured credential can access (all
    of ``MIRA_BITBUCKET_WORKSPACE`` when set) and register them (status
    pending), so they appear ready-to-index without waiting for a webhook.
    Idempotent."""
    _require_admin(request)
    from mira.platforms.bitbucket.auth import BitbucketTokenAuth
    from mira.platforms.bitbucket.webhook import backfill_bitbucket_repos

    return await _sync_platform_repos(
        "bitbucket",
        "MIRA_BITBUCKET_TOKEN",
        BitbucketTokenAuth,
        backfill_bitbucket_repos,
        "https://api.bitbucket.org/2.0",
        "MIRA_BITBUCKET_API_URL",
    )


@router.post("/api/bitbucket/repos")
async def register_bitbucket_repo(body: BitbucketRepoRegister, request: Request) -> dict:
    """Register a Bitbucket repo and index it in the background.

    The credential comes from MIRA_BITBUCKET_TOKEN; add a repository (or
    workspace) webhook pointing at ``/bitbucket/webhook`` to get auto-review
    on new PRs.
    """
    _require_admin(request)
    return await _register_and_index_repo("bitbucket", "MIRA_BITBUCKET_TOKEN", body)


@router.get("/api/settings/models", response_model=ModelsResponse)
async def get_models() -> ModelsResponse:
    from mira.config import load_config
    from mira.dashboard.model_catalog import active_backend, build_options, fetch_catalog
    from mira.dashboard.models_config import (
        API_STYLES,
        THINKING_MODES,
        get_indexing_model,
        get_review_model,
        get_review_thinking_mode,
        get_security_model,
        resolve_api_style,
        resolve_indexing_temperature,
    )

    config = load_config()
    indexing_temperature, temperature_source = resolve_indexing_temperature(
        config.llm, _api._app_db.get_setting("indexing_temperature")
    )
    db_indexing = _api._app_db.get_setting("indexing_model")
    db_review = _api._app_db.get_setting("review_model")
    db_security = _api._app_db.get_setting("security_model")
    indexing = get_indexing_model(config.llm, db_indexing)
    review = get_review_model(config.llm, db_review)
    security = get_security_model(config.llm, db_security, db_review)
    thinking = get_review_thinking_mode(
        config.llm, _api._app_db.get_setting("review_thinking_mode")
    )
    api_style = resolve_api_style(config.llm, _api._app_db.get_setting("api_style"))

    backend = active_backend(config.llm)
    catalog = await fetch_catalog(config.llm)

    return ModelsResponse(
        indexing_model=indexing,
        indexing_temperature=indexing_temperature,
        indexing_temperature_source=temperature_source,
        config_indexing_temperature=config.llm.indexing_temperature,
        review_model=review,
        security_model=security,
        backend=backend,
        indexing_source="dashboard" if db_indexing else "config",
        review_source="dashboard" if db_review else "config",
        security_source="dashboard" if db_security else "config",
        config_indexing_model=get_indexing_model(config.llm),
        config_review_model=get_review_model(config.llm),
        config_security_model=get_security_model(config.llm),
        indexing_options=[ModelOption(**m) for m in build_options(backend, catalog, "indexing")],
        review_options=[ModelOption(**m) for m in build_options(backend, catalog, "review")],
        security_options=[ModelOption(**m) for m in build_options(backend, catalog, "review")],
        review_thinking_mode=thinking or "off",
        thinking_options=[ModelOption(**m) for m in THINKING_MODES],
        api_style=api_style,
        api_style_options=[ModelOption(**m) for m in API_STYLES],
    )


@router.get("/api/admin/settings", response_model=GlobalSettingsResponse)
def get_global_settings(request: Request) -> GlobalSettingsResponse:
    """Return the admin override blob + the effective config."""
    user = getattr(request.state, "user", None)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")

    from mira.config import load_config

    overrides = _api._app_db.get_global_review_overrides()
    effective = load_config().model_dump()
    return GlobalSettingsResponse(overrides=overrides, effective=effective)


@router.put("/api/admin/settings")
def set_global_settings(body: GlobalSettingsUpdate, request: Request) -> dict:
    """Replace the admin override blob. Pass `{"overrides": {}}` to clear."""
    user = getattr(request.state, "user", None)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")

    bad = set(body.overrides.keys()) - _ALLOWED_OVERRIDE_SECTIONS
    if bad:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Override sections not allowed: {sorted(bad)}. "
                f"Permitted: {sorted(_ALLOWED_OVERRIDE_SECTIONS)}."
            ),
        )

    # Validate before persisting so a typo or wrong type fails the PUT
    # rather than the next PR review. Return a structured error so the
    # UI can render it inline under the offending input rather than as a
    # raw banner.
    from pydantic import ValidationError

    from mira.config import MiraConfig, _deep_merge, _global_defaults

    merged = _deep_merge(_global_defaults, body.overrides)
    try:
        MiraConfig.model_validate(merged)
    except ValidationError as exc:
        first = exc.errors()[0]
        raise HTTPException(
            status_code=400,
            detail={
                "field": ".".join(str(p) for p in first.get("loc", ())),
                "message": _humanize_pydantic_message(first),
            },
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail={"message": f"Invalid overrides: {exc}"}
        ) from exc

    _api._app_db.set_global_review_overrides(body.overrides)
    return {"ok": True}


@router.put("/api/settings/models")
def set_models(body: ModelsUpdate, request: Request) -> dict:
    _require_admin(request)
    from mira.dashboard.models_config import API_STYLE_VALUES, THINKING_MODE_VALUES

    if body.review_thinking_mode not in THINKING_MODE_VALUES:
        raise HTTPException(
            status_code=400,
            detail=f"{body.review_thinking_mode!r} is not a valid thinking mode.",
        )
    if body.api_style not in API_STYLE_VALUES:
        raise HTTPException(
            status_code=400,
            detail=f"{body.api_style!r} is not a valid API style.",
        )
    # "" clears the override so mira.yaml is authoritative again. Any other id
    # is stored as-is — the dashboard accepts the same free-form model ids as
    # mira.yaml (the dropdown still guides toward registry models), and the
    # registry falls back gracefully for pricing/limits of unknown ids.
    _api._app_db.set_setting("indexing_model", body.indexing_model.strip())
    _api._app_db.set_setting("review_model", body.review_model.strip())
    _api._app_db.set_setting("security_model", body.security_model.strip())
    # Older clients omit this field; null explicitly clears the override.
    if "indexing_temperature" in body.model_fields_set:
        _api._app_db.set_setting(
            "indexing_temperature",
            "" if body.indexing_temperature is None else json.dumps(body.indexing_temperature),
        )
    # Stored as chosen, "off" included: the form shows the resolved mode, so
    # whatever comes back is the admin's decision and must win over the
    # config default ("medium"). "" (not None — the column is NOT NULL) clears
    # the override so the config fallback chain applies again.
    _api._app_db.set_setting("review_thinking_mode", body.review_thinking_mode or "")

    # Clear "chat" (default) to "" so a stored value never shadows mira.yaml config overrides.
    if body.api_style and body.api_style != "chat":
        _api._app_db.set_setting("api_style", body.api_style)
    else:
        _api._app_db.set_setting("api_style", "")

    _api._app_db.mark_setup_complete()
    return {"ok": True}


class T3CodeSettingsUpdate(BaseModel):
    """Runtime-safe T3 Code dashboard overrides (never exposes or edits auth/endpoints)."""

    routing: dict[str, str] | None = None
    fallback_enabled: bool | None = None
    fallback_targets: list[str] | None = None
    fallback_on_usage_limit: bool | None = None
    fallback_on_error: bool | None = None
    max_concurrent_threads: int | None = None
    profile: str | None = None


@router.get("/api/settings/t3code/status")
async def get_t3code_status(
    request: Request,
    refresh: bool = False,
    search: str | None = None,
) -> dict:
    """Inspect live T3 Code connection, discovered providers/models, routing, and sessions."""
    _require_admin(request)
    from mira.config import load_config
    from mira.core.review_status import tracker as review_tracker
    from mira.dashboard.model_catalog import _cache as catalog_cache
    from mira.dashboard.models_config import _load_t3_dashboard_overrides
    from mira.llm.t3code.models import (
        T3_ROUTING_STAGES,
        format_t3code_model_spec,
    )
    from mira.llm.t3code.profiles import available_profiles
    from mira.llm.t3code.provider import (
        T3CodeProvider,
        active_thread_count,
        clear_discovery_cache,
    )

    config = load_config()
    enabled = config.llm.provider in {"t3code", "t3-code", "t3_code"}
    effective_llm, db_routing = _load_t3_dashboard_overrides(config.llm, use_dashboard=True)
    t3 = effective_llm.t3code

    connected = False
    environment_id: str | None = t3.environment_id
    runtime_ceiling: str | None = None
    interaction_ceiling: str | None = None
    error_msg: str | None = None
    providers_out: list[dict] = []

    if enabled:
        if refresh:
            clear_discovery_cache(clear_cooldowns=False)
            catalog_cache.clear()
        provider = T3CodeProvider(effective_llm)
        try:
            snap = await asyncio.wait_for(
                provider.discover_capabilities(
                    force_refresh=refresh,
                    search=search.strip() if search and search.strip() else None,
                ),
                timeout=15.0,
            )
            connected = True
            runtime_ceiling = snap.runtime_mode
            interaction_ceiling = snap.interaction_mode
            for prov in snap.providers:
                providers_out.append(
                    {
                        "id": prov.provider_instance_id,
                        "driver": prov.driver_kind,
                        "display_name": prov.display_name,
                        "available": prov.available,
                        "constraints": list(prov.constraints),
                        "runtime_modes": list(prov.supported_runtime_modes()),
                        "omitted_models": prov.omitted_models,
                        "models": [
                            {
                                "id": m.id,
                                "spec": format_t3code_model_spec(prov.provider_instance_id, m.id),
                                "label": f"{prov.display_name} · {m.display_label}",
                                "model_label": m.display_label,
                                "options": [
                                    {"id": o.id, "values": list(o.values), "default": o.default}
                                    for o in m.options
                                ],
                            }
                            for m in prov.models
                        ],
                    }
                )
        except Exception as exc:
            error_msg = getattr(exc, "safe_message", None) or str(exc)

    from mira.llm.t3code.models import T3CodeTargetRoute

    routing_out: dict[str, str] = {}
    config_routing_out: dict[str, str] = {}
    for stage in T3_ROUTING_STAGES:
        cfg_spec = t3.routing[stage].to_model_spec() or "" if stage in t3.routing else ""
        config_routing_out[stage] = cfg_spec
        db_val = db_routing.get(stage)
        if isinstance(db_val, str) and db_val.strip():
            routing_out[stage] = db_val.strip()
        elif isinstance(db_val, dict):
            try:
                routing_out[stage] = T3CodeTargetRoute.model_validate(db_val).to_model_spec() or ""
            except Exception:
                routing_out[stage] = ""
        else:
            routing_out[stage] = cfg_spec

    profiles_out = {
        name: {"description": prof.description, "security_only": prof.security_only}
        for name, prof in available_profiles(config.review.profiles).items()
    }

    recent_reviews = [
        {
            "repo": job.repo,
            "pr_number": job.pr_number,
            "pr_title": job.pr_title,
            "pr_url": job.pr_url,
            "status": job.status,
            "t3_sessions": job.t3_sessions,
        }
        for job in review_tracker.get_all()
        if job.t3_sessions or job.status == "reviewing"
    ]

    return {
        "enabled": enabled,
        "connected": connected,
        "endpoint": t3.endpoint,
        "environment_id": environment_id,
        "runtime_mode": t3.runtime_mode,
        "interaction_mode": t3.interaction_mode,
        "runtime_mode_ceiling": runtime_ceiling,
        "interaction_mode_ceiling": interaction_ceiling,
        "workspace_mode": t3.workspace_mode,
        "active_threads": active_thread_count(t3.endpoint),
        "max_concurrent_threads": t3.max_concurrent_threads,
        "error": error_msg,
        "providers": providers_out,
        "routing": routing_out,
        "config_routing": config_routing_out,
        "fallback": {
            "enabled": t3.fallback.enabled,
            "targets": list(t3.fallback.targets),
            "on_usage_limit": t3.fallback.on_usage_limit,
            "on_error": t3.fallback.on_error,
        },
        "profile": config.review.profile or "",
        "profiles": profiles_out,
        "recent_reviews": recent_reviews,
    }


@router.put("/api/settings/t3code")
def set_t3code_settings(body: T3CodeSettingsUpdate, request: Request) -> dict:
    """Persist runtime-safe T3 Code routing, profile, fallback, and concurrency overrides."""
    _require_admin(request)
    from mira.config import load_config
    from mira.dashboard.models_config import _load_t3_dashboard_overrides
    from mira.llm.t3code.models import T3_ROUTING_STAGES, T3CodeFallbackConfig
    from mira.llm.t3code.profiles import available_profiles

    config = load_config()
    effective_llm, _existing_db_routing = _load_t3_dashboard_overrides(
        config.llm, use_dashboard=True
    )

    # Validate every field before any DB write so a 400 leaves settings untouched.
    if body.routing is not None:
        unknown = [k for k in body.routing if k not in T3_ROUTING_STAGES]
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown routing stage(s): {', '.join(sorted(unknown))}",
            )
    if body.max_concurrent_threads is not None and not (1 <= body.max_concurrent_threads <= 20):
        raise HTTPException(
            status_code=400,
            detail="max_concurrent_threads must be between 1 and 20",
        )
    cleaned_profile = body.profile.strip().lower() if body.profile is not None else ""
    if cleaned_profile and cleaned_profile not in available_profiles(config.review.profiles):
        raise HTTPException(
            status_code=400,
            detail=f"Unknown review profile {cleaned_profile!r}",
        )

    if body.routing is not None:
        # Only persist entries that differ from YAML config defaults so saving
        # unrelated settings never freezes YAML routes (and strips their options).
        cleaned: dict[str, str] = {}
        for k, v in body.routing.items():
            val = v.strip()
            if not val:
                continue
            cfg_route = config.llm.t3code.routing.get(k)
            cfg_spec = cfg_route.to_model_spec() if cfg_route else ""
            if val != cfg_spec:
                cleaned[k] = val
        _api._app_db.set_setting("t3code_routing", json.dumps(cleaned) if cleaned else "")

    if (
        body.fallback_enabled is not None
        or body.fallback_targets is not None
        or body.fallback_on_usage_limit is not None
        or body.fallback_on_error is not None
    ):
        cur_fb = effective_llm.t3code.fallback
        fb = T3CodeFallbackConfig(
            enabled=(
                body.fallback_enabled if body.fallback_enabled is not None else cur_fb.enabled
            ),
            targets=(
                [t.strip() for t in body.fallback_targets if t.strip()]
                if body.fallback_targets is not None
                else list(cur_fb.targets)
            ),
            on_usage_limit=(
                body.fallback_on_usage_limit
                if body.fallback_on_usage_limit is not None
                else cur_fb.on_usage_limit
            ),
            on_error=(
                body.fallback_on_error if body.fallback_on_error is not None else cur_fb.on_error
            ),
        )
        _api._app_db.set_setting("t3code_fallback", fb.model_dump_json())

    if body.max_concurrent_threads is not None:
        _api._app_db.set_setting("t3code_max_concurrent_threads", str(body.max_concurrent_threads))

    if body.profile is not None:
        overrides = _api._app_db.get_global_review_overrides()
        review_overrides = dict(overrides.get("review") or {})
        if cleaned_profile:
            review_overrides["profile"] = cleaned_profile
        else:
            review_overrides.pop("profile", None)
        if review_overrides:
            overrides["review"] = review_overrides
        else:
            overrides.pop("review", None)
        _api._app_db.set_global_review_overrides(overrides)

    return {"ok": True}


@router.get("/api/admin/webhooks")
def list_webhooks(request: Request) -> dict:
    _require_admin(request)
    from mira.outbound_webhooks import AVAILABLE_EVENTS

    webhooks = [_webhook_public(w) for w in _api._app_db.get_webhooks()]
    return {"webhooks": webhooks, "available_events": AVAILABLE_EVENTS}


@router.get("/api/admin/webhooks/{webhook_id}")
def get_webhook(webhook_id: str, request: Request) -> dict:
    """Full webhook incl. the unmasked URL — for the edit form (admin only).

    The list endpoint masks URLs to avoid leaking secrets at a glance, but
    editing a webhook needs the real value populated in the form.
    """
    _require_admin(request)
    from mira.outbound_webhooks import detect_format

    w = next((x for x in _api._app_db.get_webhooks() if x.get("id") == webhook_id), None)
    if w is None:
        raise HTTPException(status_code=404, detail="Webhook not found")
    return {
        "id": w.get("id", ""),
        "name": w.get("name", ""),
        "url": w.get("url", ""),
        "events": w.get("events", []),
        "enabled": w.get("enabled", True),
        "format": detect_format(w.get("url", "")),
    }


@router.post("/api/admin/webhooks")
def create_webhook(body: WebhookCreate, request: Request) -> dict:
    _require_admin(request)
    import uuid

    from pydantic import ValidationError

    from mira.outbound_webhooks import WebhookConfig

    try:
        cfg = WebhookConfig(
            id=uuid.uuid4().hex,
            name=body.name,
            url=body.url,
            events=body.events,
            enabled=body.enabled,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc.errors()[0].get("msg"))) from exc

    webhooks = _api._app_db.get_webhooks()
    webhooks.append(cfg.model_dump())
    _api._app_db.set_webhooks(webhooks)
    return _webhook_public(cfg.model_dump())


@router.put("/api/admin/webhooks/{webhook_id}")
def update_webhook(webhook_id: str, body: WebhookUpdate, request: Request) -> dict:
    _require_admin(request)
    from pydantic import ValidationError

    from mira.outbound_webhooks import WebhookConfig

    webhooks = _api._app_db.get_webhooks()
    existing = next((w for w in webhooks if w.get("id") == webhook_id), None)
    if existing is None:
        raise HTTPException(status_code=404, detail="Webhook not found")

    merged = dict(existing)
    if body.name is not None:
        merged["name"] = body.name
    if body.url:  # blank → keep stored URL
        merged["url"] = body.url
    if body.events is not None:
        merged["events"] = body.events
    if body.enabled is not None:
        merged["enabled"] = body.enabled

    try:
        cfg = WebhookConfig(**merged)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc.errors()[0].get("msg"))) from exc

    webhooks = [cfg.model_dump() if w.get("id") == webhook_id else w for w in webhooks]
    _api._app_db.set_webhooks(webhooks)
    return _webhook_public(cfg.model_dump())


@router.delete("/api/admin/webhooks/{webhook_id}")
def delete_webhook(webhook_id: str, request: Request) -> dict:
    _require_admin(request)
    webhooks = _api._app_db.get_webhooks()
    remaining = [w for w in webhooks if w.get("id") != webhook_id]
    if len(remaining) == len(webhooks):
        raise HTTPException(status_code=404, detail="Webhook not found")
    _api._app_db.set_webhooks(remaining)
    return {"ok": True}


@router.post("/api/admin/webhooks/{webhook_id}/test")
async def test_webhook(webhook_id: str, request: Request) -> dict:
    _require_admin(request)
    from mira.outbound_webhooks import REVIEW_COMPLETED, deliver_one, sample_data

    webhook = next((w for w in _api._app_db.get_webhooks() if w.get("id") == webhook_id), None)
    if webhook is None:
        raise HTTPException(status_code=404, detail="Webhook not found")

    ok, detail = await deliver_one(webhook, REVIEW_COMPLETED, sample_data(REVIEW_COMPLETED))
    return {"ok": ok, "detail": detail}


@router.get("/api/uninstalls/pending", response_model=list[PendingUninstallModel])
def list_pending_uninstalls() -> list[PendingUninstallModel]:
    return [
        PendingUninstallModel(installation_id=iid, owner=owner)
        for iid, owner in _api._app_db.list_pending_uninstalls()
    ]


@router.post("/api/uninstalls/{installation_id}/keep")
def keep_uninstall_data(installation_id: int, request: Request) -> dict:
    """User chose to keep data after uninstall — just dismiss the popup."""
    _require_admin(request)
    _api._app_db.remove_pending_uninstall(installation_id)
    return {"ok": True}


@router.post("/api/uninstalls/{installation_id}/delete")
def delete_uninstall_data(installation_id: int, request: Request) -> dict:
    """User chose to delete all data for this installation."""
    _require_admin(request)
    removed = _api._app_db.delete_repos_by_installation(installation_id)
    _api._app_db.remove_pending_uninstall(installation_id)
    return {"ok": True, "removed": removed}


@router.get("/api/setup/status")
async def get_setup_status() -> dict:
    """Check if initial setup has been completed. Auto-syncs repos from GitHub if none registered."""
    repo_count = len(_api._app_db.list_repos())

    # If no repos registered, try to sync from GitHub App
    if repo_count == 0:
        try:
            app_id = os.environ.get("MIRA_GITHUB_APP_ID", "")
            private_key = os.environ.get("MIRA_GITHUB_PRIVATE_KEY", "")
            if app_id and private_key:
                import asyncio as _asyncio

                from mira.platforms.github.auth import GitHubAppAuth
                from mira.platforms.github.webhook import _count_files_for_repos

                auth = GitHubAppAuth(app_id=app_id, private_key=private_key)
                installations = await auth.list_installations()
                for inst in installations:
                    inst_id = int(str(inst.get("id", "0")))
                    if not inst_id:
                        continue
                    repos_list = await auth.list_installation_repos(inst_id)
                    for r in repos_list:
                        full_name = str(r.get("full_name", ""))
                        if "/" in full_name:
                            owner, repo = full_name.split("/", 1)
                            _api._app_db.register_repo(owner, repo, inst_id)
                            _api._app_db.set_repo_visibility(
                                owner, repo, bool(r.get("private", False))
                            )
                            repo_count += 1
                    # Count files in background
                    _asyncio.create_task(_count_files_for_repos(auth, inst_id, repos_list))
                logger.info("Synced %d repos from GitHub App", repo_count)
        except Exception as exc:
            logger.warning("Failed to sync repos from GitHub: %s", exc)

    return {"setup_complete": _api._app_db.setup_complete, "repo_count": repo_count}


@router.post("/api/setup/complete")
async def complete_setup(body: SetupRequest, request: Request) -> dict:
    """Save setup choices and start indexing selected repos."""
    _require_admin(request)
    enabled_count = 0
    for r in body.repos:
        owner, repo = r["owner"], r["repo"]
        platform = r.get("platform", "github")
        enabled = r.get("enabled", True)
        mode = body.index_mode if enabled else "none"
        _api._app_db.set_repo_index_mode(owner, repo, mode, platform=platform)
        if enabled:
            _api._app_db.set_repo_status(owner, repo, "indexing", platform=platform)
            enabled_count += 1

    _api._app_db.mark_setup_complete()

    # Only fire the background indexer if this request actually enabled repos.
    # Otherwise (Skip for now / all-disabled), don't start anything — the
    # indexer reads ALL repos from the DB and would race with sibling requests
    # that haven't yet set their repos to mode='none'.
    if enabled_count > 0:
        import asyncio

        asyncio.create_task(_run_initial_indexing(body.index_mode))

    return {"status": "indexing" if enabled_count else "skipped", "repos": enabled_count}
