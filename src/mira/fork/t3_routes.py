"""T3 Code per-stage route lookup for model resolution (fork feature).

`mira.dashboard.models_config.llm_config_for` calls these to layer dashboard and
mira.yaml stage routes over upstream's model settings.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from mira.config import LLMConfig

logger = logging.getLogger(__name__)

_T3_PROVIDER_ALIASES = frozenset({"t3code", "t3-code", "t3_code"})


def _is_t3_provider(base: LLMConfig) -> bool:
    return (base.provider or "").strip().lower() in _T3_PROVIDER_ALIASES


def _load_t3_dashboard_overrides(
    base: LLMConfig,
    *,
    use_dashboard: bool,
) -> tuple[LLMConfig, dict[str, Any]]:
    """Apply safe dashboard-stored T3 overrides (routing, opt-in fallback, concurrency).

    Security boundary: endpoint, token_env, token_file, runtime_mode,
    interaction_mode, workspace_mode, and project_id are never read from the DB.
    """
    if not use_dashboard or not _is_t3_provider(base):
        return base, {}
    try:
        from mira.dashboard.api import _app_db
    except Exception:
        return base, {}
    if _app_db is None:
        return base, {}

    t3 = base.t3code
    t3_updates: dict[str, Any] = {}
    db_routing: dict[str, Any] = {}

    raw_routing = _app_db.get_setting("t3code_routing")
    if raw_routing:
        try:
            parsed = json.loads(raw_routing)
            if isinstance(parsed, dict):
                db_routing = parsed
        except Exception:
            logger.warning("Invalid saved t3code_routing setting; ignoring.")

    raw_fallback = _app_db.get_setting("t3code_fallback")
    if raw_fallback:
        try:
            from mira.llm.t3code.models import T3CodeFallbackConfig

            parsed_fb = json.loads(raw_fallback)
            if isinstance(parsed_fb, dict):
                t3_updates["fallback"] = T3CodeFallbackConfig.model_validate(parsed_fb)
        except Exception:
            logger.warning("Invalid saved t3code_fallback setting; ignoring.")

    raw_conc = _app_db.get_setting("t3code_max_concurrent_threads")
    if raw_conc:
        try:
            conc = int(raw_conc)
            if 1 <= conc <= 20:
                t3_updates["max_concurrent_threads"] = conc
        except Exception:
            logger.warning("Invalid saved t3code_max_concurrent_threads setting; ignoring.")

    if t3_updates:
        base = base.model_copy(update={"t3code": t3.model_copy(update=t3_updates)})
    return base, db_routing


def _resolve_db_t3_route(
    purpose: str,
    db_routing: dict[str, Any],
) -> tuple[str | None, str | None, dict[str, str | bool]]:
    """Return `(model_spec, reasoning_effort, options)` from dashboard DB routing."""
    entry = db_routing.get(purpose)
    if isinstance(entry, str) and entry.strip():
        return entry.strip(), None, {}
    if isinstance(entry, dict):
        from mira.llm.t3code.models import T3CodeTargetRoute

        try:
            route = T3CodeTargetRoute.model_validate(entry)
            return route.to_model_spec(), route.reasoning_effort, dict(route.options)
        except Exception:
            pass
    return None, None, {}


def _resolve_cfg_t3_route(
    purpose: str,
    base: LLMConfig,
) -> tuple[str | None, str | None, dict[str, str | bool]]:
    """Return `(model_spec, reasoning_effort, options)` from mira.yaml routing."""
    cfg_route = base.t3code.routing.get(purpose)
    if cfg_route is not None:
        return cfg_route.to_model_spec(), cfg_route.reasoning_effort, dict(cfg_route.options)
    return None, None, {}


def _cfg_t3_route_spec(config: LLMConfig, purpose: str) -> str | None:
    if not _is_t3_provider(config):
        return None
    route = config.t3code.routing.get(purpose)
    return route.to_model_spec() if route is not None else None
