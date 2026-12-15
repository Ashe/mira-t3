"""Upstream compatibility contract tests for Mira × T3 Code.

These tests fail loudly if either upstream Mira's provider/config/dashboard
abstractions or T3 Code's MCP wire contract drifts in a breaking way.
"""

from __future__ import annotations

import inspect

import pytest
from pydantic import ValidationError

from mira.config import (
    _DEPLOYMENT_ONLY_LLM_KEYS,
    LLMConfig,
    MiraConfig,
    _strip_deployment_only_settings,
)
from mira.core.engine import ReviewEngine
from mira.dashboard.model_catalog import active_backend
from mira.dashboard.models_config import llm_config_for
from mira.error_messages import LLM_ERROR_MESSAGES
from mira.llm import create_llm
from mira.llm.base import LLMProviderProtocol
from mira.llm.t3code.models import T3_MAX_MESSAGE_CHARS, T3CapabilitiesSnapshot, T3CodeConfig
from mira.llm.t3code.provider import T3CodeProvider


class TestMiraUpstreamContract:
    """Detect breaking changes in Mira's internal provider and config contracts."""

    def test_llm_provider_protocol_methods_match_t3code_provider(self) -> None:
        required_methods = (
            "complete",
            "complete_with_tools",
            "complete_agentic",
            "review",
            "walkthrough",
            "count_tokens",
        )
        for name in required_methods:
            assert hasattr(LLMProviderProtocol, name), f"Protocol missing {name}"
            assert hasattr(T3CodeProvider, name), f"T3CodeProvider missing {name}"

        provider = T3CodeProvider(LLMConfig(provider="t3code", model="codex::gpt-6.2-sol"))
        assert isinstance(provider, LLMProviderProtocol)

    def test_create_llm_preserves_existing_providers(self) -> None:
        assert create_llm(LLMConfig(provider="openai")).__class__.__name__ == "LLMProvider"
        assert (
            create_llm(LLMConfig(provider="openai", api_style="responses")).__class__.__name__
            == "ResponsesProvider"
        )
        assert create_llm(LLMConfig(provider="codex-cli")).__class__.__name__ == "CodexCLIProvider"
        assert create_llm(LLMConfig(provider="t3code")).__class__.__name__ == "T3CodeProvider"

    def test_deployment_only_keys_cover_all_t3code_execution_fields(self) -> None:
        for key in (
            "provider",
            "t3code",
            "t3code_options",
            "t3code_purpose",
            "routing",
            "fallback",
        ):
            assert key in _DEPLOYMENT_ONLY_LLM_KEYS, f"Security regression: {key} not protected"

    def test_repo_overlay_cannot_select_review_profile(self) -> None:
        cleaned = _strip_deployment_only_settings(
            {"review": {"profile": "fast", "profiles": {}, "walkthrough": True}}
        )
        assert cleaned["review"] == {"walkthrough": True}

    def test_explicit_nested_fallback_opt_out_beats_flat_alias(self) -> None:
        fallback = {"enabled": True, "targets": ["codex::gpt-5"]}
        cfg = LLMConfig.model_validate(
            {
                "provider": "t3code",
                "fallback": fallback,
                "routing": {"review": {"provider": "codex", "model": "gpt-5"}},
                "t3code": {"fallback": {"enabled": False, "targets": []}},
            }
        )
        assert cfg.t3code.fallback.enabled is False
        # Omitted nested block still takes the flat alias.
        cfg = LLMConfig.model_validate({"provider": "t3code", "fallback": fallback})
        assert cfg.t3code.fallback.enabled is True

    def test_all_t3code_error_codes_registered_in_catalog(self) -> None:
        expected_codes = (
            "t3code_missing_token",
            "t3code_token_file_missing",
            "t3code_auth_failed",
            "t3code_provider_unavailable",
            "t3code_model_unavailable",
            "t3code_launch_failed",
            "t3code_timeout",
            "t3code_needs_input",
            "t3code_usage_limit",
            "t3code_run_failed",
            "t3code_mcp_error",
            "t3code_empty_response",
            "t3code_non_object_json",
            "t3code_no_json_object",
            "t3code_schema_mismatch",
        )
        for code in expected_codes:
            assert code in LLM_ERROR_MESSAGES
            assert LLM_ERROR_MESSAGES[code].safe
            assert LLM_ERROR_MESSAGES[code].full

    def test_review_engine_accepts_stage_llms(self) -> None:
        params = inspect.signature(ReviewEngine.__init__).parameters
        for param in (
            "llm",
            "indexing_llm",
            "security_llm",
            "verification_llm",
            "summary_llm",
            "dependency_llm",
        ):
            assert param in params

    def test_llm_config_for_handles_all_purposes(self) -> None:
        base = LLMConfig(provider="t3code", model="codex::gpt-6.2-sol")
        for purpose in (
            "indexing",
            "review",
            "security",
            "verification",
            "summary",
            "dependency",
            "chat",
        ):
            resolved = llm_config_for(purpose, base, use_dashboard=False)
            assert resolved.provider == "t3code"
            assert resolved.model

    def test_model_catalog_recognizes_t3code_backend(self) -> None:
        assert active_backend(LLMConfig(provider="t3code")) == "t3code"
        assert active_backend(LLMConfig(provider="t3-code")) == "t3code"
        assert active_backend(LLMConfig(provider="openai")) in {"openrouter", "openai-compatible"}


class TestT3CodeMcpWireContract:
    """Detect drift in T3 Code's MCP tool payload shapes and constraints."""

    def test_capabilities_snapshot_decodes_real_t3_shape(self) -> None:
        payload = {
            "parentThreadId": None,
            "runtimeMode": "full-access",
            "interactionMode": "default",
            "providers": [
                {
                    "providerInstanceId": "opencode",
                    "driverKind": "opencode",
                    "displayName": "OpenCode",
                    "models": [
                        {
                            "id": "opencode/big-pickle",
                            "label": "Big Pickle",
                            "options": [
                                {"id": "variant", "values": ["low", "high"], "default": "high"}
                            ],
                        }
                    ],
                    "omittedModels": 4,
                    "runtimeModes": [
                        "approval-required",
                        "auto-accept-edits",
                        "auto",
                        "full-access",
                    ],
                    "canRunChildTask": True,
                    "constraints": [],
                }
            ],
            "features": {"cancellation": True, "threadManagement": True},
        }
        snap = T3CapabilitiesSnapshot.from_payload(payload)
        assert snap.runtime_mode == "full-access"
        prov = snap.find_provider("opencode")
        assert prov is not None
        assert prov.available is True
        assert prov.models[0].reasoning_option() is not None
        assert prov.models[0].reasoning_option().id == "variant"

    def test_prompt_limit_respects_t3_120k_schema_cap(self) -> None:
        cfg = T3CodeConfig()
        assert cfg.max_prompt_chars <= T3_MAX_MESSAGE_CHARS
        with pytest.raises(ValidationError):
            T3CodeConfig(max_prompt_chars=T3_MAX_MESSAGE_CHARS + 1)

    def test_mira_config_defaults_remain_backward_compatible(self) -> None:
        cfg = MiraConfig()
        assert cfg.llm.provider == "openai"
        # On by default, but a no-op until a deployment lists targets.
        assert cfg.llm.t3code.fallback.enabled is True
        assert cfg.llm.t3code.fallback.targets == []
        assert cfg.llm.t3code.interaction_mode == "plan"


def test_cli_flags_win_over_review_profile_defaults() -> None:
    from mira.config import MiraConfig
    from mira.llm.t3code.profiles import apply_profile_with_cli_overrides

    cfg = MiraConfig()
    cfg.review.profile = "deep"
    cfg.review.walkthrough = False
    out = apply_profile_with_cli_overrides(
        cfg, {"review.profile": "deep", "review.walkthrough": False}
    )
    # "deep" turns the walkthrough on; the explicit --no-walkthrough flag must still win.
    assert out.review.walkthrough is False
    assert out.review.profile == "deep"
    plain = apply_profile_with_cli_overrides(cfg, {"review.profile": "deep"})
    assert plain.review.walkthrough is True


def test_llm_base_url_rejects_plain_http_to_public_ip_literals() -> None:
    import pytest
    from pydantic import ValidationError

    from mira.config import LLMConfig

    for url in ("http://[2606:4700:4700::1111]/v1", "http://134744072/v1", "http://0x08080808/v1"):
        with pytest.raises(ValidationError):
            LLMConfig(base_url=url)
    assert LLMConfig(base_url="http://127.0.0.1:8080/v1").base_url
