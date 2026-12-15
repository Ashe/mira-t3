"""T3 Code backend integration for Mira."""

from mira.llm.t3code.client import T3CodeMcpClient, T3CodeMcpError
from mira.llm.t3code.models import (
    T3_MODEL_SPEC_DELIMITER,
    T3_ROUTING_STAGES,
    T3CapabilitiesSnapshot,
    T3CodeConfig,
    T3CodeFallbackConfig,
    T3CodeModelSpec,
    T3CodeTargetRoute,
    T3ModelCapability,
    T3OptionCapability,
    T3ProviderCapability,
    T3ThreadExecutionRecord,
    format_t3code_model_spec,
    normalize_t3_endpoint,
    parse_t3code_model_spec,
)
from mira.llm.t3code.profiles import (
    BUILTIN_REVIEW_PROFILES,
    ReviewProfileConfig,
    apply_review_profile,
    available_profiles,
)
from mira.llm.t3code.provider import (
    T3CodeProvider,
    active_thread_count,
    clear_discovery_cache,
    extract_json_object,
    is_usage_limit_text,
    resolve_t3code_token,
)

__all__ = [
    "BUILTIN_REVIEW_PROFILES",
    "ReviewProfileConfig",
    "T3_MODEL_SPEC_DELIMITER",
    "T3_ROUTING_STAGES",
    "T3CapabilitiesSnapshot",
    "T3CodeConfig",
    "T3CodeFallbackConfig",
    "T3CodeMcpClient",
    "T3CodeMcpError",
    "T3CodeModelSpec",
    "T3CodeProvider",
    "T3CodeTargetRoute",
    "T3ModelCapability",
    "T3OptionCapability",
    "T3ProviderCapability",
    "T3ThreadExecutionRecord",
    "active_thread_count",
    "apply_review_profile",
    "available_profiles",
    "clear_discovery_cache",
    "extract_json_object",
    "format_t3code_model_spec",
    "is_usage_limit_text",
    "normalize_t3_endpoint",
    "parse_t3code_model_spec",
    "resolve_t3code_token",
]
