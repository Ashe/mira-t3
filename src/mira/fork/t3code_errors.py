"""T3 Code MCP provider error texts as (full, safe) pairs; mira.error_messages wraps them."""

from __future__ import annotations

T3CODE_ERROR_MESSAGES: dict[str, tuple[str, str]] = {
    "t3code_missing_token": (
        (
            "No T3 Code MCP OAuth token found. Set {token_env} in the environment "
            "or configure llm.t3code.token_file (run `mira t3-auth` to authorize)."
        ),
        "T3 Code authentication token is not configured",
    ),
    "t3code_token_file_missing": (
        "T3 Code token file not found or empty: {path}",
        "T3 Code authentication token file is missing",
    ),
    "t3code_auth_failed": (
        "T3 Code MCP authentication failed: {detail}",
        "T3 Code authentication failed",
    ),
    "t3code_provider_unavailable": (
        "T3 Code provider {provider!r} is unavailable (available: {available})",
        "Requested T3 Code provider is unavailable",
    ),
    "t3code_model_unavailable": (
        "T3 Code model {model!r} is unavailable on provider {provider!r}",
        "Requested T3 Code model is unavailable",
    ),
    "t3code_launch_failed": (
        "T3 Code failed to launch thread: {detail}",
        "T3 Code failed to launch agent session",
    ),
    "t3code_timeout": (
        "T3 Code thread timed out after {seconds}s",
        "T3 Code agent session timed out",
    ),
    "t3code_needs_input": (
        ("T3 Code thread {thread_id} paused waiting for human approval or input and was aborted"),
        "T3 Code agent session required interactive approval and was aborted",
    ),
    "t3code_usage_limit": (
        "T3 Code provider {provider}/{model} hit a usage or rate limit: {detail}",
        "T3 Code provider reached a usage or rate limit",
    ),
    "t3code_run_failed": (
        "T3 Code thread {thread_id} stopped with status {status}: {detail}",
        "T3 Code agent session failed",
    ),
    "t3code_mcp_error": (
        "T3 Code MCP error: {detail}",
        "T3 Code MCP transport error",
    ),
    "t3code_empty_response": (
        "T3 Code returned an empty assistant response",
        "T3 Code returned an empty response",
    ),
    "t3code_non_object_json": (
        "T3 Code response must be a JSON object, got {type}",
        "T3 Code response must be a JSON object",
    ),
    "t3code_no_json_object": (
        "T3 Code response did not contain a valid JSON object: {excerpt}",
        "T3 Code response did not contain a valid JSON object",
    ),
    "t3code_schema_mismatch": (
        "T3 Code JSON output failed schema validation: {detail}",
        "T3 Code response did not match the required output schema",
    ),
}
