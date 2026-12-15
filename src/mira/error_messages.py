"""Centralized LLM error message catalog.

Each error has two templates:
- ``full``: the detailed message used at raise time (includes model names, underlying errors)
- ``safe``: the sanitized message shown to users (no model names, no internal errors)

New LLM error types MUST add both templates here. The ``safe`` template is what
appears in PR comments; the full traceback stays in server logs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ErrorMessage:
    """A pair of full and safe error message templates."""

    full: str
    safe: str


# Maps error code → (full_template, safe_template)
# Templates use {placeholder} syntax for .format() — not f-strings — so they
# can be reused at both raise and display sites without evaluation.
LLM_ERROR_MESSAGES: dict[str, ErrorMessage] = {
    "no_api_key": ErrorMessage(
        full=(
            "No API key found. Set {api_key_env} (or OPENROUTER_API_KEY / "
            'OPENAI_API_KEY) in the environment, or set llm.api_key_env: "" in '
            "your config for a local endpoint that needs no auth."
        ),
        safe="No API key found",
    ),
    "api_error": ErrorMessage(
        full="LLM API error {status}: {body}",
        safe="LLM API error {status}",
    ),
    "no_tool_call": ErrorMessage(
        full="Model returned neither tool call nor content ({detail})",
        safe="Model returned neither tool call nor content",
    ),
    "empty_response": ErrorMessage(
        full="Model returned no usable completion text ({detail})",
        safe="Model returned no usable completion text",
    ),
    "completion_blocked": ErrorMessage(
        full="Model output was refused or filtered ({protocol})",
        safe="Model output was refused or filtered",
    ),
    "structured_output": ErrorMessage(
        full=(
            "Model {model} returned prose instead of a `{tool}` call (response excerpt: {excerpt})"
        ),
        safe="Model returned prose instead of the required structured tool call",
    ),
    "no_tools": ErrorMessage(
        full="tools list must not be empty",
        safe="tools list must not be empty",
    ),
    "completion_failed": ErrorMessage(
        full="LLM completion failed with {model}: {error}",
        safe="LLM completion failed",
    ),
    "agentic_failed": ErrorMessage(
        full="LLM agentic call failed with {model}: {error}",
        safe="LLM agentic call failed",
    ),
    "tool_call_failed": ErrorMessage(
        full="LLM tool-call failed with {model}: {error}",
        safe="LLM tool-call failed",
    ),
    "both_models_failed": ErrorMessage(
        full="Both primary ({primary_model}) and fallback ({fallback_model}) models failed: {error}",
        safe="Both primary and fallback models failed",
    ),
    # Bedrock-specific errors
    "bedrock_no_boto3": ErrorMessage(
        full="boto3 is required for the Bedrock provider. Install with: pip install mira-reviewer[bedrock]",
        safe="boto3 is required for the Bedrock provider",
    ),
    "bedrock_access_denied": ErrorMessage(
        full="Bedrock access denied for model {model}. Ensure your IAM role/user has bedrock:InvokeModel permission and the model is enabled in your account.",
        safe="Bedrock access denied",
    ),
    "bedrock_model_not_found": ErrorMessage(
        full="Bedrock model not found: {model}. Check the model ID and ensure it's available in your region.",
        safe="Bedrock model not found",
    ),
    "bedrock_validation_error": ErrorMessage(
        full="Bedrock validation error for {model}: {error}",
        safe="Bedrock validation error",
    ),
    "bedrock_api_error": ErrorMessage(
        full="Bedrock API error for {model}: {error}",
        safe="Bedrock API error",
    ),
    "bedrock_call_failed": ErrorMessage(
        full="Bedrock call failed with {model}: {error}",
        safe="Bedrock call failed",
    ),
    "bedrock_no_tool_call": ErrorMessage(
        full="Bedrock model returned neither tool call nor content",
        safe="Bedrock model returned neither tool call nor content",
    ),
    # Codex CLI provider errors
    "codex_auth_file_missing": ErrorMessage(
        full="Codex auth file not found: {path}",
        safe="Codex auth file not found",
    ),
    "codex_command_not_found": ErrorMessage(
        full="Codex CLI command not found: {command!r}. Install @openai/codex or set llm.codex_command.",
        safe="Codex CLI command not found — install @openai/codex or set llm.codex_command",
    ),
    "codex_timeout": ErrorMessage(
        full="Codex CLI timed out after {seconds}s",
        safe="Codex CLI timed out",
    ),
    "codex_exit_failed": ErrorMessage(
        full="Codex CLI failed with exit {exit_code}: {detail}",
        safe="Codex CLI failed",
    ),
    "codex_empty_response": ErrorMessage(
        full="Codex CLI returned an empty response",
        safe="Codex CLI returned an empty response",
    ),
    "codex_non_object_json": ErrorMessage(
        full="Codex CLI response must be a JSON object, got {type}",
        safe="Codex CLI response must be a JSON object",
    ),
    "codex_malformed_json": ErrorMessage(
        full="Codex CLI returned malformed JSON: {error}: {excerpt}",
        safe="Codex CLI returned malformed JSON",
    ),
    "codex_no_json_object": ErrorMessage(
        full="Codex CLI response did not contain a JSON object: {excerpt}",
        safe="Codex CLI response did not contain a JSON object",
    ),
    # T3 Code MCP provider errors
    "t3code_missing_token": ErrorMessage(
        full=(
            "No T3 Code MCP OAuth token found. Set {token_env} in the environment "
            "or configure llm.t3code.token_file (run `mira t3-auth` to authorize)."
        ),
        safe="T3 Code authentication token is not configured",
    ),
    "t3code_token_file_missing": ErrorMessage(
        full="T3 Code token file not found or empty: {path}",
        safe="T3 Code authentication token file is missing",
    ),
    "t3code_auth_failed": ErrorMessage(
        full="T3 Code MCP authentication failed: {detail}",
        safe="T3 Code authentication failed",
    ),
    "t3code_provider_unavailable": ErrorMessage(
        full="T3 Code provider {provider!r} is unavailable (available: {available})",
        safe="Requested T3 Code provider is unavailable",
    ),
    "t3code_model_unavailable": ErrorMessage(
        full="T3 Code model {model!r} is unavailable on provider {provider!r}",
        safe="Requested T3 Code model is unavailable",
    ),
    "t3code_launch_failed": ErrorMessage(
        full="T3 Code failed to launch thread: {detail}",
        safe="T3 Code failed to launch agent session",
    ),
    "t3code_timeout": ErrorMessage(
        full="T3 Code thread timed out after {seconds}s",
        safe="T3 Code agent session timed out",
    ),
    "t3code_needs_input": ErrorMessage(
        full=(
            "T3 Code thread {thread_id} paused waiting for human approval or input and was aborted"
        ),
        safe="T3 Code agent session required interactive approval and was aborted",
    ),
    "t3code_usage_limit": ErrorMessage(
        full="T3 Code provider {provider}/{model} hit a usage or rate limit: {detail}",
        safe="T3 Code provider reached a usage or rate limit",
    ),
    "t3code_run_failed": ErrorMessage(
        full="T3 Code thread {thread_id} stopped with status {status}: {detail}",
        safe="T3 Code agent session failed",
    ),
    "t3code_mcp_error": ErrorMessage(
        full="T3 Code MCP error: {detail}",
        safe="T3 Code MCP transport error",
    ),
    "t3code_empty_response": ErrorMessage(
        full="T3 Code returned an empty assistant response",
        safe="T3 Code returned an empty response",
    ),
    "t3code_non_object_json": ErrorMessage(
        full="T3 Code response must be a JSON object, got {type}",
        safe="T3 Code response must be a JSON object",
    ),
    "t3code_no_json_object": ErrorMessage(
        full="T3 Code response did not contain a valid JSON object: {excerpt}",
        safe="T3 Code response did not contain a valid JSON object",
    ),
    "t3code_schema_mismatch": ErrorMessage(
        full="T3 Code JSON output failed schema validation: {detail}",
        safe="T3 Code response did not match the required output schema",
    ),
}


def get_error_message(code: str, **kwargs: object) -> tuple[str, str]:
    """Return (full_message, safe_message) for the given error code.

    Raises:
        KeyError: If the error code is not in the catalog.
    """
    entry = LLM_ERROR_MESSAGES[code]
    return entry.full.format(**kwargs), entry.safe.format(**kwargs)
