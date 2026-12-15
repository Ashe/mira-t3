"""Errors that abort indexing at once instead of retrying every batch (fork feature)."""

from __future__ import annotations

# Fatal LLM error codes that should abort repo indexing immediately instead of
# burning retries across remaining batches.
_FATAL_INDEXING_LLM_CODES = frozenset(
    {
        "t3code_usage_limit",
        "t3code_auth_failed",
        "t3code_missing_token",
        "t3code_token_file_missing",
    }
)


def is_fatal_indexing_error(exc: Exception) -> bool:
    from mira.exceptions import LLMError, NonRetriableLLMError

    if isinstance(exc, NonRetriableLLMError):
        return True
    return isinstance(exc, LLMError) and exc.code in _FATAL_INDEXING_LLM_CODES
