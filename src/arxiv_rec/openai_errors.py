"""Safe, actionable messages for OpenAI failures shown in the local UI."""

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    OpenAIError,
    RateLimitError,
)

_QUOTA_ERROR_CODES = frozenset({"insufficient_quota", "credit_balance_exhausted"})


def openai_error_message(operation: str, error: OpenAIError) -> str:
    if isinstance(error, AuthenticationError):
        return f"OpenAI {operation} authentication failed. Check OPENAI_API_KEY in .env."
    if isinstance(error, RateLimitError):
        # OpenAI uses HTTP 429 both for throttling and for an empty balance. Only
        # throttling clears by itself, so the two need different instructions.
        if error.type == "insufficient_quota" or error.code in _QUOTA_ERROR_CODES:
            return (
                f"OpenAI {operation} failed because the account has no remaining credits "
                "or quota. Retrying will not help: add credits at "
                "https://platform.openai.com/settings/organization/billing/."
            )
        return f"OpenAI {operation} was temporarily rate-limited. Wait, then retry."
    if isinstance(error, (APITimeoutError, APIConnectionError)):
        return (
            f"OpenAI {operation} could not connect from the app process. "
            "Check network access and retry."
        )
    return f"OpenAI {operation} failed. Retry or inspect the local server output."
