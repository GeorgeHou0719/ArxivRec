import httpx
import pytest
from openai import APIConnectionError, RateLimitError

from arxiv_rec.openai_errors import openai_error_message


def test_connection_error_is_actionable_without_exposing_exception_details() -> None:
    error = APIConnectionError(
        message="low-level connection details",
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )

    message = openai_error_message("profile analysis", error)

    assert "could not connect from the app process" in message
    assert "low-level connection details" not in message


def _rate_limit_error(body: dict[str, str | None]) -> RateLimitError:
    request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    return RateLimitError(
        "low-level provider details",
        response=httpx.Response(429, request=request),
        body=body,
    )


@pytest.mark.parametrize(
    "body",
    [
        {"type": "insufficient_quota", "code": "credit_balance_exhausted"},
        {"type": "insufficient_quota", "code": "insufficient_quota"},
        {"type": None, "code": "credit_balance_exhausted"},
    ],
)
def test_exhausted_credits_are_not_reported_as_a_retryable_rate_limit(
    body: dict[str, str | None],
) -> None:
    message = openai_error_message("embedding request", _rate_limit_error(body))

    assert "no remaining credits" in message
    assert "settings/organization/billing" in message
    assert "rate-limited" not in message
    assert "low-level provider details" not in message


def test_ordinary_rate_limit_does_not_blame_billing() -> None:
    message = openai_error_message(
        "embedding request",
        _rate_limit_error({"type": "requests", "code": "rate_limit_exceeded"}),
    )

    assert "temporarily rate-limited" in message
    assert "credits" not in message
