"""Tests for the Gemini client wrapper (retry and structured-output logic)."""

from unittest.mock import MagicMock, patch

import pytest
from google.genai import errors as genai_errors

from src.video_to_chapters.gemini import ChapterSummary, GeminiClient, GeminiError


def _make_client(**kwargs) -> GeminiClient:
    with patch("src.video_to_chapters.gemini.genai.Client"):
        return GeminiClient(api_key="test-key", initial_backoff_seconds=0, **kwargs)


def _response(parsed=None, text=None):
    response = MagicMock()
    response.parsed = parsed
    response.text = text
    return response


def test_requires_api_key():
    """Constructing without a key fails loudly instead of silently mocking."""
    with patch("src.video_to_chapters.gemini.config") as mock_config:
        mock_config.gemini_api_key = ""
        with pytest.raises(GeminiError, match="GEMINI_API_KEY"):
            GeminiClient()


def test_configures_request_timeout():
    """Gemini client passes an SDK request timeout in milliseconds."""
    with patch("src.video_to_chapters.gemini.genai.Client") as mock_client:
        GeminiClient(api_key="test-key", request_timeout_seconds=12.5)

    http_options = mock_client.call_args.kwargs["http_options"]
    assert http_options.timeout == 12_500


def test_returns_parsed_response():
    """A parsed structured response is returned directly."""
    client = _make_client()
    expected = ChapterSummary(title="T", summary="S")
    client._client.models.generate_content.return_value = _response(parsed=expected)

    result = client.generate_structured(["prompt"], ChapterSummary)

    assert result is expected


def test_falls_back_to_validating_text():
    """If .parsed is None, the raw JSON text is validated against the schema."""
    client = _make_client()
    client._client.models.generate_content.return_value = _response(
        parsed=None, text='{"title": "T", "summary": "S"}'
    )

    result = client.generate_structured(["prompt"], ChapterSummary)

    assert result.title == "T"
    assert result.summary == "S"


def test_retries_rate_limit_then_succeeds():
    """429s are retried with backoff until success."""
    client = _make_client(max_retries=3)
    expected = ChapterSummary(title="T", summary="S")
    client._client.models.generate_content.side_effect = [
        genai_errors.APIError(429, {"error": {"message": "rate limited"}}),
        _response(parsed=expected),
    ]

    result = client.generate_structured(["prompt"], ChapterSummary)

    assert result is expected
    assert client._client.models.generate_content.call_count == 2


def test_non_retryable_error_raises_immediately():
    """4xx errors other than 429 fail fast without burning retries."""
    client = _make_client(max_retries=3)
    client._client.models.generate_content.side_effect = genai_errors.APIError(
        400, {"error": {"message": "bad request"}}
    )

    with pytest.raises(GeminiError, match="non-retryable"):
        client.generate_structured(["prompt"], ChapterSummary)

    assert client._client.models.generate_content.call_count == 1


def test_exhausted_retries_raise():
    """Persistent failures raise GeminiError; no fabricated response."""
    client = _make_client(max_retries=2)
    client._client.models.generate_content.side_effect = genai_errors.APIError(
        503, {"error": {"message": "unavailable"}}
    )

    with pytest.raises(GeminiError, match="after 2 attempts"):
        client.generate_structured(["prompt"], ChapterSummary)

    assert client._client.models.generate_content.call_count == 2


def test_invalid_json_raises_without_retry():
    """Unparseable model output is not treated as a transient transport failure."""
    client = _make_client(max_retries=2)
    client._client.models.generate_content.return_value = _response(parsed=None, text="not json")

    with pytest.raises(GeminiError, match="invalid structured output"):
        client.generate_structured(["prompt"], ChapterSummary)

    assert client._client.models.generate_content.call_count == 1


def test_retries_transport_timeout_then_succeeds():
    """Low-level transport timeouts are retried."""
    client = _make_client(max_retries=2)
    expected = ChapterSummary(title="T", summary="S")
    client._client.models.generate_content.side_effect = [
        TimeoutError("timed out"),
        _response(parsed=expected),
    ]

    result = client.generate_structured(["prompt"], ChapterSummary)

    assert result is expected
    assert client._client.models.generate_content.call_count == 2
