"""Shared Gemini client with structured output and retry handling."""

import time
from collections.abc import Sequence
from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from loguru import logger
from pydantic import BaseModel, Field, ValidationError

from .config import config


class FrameChangeDescription(BaseModel):
    """Structured response describing the visual change between two frames."""

    description: str = Field(description="Brief description of the visual changes between the frames")


class ChapterSummary(BaseModel):
    """Structured response for a chapter title and summary."""

    title: str = Field(description="Concise, descriptive chapter title, at most 60 characters")
    summary: str = Field(description="2-3 sentence summary highlighting the key points of the chapter")


T = TypeVar("T", bound=BaseModel)

# HTTP status codes worth retrying: rate limits and transient server errors
_RETRYABLE_CODES = {429, 500, 502, 503, 504}
_TRANSIENT_ERRORS = (TimeoutError, httpx.TransportError)


class GeminiError(Exception):
    """Raised when a Gemini request fails after all retries."""


class GeminiClient:
    """Thin wrapper around google-genai with structured output and retries."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int = 3,
        initial_backoff_seconds: float = 2.0,
        request_timeout_seconds: float | None = None,
    ):
        """Initialize the client. Raises GeminiError if no API key is configured."""
        api_key = api_key or config.gemini_api_key
        if not api_key:
            raise GeminiError(
                "GEMINI_API_KEY is not configured. Set it in your environment or .env file, "
                "or run with --mock to use fake data for testing."
            )
        self.model = model or config.gemini_model
        self.max_retries = max_retries
        self.initial_backoff_seconds = initial_backoff_seconds
        timeout_seconds = (
            config.gemini_request_timeout_seconds
            if request_timeout_seconds is None
            else request_timeout_seconds
        )
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
        )

    def generate_structured(self, contents: Sequence[Any], schema: type[T]) -> T:
        """Generate a response validated against a Pydantic schema.

        Retries transient failures with exponential backoff, then raises
        GeminiError. Never fabricates a response.
        """
        generation_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
        )

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=list(contents),
                    config=generation_config,
                )
                parsed = response.parsed
                if isinstance(parsed, schema):
                    return parsed
                # response.parsed can be None if the model returned unparseable output
                return schema.model_validate_json(response.text or "")
            except genai_errors.APIError as e:
                last_error = e
                if e.code not in _RETRYABLE_CODES:
                    raise GeminiError(f"Gemini request failed with non-retryable error {e.code}: {e}") from e
                backoff = self.initial_backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    f"Gemini request failed (attempt {attempt}/{self.max_retries}, code {e.code}), "
                    f"retrying in {backoff:.0f}s"
                )
                if attempt < self.max_retries:
                    time.sleep(backoff)
            except ValidationError as e:
                raise GeminiError(f"Gemini returned invalid structured output: {e}") from e
            except _TRANSIENT_ERRORS as e:
                last_error = e
                logger.warning(f"Gemini request failed (attempt {attempt}/{self.max_retries}): {e}")
                if attempt < self.max_retries:
                    time.sleep(self.initial_backoff_seconds * (2 ** (attempt - 1)))

        raise GeminiError(
            f"Gemini request failed after {self.max_retries} attempts: {last_error}"
        ) from last_error
