"""Bounded retries for Zendesk and OpenAI. A write needs a recovery check."""

import time

import httpx
from openai import APIConnectionError, APIStatusError, OpenAIError


BACKOFF_SECONDS = (1, 2, 4)
MAX_RETRY_AFTER = 30
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def retry_delay(header: str | None, fallback: int) -> int:
    seconds = (header or "").strip()
    if not seconds.isascii() or not seconds.isdecimal():
        return fallback
    # Limit the length before converting an untrusted header to an integer.
    seconds = seconds.lstrip("0") or "0"
    if len(seconds) > 2:
        return MAX_RETRY_AFTER
    return min(int(seconds), MAX_RETRY_AFTER)


def describe_error(error: Exception) -> str:
    # The SDK can include credentials in the raw response body.
    if isinstance(error, (httpx.HTTPStatusError, APIStatusError)):
        return f"HTTP {error.response.status_code}"
    if isinstance(error, (OpenAIError, httpx.HTTPError)):
        return type(error).__name__
    return str(error) or type(error).__name__


def retry(operation, *, recover=None):
    """For a write, recover returns the remote result or None if absent."""
    for attempt in range(len(BACKOFF_SECONDS) + 1):
        if attempt and recover is not None:
            # If this read fails, stop. We cannot safely repeat the write.
            result = recover()
            if result is not None:
                return result

        try:
            return operation()
        except (httpx.TransportError, httpx.HTTPStatusError, APIConnectionError, APIStatusError) as error:
            if attempt == len(BACKOFF_SECONDS):
                raise
            header = None
            if isinstance(error, (httpx.HTTPStatusError, APIStatusError)):
                if error.response.status_code not in RETRYABLE_STATUS:
                    raise
                header = error.response.headers.get("Retry-After")
            delay = retry_delay(header, BACKOFF_SECONDS[attempt])
            print(f"Retry {attempt + 1}/{len(BACKOFF_SECONDS)} in {delay}s ({describe_error(error)})", flush=True)
            time.sleep(delay)
