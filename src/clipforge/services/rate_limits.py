"""How long to pause before retrying a rate-limited provider request."""

from __future__ import annotations

# Used when the provider gives no hint. A hint longer than the cap usually
# means a daily quota, so the caller stops and reports it instead of waiting.
_BACKOFF_SECONDS = (5.0, 10.0, 20.0, 40.0, 60.0)
_MAX_WAIT_SECONDS = 120.0


def rate_limit_delay(hint: float | None, waits: int) -> float | None:
    """Return the pause before the next attempt, or None when it is too long.

    ``hint`` is the provider's own wait in seconds, when it sent one.
    ``waits`` is the number of pauses already taken for this request.
    """
    if hint is None:
        return _BACKOFF_SECONDS[min(waits, len(_BACKOFF_SECONDS) - 1)]
    if hint > _MAX_WAIT_SECONDS:
        return None
    return max(hint, 1.0)
