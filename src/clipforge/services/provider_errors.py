"""Fixed wording for a provider's refusal of the API key, shared by the commands."""

from __future__ import annotations

# The model clients raise these exact messages when a request is rejected.
KEY_FAILURES = {
    "Model provider rejected the request (HTTP 401)": "provider rejected the API key",
    "Model provider rejected the request (HTTP 403)": "provider denied access for this API key",
}


def key_hint(reason: str | None, setting: str) -> str:
    """Return advice naming ``setting`` when ``reason`` is a key failure, otherwise nothing."""
    return f"; check {setting}" if reason in KEY_FAILURES.values() else ""
