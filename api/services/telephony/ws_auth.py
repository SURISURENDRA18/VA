"""Capability tokens for the provider media WebSocket.

Providers (Twilio, Plivo, Vobiz, Telnyx, Vonage, Cloudonix, ARI) connect to
``/api/v1/telephony/ws/...`` without browser credentials, so the URL itself
must prove the server issued it. The token is an HMAC over the exact
``workflow_id``/``user_id``/``workflow_run_id`` triple: it cannot be guessed,
and it cannot be replayed against a different run or workflow.
"""

import hashlib
import hmac
import os

from api.constants import OSS_JWT_SECRET

_TOKEN_CONTEXT = b"vak-telephony-media-ws-v1"


def _signing_key() -> bytes:
    secret = os.getenv("TELEPHONY_WS_SECRET") or OSS_JWT_SECRET
    # Derive a purpose-specific key so the token is never usable as a JWT
    # signature (and vice versa).
    return hmac.new(secret.encode(), _TOKEN_CONTEXT, hashlib.sha256).digest()


def telephony_ws_token(workflow_id: int, user_id: int, workflow_run_id: int) -> str:
    message = f"{int(workflow_id)}:{int(user_id)}:{int(workflow_run_id)}".encode()
    return hmac.new(_signing_key(), message, hashlib.sha256).hexdigest()


def verify_telephony_ws_token(
    workflow_id: int, user_id: int, workflow_run_id: int, token: str | None
) -> bool:
    if not token:
        return False
    try:
        expected = telephony_ws_token(workflow_id, user_id, workflow_run_id)
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(expected, token)


def telephony_ws_url(
    wss_backend_endpoint: str, workflow_id: int, user_id: int, workflow_run_id: int
) -> str:
    """Media WebSocket URL for a run. The token is a path segment because some
    providers (e.g. Twilio Media Streams) do not allow query strings."""
    token = telephony_ws_token(workflow_id, user_id, workflow_run_id)
    return (
        f"{wss_backend_endpoint}/api/v1/telephony/ws/"
        f"{workflow_id}/{user_id}/{workflow_run_id}/{token}"
    )
