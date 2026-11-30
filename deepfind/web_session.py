from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from urllib.parse import urlsplit

from starlette.requests import Request

SESSION_COOKIE = "deepfind_session"
SESSION_TTL_SECONDS = 2_592_000  # 30 days
_VERSION = "v1"
_KEY_LABEL = b"deepfind-session-v1"


def _signing_key(token: str) -> bytes:
    return hmac.new(token.encode("utf-8"), _KEY_LABEL, hashlib.sha256).digest()


def _signature(token: str, expires: int) -> str:
    message = f"{_VERSION}.{expires}".encode("ascii")
    return hmac.new(_signing_key(token), message, hashlib.sha256).hexdigest()


def issue_session(token: str, now: float, ttl: int = SESSION_TTL_SECONDS) -> str:
    expires = int(now) + int(ttl)
    return f"{_VERSION}.{expires}.{_signature(token, expires)}"


def verify_session(value: str | None, token: str, now: float) -> bool:
    if not value or not token:
        return False
    parts = value.split(".")
    if len(parts) != 3 or parts[0] != _VERSION or not parts[1].isdigit():
        return False
    expires = int(parts[1])
    if not secrets.compare_digest(parts[2], _signature(token, expires)):
        return False
    return now < expires


def session_cookie_secure() -> bool:
    return (os.environ.get("DEEPFIND_SESSION_COOKIE_SECURE") or "1").strip() != "0"


def _trusted_origins() -> set[str]:
    raw = os.environ.get("DEEPFIND_TRUSTED_ORIGINS") or ""
    return {origin.strip().rstrip("/").lower() for origin in raw.split(",") if origin.strip()}


def is_same_origin_request(request: Request) -> bool:
    """CSRF check for cookie-authenticated, state-changing requests."""
    fetch_site = request.headers.get("sec-fetch-site")
    if fetch_site:
        return fetch_site.strip().lower() == "same-origin"
    origin = (request.headers.get("origin") or "").strip()
    if not origin or origin.lower() == "null":
        return False
    if origin.rstrip("/").lower() in _trusted_origins():
        return True
    expected_host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").strip()
    expected_host = expected_host.split(",")[0].strip().lower()
    parsed = urlsplit(origin)
    origin_host = parsed.netloc.lower()
    default_port = {"https": ":443", "http": ":80"}.get(parsed.scheme.lower(), "")
    if default_port:
        origin_host = origin_host.removesuffix(default_port)
        expected_host = expected_host.removesuffix(default_port)
    return bool(expected_host) and origin_host == expected_host
