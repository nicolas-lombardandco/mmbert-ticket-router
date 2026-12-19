"""Pure ASGI middleware for streaming body limit, security headers, X-Request-Id, and JSON logs."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("mmBert_router.access")

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "font-src 'self' data:; "
        "connect-src 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'"
    ),
}

_SECURITY_HEADERS_BYTES: list[tuple[bytes, bytes]] = [
    (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in SECURITY_HEADERS.items()
]


def sanitize_request_id(raw_value: str | None) -> str:
    """Accept only safe alphanumeric request IDs; replace invalid values with a fresh UUID4."""
    if raw_value:
        cleaned = raw_value.strip()
        if _REQUEST_ID_RE.fullmatch(cleaned):
            return cleaned
    return str(uuid.uuid4())


def apply_security_headers(response: Any) -> None:
    for header, value in SECURITY_HEADERS.items():
        response.headers.setdefault(header, value)


class _BodyLimitExceeded(Exception):
    """Internal control-flow exception raised when streamed request body exceeds limit."""


async def _send_413(send: Send, request_id: str, max_body_bytes: int) -> None:
    payload = json.dumps(
        {
            "type": "https://mmBert-ticket-router.local/errors/payload-too-large",
            "title": "Payload Too Large",
            "status": 413,
            "detail": (f"Request body exceeds the maximum allowed size of {max_body_bytes} bytes."),
            "request_id": request_id,
        }
    ).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/problem+json"),
        (b"content-length", str(len(payload)).encode("latin-1")),
        (b"x-request-id", request_id.encode("latin-1")),
        *_SECURITY_HEADERS_BYTES,
    ]
    await send({"type": "http.response.start", "status": 413, "headers": headers})
    await send({"type": "http.response.body", "body": payload, "more_body": False})


class SecurityAndLoggingMiddleware:
    """Pure ASGI middleware enforcing streaming body limit (handles chunked & Content-Length)."""

    def __init__(self, app: ASGIApp, *, max_body_bytes: int = 16_384) -> None:
        self._app = app
        self._max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        req_headers = dict(scope.get("headers", []))
        raw_req_id = req_headers.get(b"x-request-id", b"").decode("latin-1", errors="ignore")
        request_id = sanitize_request_id(raw_req_id)

        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", "/"))
        t0 = time.perf_counter()

        # 1. Fast reject via Content-Length header when present
        if method in {"POST", "PUT", "PATCH"}:
            raw_cl = req_headers.get(b"content-length")
            if raw_cl is not None:
                try:
                    if int(raw_cl.decode("latin-1")) > self._max_body_bytes:
                        await _send_413(send, request_id, self._max_body_bytes)
                        return
                except ValueError:
                    pass

        # 2. Buffer request body up to max_body_bytes (defends against Transfer-Encoding: chunked)
        buffered_messages: list[Message] = []
        if method in {"POST", "PUT", "PATCH"}:
            bytes_read = 0
            try:
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        buffered_messages.append(message)
                        break
                    chunk = message.get("body", b"")
                    bytes_read += len(chunk)
                    if bytes_read > self._max_body_bytes:
                        raise _BodyLimitExceeded
                    buffered_messages.append(message)
                    if not message.get("more_body", False):
                        break
            except _BodyLimitExceeded:
                await _send_413(send, request_id, self._max_body_bytes)
                return

        msg_idx = 0

        async def replay_receive() -> Message:
            nonlocal msg_idx
            if msg_idx < len(buffered_messages):
                msg = buffered_messages[msg_idx]
                msg_idx += 1
                return msg
            return await receive()

        status_code = 500
        model_version: str | None = None

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code, model_version
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                raw_out_headers = list(message.get("headers", []))
                existing_keys = {k.lower() for k, _ in raw_out_headers}
                if b"x-request-id" not in existing_keys:
                    raw_out_headers.append((b"x-request-id", request_id.encode("latin-1")))
                for h_key, h_val in _SECURITY_HEADERS_BYTES:
                    if h_key not in existing_keys:
                        raw_out_headers.append((h_key, h_val))
                for k, v in raw_out_headers:
                    if k.lower() == b"x-model-version":
                        model_version = v.decode("latin-1", errors="ignore")
                message = {**message, "headers": raw_out_headers}
            await send(message)

        await self._app(scope, replay_receive if buffered_messages else receive, send_wrapper)

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        log_record = {
            "event": "http_request",
            "request_id": request_id,
            "method": method,
            "path": path,
            "status_code": status_code,
            "duration_ms": duration_ms,
            "model_version": model_version,
            "routing_status": state.get("routing_status"),
            "primary_team": state.get("primary_team"),
        }
        logger.info(json.dumps(log_record, ensure_ascii=False))
