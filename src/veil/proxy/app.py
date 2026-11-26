"""An OpenAI-compatible proxy that redacts personal data on the way out
and restores it on the way back.

    your app  --(real data)-->  veil  --(placeholders)-->  Ollama / OpenAI / Mistral
    your app  <--(real data)--  veil  <--(placeholders)--  model's answer

Any client that lets you set `base_url` (the OpenAI SDK, LangChain, curl...)
works by pointing it at this server instead of the real API.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from veil import Vault, Veil
from veil.proxy.settings import Settings

log = logging.getLogger("veil.proxy")

# Headers we must not copy between connections (they describe the hop, not the content).
HOP_HEADERS = {
    "host",
    "content-length",
    "connection",
    "transfer-encoding",
    "content-encoding",
    "keep-alive",
    "accept-encoding",
}


def restore_response(body: dict[str, Any], veil: Veil, vault: Vault) -> None:
    """Swap placeholders back into every place the model can write text."""
    for choice in body.get("choices", []):
        message = choice.get("message") or {}
        if isinstance(message.get("content"), str):
            message["content"] = veil.restore(message["content"], vault)
        # Tool calls carry JSON arguments as a string, e.g. {"to": "<EMAIL_1>"}
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = veil.restore(fn["arguments"], vault)


def create_app(
    settings: Settings | None = None,
    veil: Veil | None = None,
    transport: httpx.AsyncBaseTransport | None = None,  # injectable for tests
) -> FastAPI:
    settings = settings or Settings.from_env()
    veil = veil or Veil()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # One shared HTTP client: reuses connections instead of opening one per request.
        async with httpx.AsyncClient(
            base_url=settings.upstream_url,
            timeout=settings.timeout_seconds,
            transport=transport,
        ) as client:
            app.state.client = client
            yield

    app = FastAPI(title="veil", version="0.2.0", lifespan=lifespan)

    def upstream_headers(request: Request) -> dict[str, str]:
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
        if settings.upstream_api_key:
            headers["authorization"] = f"Bearer {settings.upstream_api_key}"
        return headers

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "upstream": settings.upstream_url}

    @app.get("/v1/models")
    async def models(request: Request) -> Response:
        upstream = await app.state.client.get("/models", headers=upstream_headers(request))
        return Response(upstream.content, upstream.status_code, media_type="application/json")

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        started = time.perf_counter()
        try:
            body = await request.json()
        except ValueError:
            return error(400, "Request body must be JSON.")

        if body.get("stream"):
            # Streaming needs a buffer for placeholders split across chunks: coming in v0.3.
            return error(400, "veil does not support stream=true yet. Use stream=false.")

        messages = body.get("messages")
        if not isinstance(messages, list):
            return error(400, "`messages` must be a list.")

        body["messages"], vault = veil.redact_messages(messages)

        try:
            upstream = await app.state.client.post(
                "/chat/completions", json=body, headers=upstream_headers(request)
            )
        except httpx.HTTPError as exc:
            log.warning("upstream unreachable: %s", type(exc).__name__)
            return error(502, f"Could not reach upstream at {settings.upstream_url}.")

        if upstream.status_code >= 400:
            # Pass provider errors through untouched (they are about the request, not PII).
            return Response(upstream.content, upstream.status_code, media_type="application/json")

        data = upstream.json()
        restore_response(data, veil, vault)

        latency_ms = round((time.perf_counter() - started) * 1000)
        counts = Counter(ph.strip("<>").rsplit("_", 1)[0] for ph in vault.mapping)
        usage = data.get("usage") or {}
        # Log WHAT was protected and how it performed, never the values themselves.
        log.info(
            "model=%s redacted=%s latency_ms=%d prompt_tokens=%s completion_tokens=%s",
            body.get("model"),
            dict(counts) or "{}",
            latency_ms,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )
        return JSONResponse(
            data,
            headers={
                "x-veil-redacted": str(len(vault)),
                "x-veil-latency-ms": str(latency_ms),
            },
        )

    return app


def error(status: int, message: str) -> JSONResponse:
    # Same shape as OpenAI errors, so client SDKs display them properly.
    return JSONResponse({"error": {"message": message, "type": "veil_error"}}, status_code=status)
