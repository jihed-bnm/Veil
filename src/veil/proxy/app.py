"""An OpenAI-compatible proxy that redacts personal data on the way out
and restores it on the way back.

    your app  --(real data)-->  veil  --(placeholders)-->  Ollama / OpenAI / Mistral
    your app  <--(real data)--  veil  <--(placeholders)--  model's answer

Any client that lets you set `base_url` (the OpenAI SDK, LangChain, curl...)
works by pointing it at this server instead of the real API.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response, StreamingResponse

from veil import Vault, Veil
from veil.detectors import GlinerDetector, default_detectors
from veil.detectors.ner import parse_thresholds
from veil.proxy.settings import Settings
from veil.streaming import StreamRestorer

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
    if veil is None:
        detectors = default_detectors()
        regions = tuple(r.strip().upper() for r in settings.phone_regions.split(",") if r.strip())
        if regions:
            from veil.detectors.phonelib import LibPhoneDetector

            detectors.append(LibPhoneDetector(regions))
        if settings.ner:
            detectors.append(
                GlinerDetector(
                    settings.ner_model,
                    threshold=settings.ner_threshold,
                    device=settings.ner_device,
                    thresholds=parse_thresholds(settings.ner_thresholds),
                    dob_needs_context=settings.dob_needs_context,
                )
            )
        veil = Veil(detectors)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load ML models at startup, not on the first user request.
        for detector in veil.detectors:
            if isinstance(detector, GlinerDetector):
                log.info("loading NER model %s ...", detector.model_name)
                await run_in_threadpool(detector.load)
                log.info("NER model ready on %s", detector.device)
        # One shared HTTP client: reuses connections instead of opening one per request.
        async with httpx.AsyncClient(
            base_url=settings.upstream_url,
            timeout=settings.timeout_seconds,
            transport=transport,
        ) as client:
            app.state.client = client
            yield

    app = FastAPI(title="veil", version="0.3.0", lifespan=lifespan)

    def upstream_headers(request: Request) -> dict[str, str]:
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
        if settings.upstream_api_key:
            headers["authorization"] = f"Bearer {settings.upstream_api_key}"
        return headers

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "upstream": settings.upstream_url,
            "detectors": [d.name for d in veil.detectors],
        }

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

        messages = body.get("messages")
        if not isinstance(messages, list):
            return error(400, "`messages` must be a list.")

        # Detection can be CPU-heavy (the NER model): run it off the event loop
        # so one slow request doesn't freeze every other request.
        body["messages"], vault = await run_in_threadpool(veil.redact_messages, messages)

        if body.get("stream"):
            return await stream_chat(request, body, vault, started)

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

        latency_ms = log_request(body, vault, started, data.get("usage"))
        return JSONResponse(
            data,
            headers={
                "x-veil-redacted": str(len(vault)),
                "x-veil-latency-ms": str(latency_ms),
            },
        )

    async def stream_chat(
        request: Request, body: dict[str, Any], vault: Vault, started: float
    ) -> Response:
        """Forward a streamed request, restoring placeholders piece by piece."""
        client: httpx.AsyncClient = app.state.client
        req = client.build_request(
            "POST", "/chat/completions", json=body, headers=upstream_headers(request)
        )
        try:
            upstream = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            log.warning("upstream unreachable: %s", type(exc).__name__)
            return error(502, f"Could not reach upstream at {settings.upstream_url}.")

        if upstream.status_code >= 400:
            content = await upstream.aread()
            await upstream.aclose()
            return Response(content, upstream.status_code, media_type="application/json")

        async def events() -> AsyncIterator[str]:
            restorers: dict[int, StreamRestorer] = {}  # one per choice (n>1 gives several)
            last: dict[str, Any] = {}
            usage = None
            try:
                # Server-Sent Events: lines like `data: {...json...}`, ending with `data: [DONE]`
                async for line in upstream.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    chunk = json.loads(payload)
                    last, usage = chunk, chunk.get("usage") or usage
                    for choice in chunk.get("choices", []):
                        restorer = restorers.setdefault(
                            choice.get("index", 0), StreamRestorer(veil, vault)
                        )
                        delta = choice.get("delta") or {}
                        if isinstance(delta.get("content"), str):
                            delta["content"] = restorer.feed(delta["content"])
                        if choice.get("finish_reason"):
                            delta["content"] = (delta.get("content") or "") + restorer.flush()
                    yield f"data: {json.dumps(chunk)}\n\n"

                # Anything still held back (stream ended without a finish_reason)
                for index, restorer in restorers.items():
                    rest = restorer.flush()
                    if rest:
                        extra = {k: v for k, v in last.items() if k in {"id", "object", "model"}}
                        extra["choices"] = [
                            {"index": index, "delta": {"content": rest}, "finish_reason": None}
                        ]
                        yield f"data: {json.dumps(extra)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                await upstream.aclose()
                log_request(body, vault, started, usage, streamed=True)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"x-veil-redacted": str(len(vault))},
        )

    return app


def log_request(
    body: dict[str, Any],
    vault: Vault,
    started: float,
    usage: dict[str, Any] | None,
    streamed: bool = False,
) -> int:
    """Log WHAT was protected and how it performed, never the values themselves."""
    latency_ms = round((time.perf_counter() - started) * 1000)
    counts = Counter(ph.strip("<>").rsplit("_", 1)[0] for ph in vault.mapping)
    usage = usage or {}
    log.info(
        "model=%s stream=%s redacted=%s latency_ms=%d prompt_tokens=%s completion_tokens=%s",
        body.get("model"),
        streamed,
        dict(counts) or "{}",
        latency_ms,
        usage.get("prompt_tokens"),
        usage.get("completion_tokens"),
    )
    return latency_ms


def error(status: int, message: str) -> JSONResponse:
    # Same shape as OpenAI errors, so client SDKs display them properly.
    return JSONResponse({"error": {"message": message, "type": "veil_error"}}, status_code=status)
