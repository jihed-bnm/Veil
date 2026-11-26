"""Proxy configuration, read from environment variables.

VEIL_UPSTREAM_URL      where to forward requests (default: local Ollama)
VEIL_UPSTREAM_API_KEY  key for the upstream; if unset, the client's own
                       Authorization header is passed through
VEIL_TIMEOUT_SECONDS   upstream timeout (default 120; local models can be slow)
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    upstream_url: str = "http://127.0.0.1:11434/v1"
    upstream_api_key: str | None = None
    timeout_seconds: float = 120.0

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            upstream_url=os.getenv("VEIL_UPSTREAM_URL", cls.upstream_url).rstrip("/"),
            upstream_api_key=os.getenv("VEIL_UPSTREAM_API_KEY") or None,
            timeout_seconds=float(os.getenv("VEIL_TIMEOUT_SECONDS", cls.timeout_seconds)),
        )
