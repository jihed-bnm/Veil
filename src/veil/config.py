"""veil configuration, read from environment variables.

Shared by the proxy, the MCP server and the LangChain adapter, so all three run
the same (benchmarked) detectors.

VEIL_UPSTREAM_URL      where to forward requests (default: local Ollama)
VEIL_UPSTREAM_API_KEY  key for the upstream; if unset, the client's own
                       Authorization header is passed through
VEIL_TIMEOUT_SECONDS   upstream timeout (default 120; local models can be slow)
VEIL_NER               1 to also detect names/addresses with GLiNER (needs veil[ner])
VEIL_NER_MODEL         GLiNER model id (default urchade/gliner_multi_pii-v1)
VEIL_NER_THRESHOLD     confidence cut-off, 0-1 (default 0.3, chosen by benchmark)
VEIL_NER_THRESHOLDS    per-type cut-offs overriding the default, e.g. PERSON=0.4,ADDRESS=0.3
VEIL_NER_DEVICE        auto (GPU if available) / cuda / cpu
VEIL_DOB_CONTEXT       1 (default) = the model's dates of birth need birth words nearby
VEIL_PHONE_REGIONS     libphonenumber regions for local-format numbers (default FR,US,GB;
                       add TN for Tunisian numbers). Empty = regex phone detector only
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    upstream_url: str = "http://127.0.0.1:11434/v1"
    upstream_api_key: str | None = None
    timeout_seconds: float = 120.0
    ner: bool = False
    ner_model: str = "urchade/gliner_multi_pii-v1"
    ner_threshold: float = 0.3
    ner_device: str = "auto"
    ner_thresholds: str = ""
    dob_needs_context: bool = True
    phone_regions: str = "FR,US,GB"

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            upstream_url=os.getenv("VEIL_UPSTREAM_URL", cls.upstream_url).rstrip("/"),
            upstream_api_key=os.getenv("VEIL_UPSTREAM_API_KEY") or None,
            timeout_seconds=float(os.getenv("VEIL_TIMEOUT_SECONDS", cls.timeout_seconds)),
            ner=os.getenv("VEIL_NER", "0").lower() in {"1", "true", "yes"},
            ner_model=os.getenv("VEIL_NER_MODEL", cls.ner_model),
            ner_threshold=float(os.getenv("VEIL_NER_THRESHOLD", cls.ner_threshold)),
            ner_device=os.getenv("VEIL_NER_DEVICE", cls.ner_device),
            ner_thresholds=os.getenv("VEIL_NER_THRESHOLDS", cls.ner_thresholds),
            dob_needs_context=os.getenv("VEIL_DOB_CONTEXT", "1").lower() in {"1", "true", "yes"},
            phone_regions=os.getenv("VEIL_PHONE_REGIONS", cls.phone_regions),
        )


def build_detectors(settings: Settings | None = None) -> list:
    """The detector set described by `settings`: patterns, libphonenumber, optional GLiNER."""
    from veil.detectors import GlinerDetector, default_detectors
    from veil.detectors.ner import parse_thresholds

    settings = settings or Settings.from_env()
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
    return detectors
