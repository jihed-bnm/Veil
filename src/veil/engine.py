"""The engine: ties detectors, vault, redaction and restoration together."""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from veil.detectors import Detector, default_detectors
from veil.entities import Span
from veil.vault import Vault


@dataclass
class RedactionResult:
    text: str
    vault: Vault
    spans: list[Span] = field(default_factory=list)


def resolve_overlaps(spans: list[Span], priorities: dict[str, int]) -> list[Span]:
    """When detectors disagree about the same characters, keep one winner.

    Winner = higher detector priority, then longer span, then higher score.
    Example: an IBAN contains digit runs that look like a phone number; the
    checksum-validated IBAN (priority 90) beats the phone guess (priority 40).
    """
    ranked = sorted(
        spans,
        key=lambda s: (priorities.get(s.source, 0), len(s), s.score),
        reverse=True,
    )
    kept: list[Span] = []
    for span in ranked:
        if not any(span.overlaps(k) for k in kept):
            kept.append(span)
    return sorted(kept, key=lambda s: s.start)


class Veil:
    def __init__(self, detectors: Sequence[Detector] | None = None) -> None:
        self.detectors = list(detectors) if detectors is not None else default_detectors()
        self._priorities = {d.name: d.priority for d in self.detectors}

    # ---------- detection ----------

    def scan(self, text: str) -> list[Span]:
        """Find personal data without changing anything."""
        found = [span for d in self.detectors for span in d.detect(text)]
        return resolve_overlaps(found, self._priorities)

    # ---------- redaction ----------

    def redact(self, text: str, vault: Vault | None = None) -> RedactionResult:
        vault = vault if vault is not None else Vault()
        spans = self.scan(text)
        # Spans are sorted left-to-right, so numbering reads naturally (<EMAIL_1> first).
        # Build the output in one pass: untouched text, placeholder, untouched text, ...
        parts: list[str] = []
        cursor = 0
        for span in spans:
            parts.append(text[cursor : span.start])
            parts.append(vault.placeholder_for(span.label, span.value))
            cursor = span.end
        parts.append(text[cursor:])
        return RedactionResult("".join(parts), vault, spans)

    def redact_messages(
        self, messages: list[dict[str, Any]], vault: Vault | None = None
    ) -> tuple[list[dict[str, Any]], Vault]:
        """Redact an OpenAI-style chat (`[{"role": ..., "content": ...}]`).

        All messages share one vault, so a person mentioned in message 1 and
        message 5 gets the same placeholder. The input list is not modified.
        """
        vault = vault if vault is not None else Vault()
        redacted = copy.deepcopy(messages)
        for msg in redacted:
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"] = self.redact(content, vault).text
            elif isinstance(content, list):  # multimodal: [{"type": "text", "text": ...}, ...]
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        part["text"] = self.redact(part.get("text", ""), vault).text
        return redacted, vault

    # ---------- restoration ----------

    def restore(self, text: str, vault: Vault) -> str:
        """Put real values back. Forgiving about how the model rewrote placeholders.

        LLMs sometimes write `<email_1>`, `[EMAIL_1]`, `<EMAIL 1>` or bare `EMAIL_1`.
        We only accept variants whose label+number actually exist in the vault,
        so ordinary text like "step 1" is never touched.
        """
        if not len(vault):
            return text
        labels = "|".join(sorted((re.escape(lbl) for lbl in vault.labels), key=len, reverse=True))
        # Bracketed forms may use any separator; bare forms need an underscore,
        # otherwise "send email 1 more time" could be rewritten.
        pattern = re.compile(
            rf"[<\[]\s*({labels})[_\s-]?(\d+)\s*[>\]]|\b({labels})_(\d+)\b",
            flags=re.IGNORECASE,
        )

        def swap(match: re.Match[str]) -> str:
            label = match.group(1) or match.group(3)
            number = match.group(2) or match.group(4)
            placeholder = f"<{label.upper()}_{number}>"
            original = vault.original(placeholder)
            return original if original is not None else match.group(0)

        return pattern.sub(swap, text)
