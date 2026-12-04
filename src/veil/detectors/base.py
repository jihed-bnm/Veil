"""Detector interface shared by the regex and model-based detectors."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator

from veil.entities import Span


class Detector(ABC):
    label: str
    # Overlapping claims go to the higher priority: checksum-validated patterns
    # (IBAN) outrank looser ones (generic phone).
    priority: int = 0

    @abstractmethod
    def detect(self, text: str) -> list[Span]: ...

    @property
    def name(self) -> str:
        return type(self).__name__


class RegexDetector(Detector):
    """Regex for candidates, `validate` to reject lookalikes (e.g. a failed checksum)."""

    pattern: re.Pattern[str]

    def validate(self, value: str) -> bool:
        return True

    def candidates(self, text: str) -> Iterator[re.Match[str]]:
        return self.pattern.finditer(text)

    def detect(self, text: str) -> list[Span]:
        spans = []
        for match in self.candidates(text):
            value = match.group(0)
            if self.validate(value):
                spans.append(Span(match.start(), match.end(), self.label, value, 1.0, self.name))
        return spans
