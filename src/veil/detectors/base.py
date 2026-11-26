"""The contract every detector follows.

A detector takes text and returns the spans of personal data it found.
Pattern detectors (regex) and ML detectors (NER, added later) both follow
this same interface, so the engine doesn't care how a span was found.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator

from veil.entities import Span


class Detector(ABC):
    label: str
    # When two detectors claim overlapping text, the higher priority wins.
    # Validated patterns (IBAN with checksum) should beat looser ones (generic phone).
    priority: int = 0

    @abstractmethod
    def detect(self, text: str) -> list[Span]: ...

    @property
    def name(self) -> str:
        return type(self).__name__


class RegexDetector(Detector):
    """A detector built from a regex plus an optional validation step.

    The regex finds *candidates*; `validate` rejects false alarms
    (e.g. a 16-digit number that fails the credit-card checksum).
    """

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
