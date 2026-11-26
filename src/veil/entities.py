"""Core data types shared by every part of veil."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Span:
    """A piece of personal data found in a text.

    `start` and `end` are character offsets, so `text[start:end] == value`.
    """

    start: int
    end: int
    label: str  # e.g. "EMAIL", "PHONE", "IBAN"
    value: str
    score: float = 1.0  # confidence: 1.0 for validated patterns, lower for ML guesses
    source: str = ""  # which detector found it (useful for debugging and evaluation)

    def __len__(self) -> int:
        return self.end - self.start

    def overlaps(self, other: Span) -> bool:
        return self.start < other.end and other.start < self.end
