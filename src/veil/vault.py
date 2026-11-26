"""The vault: the notebook that remembers which placeholder stands for which value.

One vault per conversation/request. It guarantees consistency: the same person
or email always gets the same placeholder, even if it's written differently
("06 12 34 56 78" and "0612345678" are the same phone number).
"""

from __future__ import annotations

import re
from collections import defaultdict


def normalize(label: str, value: str) -> str:
    """Canonical form used to decide whether two values are 'the same'."""
    if label == "EMAIL":
        return value.strip().lower()
    if label in {"PHONE", "IBAN", "CREDIT_CARD"}:
        compact = re.sub(r"[\s.-]", "", value).upper()
        if label == "PHONE":
            # +33 6… / 0033 6… / 06… are all the same French number
            compact = re.sub(r"^(?:\+33|0033)", "0", compact)
            compact = re.sub(r"^00", "+", compact)
        return compact
    return " ".join(value.split()).casefold()


class Vault:
    def __init__(self) -> None:
        self._by_key: dict[tuple[str, str], str] = {}
        self._originals: dict[str, str] = {}
        self._counters: defaultdict[str, int] = defaultdict(int)

    def placeholder_for(self, label: str, value: str) -> str:
        key = (label, normalize(label, value))
        if key not in self._by_key:
            self._counters[label] += 1
            placeholder = f"<{label}_{self._counters[label]}>"
            self._by_key[key] = placeholder
            self._originals[placeholder] = value  # keep the first spelling we saw
        return self._by_key[key]

    def original(self, placeholder: str) -> str | None:
        return self._originals.get(placeholder)

    @property
    def mapping(self) -> dict[str, str]:
        """placeholder -> original value (read-only copy)."""
        return dict(self._originals)

    @property
    def labels(self) -> set[str]:
        return set(self._counters)

    def __len__(self) -> int:
        return len(self._originals)

    def __contains__(self, placeholder: str) -> bool:
        return placeholder in self._originals
