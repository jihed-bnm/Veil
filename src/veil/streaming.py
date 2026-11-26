"""Restoring placeholders in a streamed answer.

With stream=true the model sends its answer in small pieces:

    "Your refund to "  "<IB"  "AN_1"  "> is on its way"

If we restored each piece on its own, "<IB" and "AN_1" would never match and the
user would see the raw placeholder. So we hold back any tail that *could* be the
start of a placeholder, wait for the next piece, and only release text once we
know it's complete. The user sees a tiny delay (a few characters), never a
broken placeholder.
"""

from __future__ import annotations

import re

from veil.engine import Veil
from veil.vault import Vault


class StreamRestorer:
    def __init__(self, veil: Veil, vault: Vault, max_holdback: int = 40) -> None:
        self.veil = veil
        self.vault = vault
        # Never hold back more than this: a lone "<" far behind isn't a placeholder.
        self.max_holdback = max_holdback
        self._buffer = ""
        self._label_prefixes = [f"{label}_" for label in vault.labels]

    def feed(self, piece: str) -> str:
        """Add a new piece; return the text that is now safe to show."""
        self._buffer += piece
        cut = self._safe_cut(self._buffer)
        ready, self._buffer = self._buffer[:cut], self._buffer[cut:]
        return self.veil.restore(ready, self.vault) if ready else ""

    def flush(self) -> str:
        """Stream ended: release whatever is left."""
        rest, self._buffer = self._buffer, ""
        return self.veil.restore(rest, self.vault) if rest else ""

    def _safe_cut(self, text: str) -> int:
        """Index up to which `text` can be released without splitting a placeholder."""
        if not len(self.vault):
            return len(text)  # nothing was redacted: nothing to wait for

        # Case 1: an opened bracket that isn't closed yet, e.g. "...to <IB"
        opened = max(text.rfind("<"), text.rfind("["))
        if opened != -1 and len(text) - opened <= self.max_holdback:
            closer = ">" if text[opened] == "<" else "]"
            if closer not in text[opened:]:
                return opened

        # Case 2: a bare word at the end that could grow into "EMAIL_1" / "EMAIL_12"
        tail = re.search(r"[A-Za-z][A-Za-z_]*\d*$", text)
        if tail:
            word = tail.group(0).upper()
            for prefix in self._label_prefixes:
                if prefix.startswith(word) or re.fullmatch(re.escape(prefix) + r"\d*", word):
                    return tail.start()
        return len(text)
