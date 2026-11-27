"""ML detector for personal data with no fixed shape: names, addresses.

Regex can't find "Sarah Martin": there's no pattern, only context. GLiNER is a
small model (~1GB) trained to find entities of *any type you describe in
words*, so we just ask it for "person" and "street address". It runs on CPU.

Install with:  pip install "veil[ner]"
"""

from __future__ import annotations

import re
from typing import Any, Protocol

from veil.detectors.base import Detector
from veil.entities import Span

DEFAULT_MODEL = "urchade/gliner_multi_pii-v1"  # multilingual, PII-focused (handles French)

# What we ask the model for -> the placeholder label veil uses.
DEFAULT_LABELS = {
    "person": "PERSON",
    "street address": "ADDRESS",
    "username": "USERNAME",
}


class EntityModel(Protocol):
    """The one GLiNER method we use. Lets tests swap in a fake model."""

    def predict_entities(
        self, text: str, labels: list[str], threshold: float = 0.5
    ) -> list[dict[str, Any]]: ...


def chunk_text(text: str, max_chars: int = 800) -> list[tuple[int, str]]:
    """Split text into pieces the model can read, remembering where each starts.

    GLiNER only sees ~384 tokens at once; past that it silently ignores the rest.
    We cut at sentence ends (or whitespace) so a name is never sliced in half,
    and keep each chunk's offset so spans map back to the original text.
    """
    if len(text) <= max_chars:
        return [(0, text)]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(
                window.rfind(". "), window.rfind("\n"), window.rfind("! "), window.rfind("? ")
            )
            if cut < max_chars // 2:  # no sentence end in a sensible place: cut at a space
                cut = window.rfind(" ")
            if cut > 0:
                end = start + cut + 1
        chunks.append((start, text[start:end]))
        start = end
    return chunks


# Words the model sometimes tags as a "person" that never are (found via error analysis).
_NOT_NAMES = set(
    """
    je tu il elle on nous vous ils elles moi toi i you he she we they me him her
    male female homme femme autre other
    monsieur madame mademoiselle m mme mlle mr mrs ms dr
    hey hi hello dear bonjour salut coucou cher chère
    """.split()
)
_MAC = re.compile(r"(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}", re.IGNORECASE)


def plausible(label: str, value: str) -> bool:
    """Cheap sanity checks on model output. Models guess; rules veto obvious nonsense."""
    words = value.split()
    if label == "PERSON":
        if any(ch.isdigit() for ch in value) or len(value) < 2:
            return False
        return not all(w.strip(".").casefold() in _NOT_NAMES for w in words)
    if label == "USERNAME":
        # one token, and not a plain dictionary-looking word ("admin" is fine to keep visible)
        if "/" in value:  # "Opera/8.10" is a browser version, not a user
            return False
        return len(words) == 1 and len(value) >= 3 and bool(re.search(r"[\d_.]", value))
    if label == "ADDRESS":
        if _MAC.search(value):
            return False
        # a single word with no number ("quartier") isn't an address
        return len(words) > 1 or any(ch.isdigit() for ch in value)
    return True


_HANDLE_SHAPE = re.compile(r"[A-Za-z][\w.]*\d[\w.]*|[\w.]*\d[\w.]*[A-Za-z][\w.]*")


def relabel(label: str, value: str) -> str:
    """The model often calls a username like 'valer1967' a 'person' (it does name
    someone). Names don't contain digits, but usernames do: fix the label instead
    of throwing the catch away."""
    if label == "PERSON" and " " not in value and _HANDLE_SHAPE.fullmatch(value):
        return "USERNAME"
    return label


_EDGE_JUNK = re.compile(r"^[\s,.;:!?\"'()]+|[\s,.;:!?\"'()]+$")


class GlinerDetector(Detector):
    priority = 20  # below validated patterns: if regex is sure it's an email, regex wins
    label = "PERSON"  # primary label; this detector emits several (see `labels`)

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        labels: dict[str, str] | None = None,
        threshold: float = 0.3,
        model: EntityModel | None = None,
    ) -> None:
        self.model_name = model_name
        self.labels = labels or DEFAULT_LABELS
        self.threshold = threshold
        self._model = model

    def load(self) -> EntityModel:
        """Load the model once (downloads ~1GB on first run, then cached)."""
        if self._model is None:
            try:
                from gliner import GLiNER
            except ImportError as exc:
                raise ImportError('Name detection needs: pip install "veil[ner]"') from exc
            self._model = GLiNER.from_pretrained(self.model_name)
        return self._model

    def detect(self, text: str) -> list[Span]:
        if not text.strip():
            return []
        model = self.load()
        prompts = list(self.labels)
        spans = []
        for offset, chunk in chunk_text(text):
            for ent in model.predict_entities(chunk, prompts, threshold=self.threshold):
                label = self.labels.get(ent["label"])
                if label is None:
                    continue
                start, end = offset + ent["start"], offset + ent["end"]
                # Models often grab a trailing comma or quote: trim it.
                raw = text[start:end]
                lead = len(raw) - len(raw.lstrip(" ,.;:!?\"'()"))
                value = _EDGE_JUNK.sub("", raw)
                if not value:
                    continue
                label = relabel(label, value)
                if not plausible(label, value):
                    continue
                start += lead
                spans.append(
                    Span(start, start + len(value), label, value, float(ent["score"]), self.name)
                )
        return spans
