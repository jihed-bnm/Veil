"""ML detector for personal data with no fixed shape: names, addresses.

Regex can't find "Sarah Martin": there's no pattern, only context. GLiNER is a
small model (~1GB) trained to find entities of *any type you describe in
words*, so we just ask it for "person" and "street address". It runs on CPU.

Install with:  pip install "veil[ner]"
"""

from __future__ import annotations

import json
import re
from pathlib import Path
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
    mister sir madam senator sénateur mon ma son sa enfant child
    """.split()
)
# Wallet addresses and placeholders already present in the text are never names or addresses.
_CRYPTO = re.compile(r"0x[0-9a-fA-F]{20,}|[13][1-9A-HJ-NP-Za-km-z]{25,34}|bc1[0-9a-z]{20,}")
_DOMAIN = re.compile(r"[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|ch|fr|io|de|tn|uk|co|info|biz)", re.I)
_MAC = re.compile(r"(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}", re.IGNORECASE)


def plausible(label: str, value: str) -> bool:
    """Cheap sanity checks on model output. Models guess; rules veto obvious nonsense."""
    words = value.split()
    if "[" in value or "]" in value or _CRYPTO.fullmatch(value):
        return False  # "[STREET_21]" placeholders, "0xdd70e5..." wallet addresses
    if label == "PERSON":
        if any(ch.isdigit() for ch in value) or len(value) < 2:
            return False
        return not all(w.strip(".").casefold() in _NOT_NAMES for w in words)
    if label == "USERNAME":
        # one token, and not a plain dictionary-looking word ("admin" is fine to keep visible)
        if "/" in value:  # "Opera/8.10" is a browser version, not a user
            return False
        if _DOMAIN.fullmatch(value):  # "deshusses.ch" is a website
            return False
        return len(words) == 1 and len(value) >= 3 and bool(re.search(r"[\d_.]", value))
    if label == "ADDRESS":
        if _MAC.search(value):
            return False
        # a single word with no number ("quartier") isn't an address
        return len(words) > 1 or any(ch.isdigit() for ch in value)
    return True


_IMEI = re.compile(r"imei|serial|s[ée]rie", re.IGNORECASE)
_BIRTH = re.compile(
    r"birth|\bdob\b|d\.o\.b|\bborn\b|birthday|n[ée](?:e|\(e\))?\s+le|naissance|anniversaire",
    re.IGNORECASE,
)

_HANDLE_SHAPE = re.compile(r"[A-Za-z][\w.]*\d[\w.]*|[\w.]*\d[\w.]*[A-Za-z][\w.]*")


def relabel(label: str, value: str) -> str:
    """The model often calls a username like 'valer1967' a 'person' (it does name
    someone). Names don't contain digits, but usernames do: fix the label instead
    of throwing the catch away."""
    if label == "PERSON" and " " not in value and _HANDLE_SHAPE.fullmatch(value):
        return "USERNAME"
    return label


_EDGE_JUNK = re.compile(r"^[\s,.;:!?\"'()]+|[\s,.;:!?\"'()]+$")


def labels_for(model_name: str) -> dict[str, str]:
    """Prompts to ask the model. A model fine-tuned by `python -m veil.train` ships a
    veil_labels.json with the exact prompts it was trained on; use those."""
    path = Path(model_name) / "veil_labels.json"
    if path.is_file():
        return json.loads(path.read_text())
    return DEFAULT_LABELS


def parse_thresholds(spec: str) -> dict[str, float]:
    """'PERSON=0.4,ADDRESS=0.3' -> {'PERSON': 0.4, 'ADDRESS': 0.3}"""
    out = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        label, _, value = part.partition("=")
        out[label.strip().upper()] = float(value)
    return out


def resolve_device(device: str) -> str:
    """'auto' -> 'cuda' when an NVIDIA GPU and a CUDA build of torch are present."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class GlinerDetector(Detector):
    priority = 20  # below validated patterns: if regex is sure it's an email, regex wins
    label = "PERSON"  # primary label; this detector emits several (see `labels`)

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        labels: dict[str, str] | None = None,
        threshold: float = 0.3,
        model: EntityModel | None = None,
        device: str = "auto",  # "auto" = GPU if available, else CPU; or "cuda" / "cpu"
        thresholds: dict[str, float] | None = None,  # per veil label, e.g. {"PERSON": 0.4}
        dob_needs_context: bool = False,
    ) -> None:
        self.model_name = model_name
        self.labels = labels or labels_for(model_name)
        self.threshold = threshold  # default for labels without their own cut-off
        self.thresholds = dict(thresholds or {})
        # A model trained on ai4privacy tags almost any date as a date of birth (the dataset
        # labels many ordinary dates that way). With this on, its DATE_OF_BIRTH spans are
        # kept only when the text says "born" / "DOB" / "né le" nearby, like the regex.
        self.dob_needs_context = dob_needs_context
        self.device = device
        self._model = model

    def load(self) -> EntityModel:
        """Load the model once (downloads ~1GB on first run, then cached)."""
        if self._model is None:
            try:
                from gliner import GLiNER
            except ImportError as exc:
                raise ImportError('Name detection needs: pip install "veil[ner]"') from exc
            model = GLiNER.from_pretrained(self.model_name)
            self.device = resolve_device(self.device)
            self._model = model.to(self.device)
        return self._model

    def cutoff(self, label: str) -> float:
        return self.thresholds.get(label, self.threshold)

    def _context_ok(self, text: str, start: int, label: str) -> bool:
        before = text[max(0, start - 35) : start]
        # "IMEI du téléphone : 2513…" is a device serial; "NUM-2017…" is a code.
        if label == "PHONE" and (_IMEI.search(before) or re.search(r"[A-Za-z]-$", before)):
            return False
        if label == "DATE_OF_BIRTH" and self.dob_needs_context:
            return bool(_BIRTH.search(before))
        return True

    def detect(self, text: str) -> list[Span]:
        if not text.strip():
            return []
        model = self.load()
        prompts = list(self.labels)
        # Ask the model at the lowest cut-off in use, then apply each label's own.
        lowest = min([self.threshold, *self.thresholds.values()])
        spans = []
        for offset, chunk in chunk_text(text):
            for ent in model.predict_entities(chunk, prompts, threshold=lowest):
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
                if not plausible(label, value) or float(ent["score"]) < self.cutoff(label):
                    continue
                start += lead
                if not self._context_ok(text, start, label):
                    continue
                spans.append(
                    Span(start, start + len(value), label, value, float(ent["score"]), self.name)
                )
        return spans
