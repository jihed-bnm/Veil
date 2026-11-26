"""External benchmark: ai4privacy/pii-masking-400k (Hugging Face).

Text we didn't write: multilingual, messy formats, many PII types. Scoring on
someone else's labels is far more credible than scoring on our own templates.

License: the AI4Privacy dataset license allows non-commercial and research use
with credit, and forbids redistribution. So we download it at run time and never
commit it to this repo. Commercial use needs AI4Privacy's permission.

Install with:  pip install "veil[bench]"
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from veil.eval.dataset import Example, GoldSpan

DATASET = "ai4privacy/pii-masking-400k"

# Their labels -> ours. Anything not listed is "out of scope" for now.
LABEL_MAP = {
    "GIVENNAME": "PERSON",
    "SURNAME": "PERSON",
    "BUILDINGNUM": "ADDRESS",
    "STREET": "ADDRESS",
    "TELEPHONENUM": "PHONE",
    "CREDITCARDNUMBER": "CREDIT_CARD",
    "EMAIL": "EMAIL",
    "IPV4": "IP_ADDRESS",
    "USERNAME": "USERNAME",
    "DATEOFBIRTH": "DATE_OF_BIRTH",
}

# They label "Sarah" and "Martin" separately; veil redacts "Sarah Martin" as one
# PERSON. Merge neighbouring pieces so one correct prediction isn't scored as a miss.
_MERGEABLE = {"PERSON", "ADDRESS"}
_GAP = re.compile(r"[\s,]*")


def from_privacy_mask(text: str, mask: Iterable[dict[str, Any]]) -> Example:
    spans: list[GoldSpan] = []
    sources: list[set[str]] = []  # which of their labels went into each of our spans
    for item in sorted(mask, key=lambda m: m["start"]):
        raw = item["label"]
        label = LABEL_MAP.get(raw, raw)
        span = GoldSpan(item["start"], item["end"], label, in_scope=raw in LABEL_MAP)
        prev = spans[-1] if spans else None
        if (
            prev is not None
            and label in _MERGEABLE
            and prev.label == label
            and _GAP.fullmatch(text[prev.end : span.start])
        ):
            prev.end = span.end
            sources[-1].add(raw)
        else:
            spans.append(span)
            sources.append({raw})
    # A building number on its own ("bâtiment [[2]]") isn't an address anyone can
    # be found by, and no detector can know a bare "2" is PII. Score it apart.
    for span, src in zip(spans, sources, strict=True):
        if src == {"BUILDINGNUM"}:
            span.label, span.in_scope = "BUILDINGNUM (alone)", False
    return Example(text, spans)


def load_ai4privacy(
    n: int = 500,
    seed: int = 0,
    languages: tuple[str, ...] = ("en", "fr"),
    split: str = "validation",
) -> list[Example]:
    """Stream a random sample without downloading all 400k rows."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError('The external benchmark needs: pip install "veil[bench]"') from exc

    stream = load_dataset(DATASET, split=split, streaming=True)
    stream = stream.filter(lambda row: row["language"] in languages)
    stream = stream.shuffle(seed=seed, buffer_size=10_000)
    return [from_privacy_mask(row["source_text"], row["privacy_mask"]) for row in stream.take(n)]
