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


# The sample we tuned veil on during development (error analysis rounds 1-4 and the
# first threshold sweep) came from the *validation* split. The test set must never
# contain those rows, or "held-out" numbers would include data we optimised for.
_TUNED_SAMPLE = {"split": "validation", "n": 500, "seed": 0, "languages": ("en", "fr")}

SPLITS = {
    # name: (ai4privacy split, default size)
    "dev": ("train", 2000),  # every decision is made here: error analysis, thresholds, rules
    "test": ("validation", 5000),  # final numbers only. Look at it rarely.
}


def _stream(split: str, seed: int, languages: tuple[str, ...]):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError('The external benchmark needs: pip install "veil[bench]"') from exc

    stream = load_dataset(DATASET, split=split, streaming=True)
    stream = stream.filter(lambda row: row["language"] in languages)
    return stream.shuffle(seed=seed, buffer_size=10_000)


def _tuned_uids() -> set[int]:
    t = _TUNED_SAMPLE
    rows = _stream(t["split"], t["seed"], t["languages"]).take(t["n"])
    return {row["uid"] for row in rows}


def load_ai4privacy(
    n: int | None = None,
    seed: int = 0,
    languages: tuple[str, ...] = ("en", "fr"),
    split: str = "dev",
) -> list[Example]:
    """Stream a random sample of the dev or test set without downloading 400k rows."""
    hf_split, default_n = SPLITS[split]
    n = n or default_n
    stream = _stream(hf_split, seed, languages)
    if split == "test":
        excluded = _tuned_uids()
        stream = stream.filter(lambda row: row["uid"] not in excluded)
    return [from_privacy_mask(row["source_text"], row["privacy_mask"]) for row in stream.take(n)]
