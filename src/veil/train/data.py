"""Turn ai4privacy rows into GLiNER training examples.

GLiNER doesn't train on character offsets. It wants the text split into words
and each entity given as [first_word, last_word, label], with the last word
INCLUDED. So "Hi Sarah Martin!" becomes:

    tokenized_text: ["Hi", "Sarah", "Martin", "!"]
    ner:            [[1, 2, "person"]]

The labels are the plain-English prompts veil asks the model for at inference
time ("person", "street address"...). Training and inference must use the
exact same words, or the fine-tuned knowledge never gets used.

Leakage guards (the whole point of the dev/test protocol):
- the test set lives in ai4privacy's `validation` split: training never reads it;
- the dev set is a sample of the `train` split: those rows are excluded here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from typing import Any

from veil.eval.external import from_privacy_mask

# Same word splitter as GLiNER's default WhitespaceTokenSplitter.
_WORDS = re.compile(r"\w+(?:[-_]\w+)*|\S")

# veil label (after merging) -> the prompt GLiNER is trained and queried with.
DEFAULT_TRAIN_LABELS = {
    "PERSON": "person",
    "ADDRESS": "street address",
    "USERNAME": "username",
    "DATE_OF_BIRTH": "date of birth",
    "PHONE": "phone number",
}


def words_with_offsets(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in _WORDS.finditer(text)]


def char_span_to_words(
    words: list[tuple[str, int, int]], start: int, end: int
) -> tuple[int, int] | None:
    """First and last word (inclusive) overlapping the character span [start, end)."""
    hits = [i for i, (_, ws, we) in enumerate(words) if ws < end and start < we]
    return (hits[0], hits[-1]) if hits else None


def to_gliner_example(
    text: str, mask: Iterable[dict[str, Any]], labels: dict[str, str] = DEFAULT_TRAIN_LABELS
) -> dict[str, Any]:
    """One ai4privacy row -> {"tokenized_text": [...], "ner": [[s, e, label], ...]}.

    Reuses the benchmark's conversion (name and address pieces merged, lone
    building numbers set aside), so the model learns exactly what we score.
    Types veil doesn't ask the model for (emails, cards...) are left unlabeled:
    regex handles those.
    """
    example = from_privacy_mask(text, mask)
    words = words_with_offsets(text)
    ner = []
    for span in example.spans:
        prompt = labels.get(span.label)
        if prompt is None or not span.in_scope:
            continue
        idx = char_span_to_words(words, span.start, span.end)
        if idx is not None:
            ner.append([idx[0], idx[1], prompt])
    return {"tokenized_text": [w for w, _, _ in words], "ner": ner}


def truncate(example: dict[str, Any], max_words: int) -> dict[str, Any]:
    """Cut a training row to max_words, dropping entities that would be cut.

    GLiNER scores every possible span, so memory grows quickly with row length.
    A few very long rows can push an 8GB GPU over its limit.
    """
    words = example["tokenized_text"]
    if len(words) <= max_words:
        return example
    return {
        "tokenized_text": words[:max_words],
        "ner": [e for e in example["ner"] if e[1] < max_words],
    }


def training_rows(
    stream: Iterable[dict[str, Any]],
    excluded_uids: set[int],
    n: int,
) -> Iterator[dict[str, Any]]:
    """Take n rows from a stream, skipping any row whose uid is excluded (the dev set)."""
    taken = 0
    for row in stream:
        if row["uid"] in excluded_uids:
            continue
        yield row
        taken += 1
        if taken >= n:
            return


def dev_uids(seed: int = 0, languages: tuple[str, ...] = ("en", "fr")) -> set[int]:
    """uids of the dev set (same sampling as `python -m veil.eval --split dev`)."""
    from veil.eval.external import SPLITS, _stream

    hf_split, size = SPLITS["dev"]
    return {row["uid"] for row in _stream(hf_split, seed, languages).take(size)}
