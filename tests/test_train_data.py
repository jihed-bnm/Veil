"""Training data must match what GLiNER expects and what we score, and it must
never contain dev or test rows."""

import json

from veil.detectors.ner import GlinerDetector, labels_for
from veil.train.data import char_span_to_words, to_gliner_example, training_rows, words_with_offsets


def test_char_spans_become_inclusive_word_spans():
    words = words_with_offsets("Hi Sarah Martin! Mail: s.m@x.io")
    assert [w for w, _, _ in words][:4] == ["Hi", "Sarah", "Martin", "!"]
    assert char_span_to_words(words, 3, 15) == (1, 2)  # "Sarah Martin" -> words 1..2 inclusive
    assert char_span_to_words(words, 100, 110) is None


def test_row_conversion_merges_names_and_keeps_only_model_labels():
    text = "Hello Vanderlei Greppi, mail vg@aol.com, born July/92, user vg_22."
    mask = [
        {"label": "GIVENNAME", "start": 6, "end": 15},
        {"label": "SURNAME", "start": 16, "end": 22},
        {"label": "EMAIL", "start": 29, "end": 39},  # regex's job: not a model label
        {"label": "DATEOFBIRTH", "start": 46, "end": 53},
        {"label": "USERNAME", "start": 60, "end": 65},
    ]
    ex = to_gliner_example(text, mask)
    words = ex["tokenized_text"]
    spans = {(" ".join(words[s : e + 1]), label) for s, e, label in ex["ner"]}
    assert spans == {
        ("Vanderlei Greppi", "person"),
        ("July / 92", "date of birth"),
        ("vg_22", "username"),
    }


def test_lone_building_numbers_are_not_trained_as_addresses():
    text = "bâtiment 2 et 225 Pines Road"
    mask = [
        {"label": "BUILDINGNUM", "start": 9, "end": 10},
        {"label": "BUILDINGNUM", "start": 14, "end": 17},
        {"label": "STREET", "start": 18, "end": 28},
    ]
    ex = to_gliner_example(text, mask)
    assert ex["ner"] == [[3, 5, "street address"]]


def test_training_rows_skip_excluded_uids_and_stop_at_n():
    stream = [{"uid": i} for i in range(20)]
    rows = list(training_rows(stream, excluded_uids={0, 1, 5}, n=4))
    assert [r["uid"] for r in rows] == [2, 3, 4, 6]


def test_finetuned_model_folder_brings_its_own_labels(tmp_path):
    (tmp_path / "veil_labels.json").write_text(
        json.dumps({"person": "PERSON", "phone number": "PHONE"})
    )
    assert labels_for(str(tmp_path)) == {"person": "PERSON", "phone number": "PHONE"}
    assert GlinerDetector(str(tmp_path), model=object()).labels["phone number"] == "PHONE"
    assert "username" in labels_for("urchade/gliner_multi_pii-v1")  # hub id: default prompts


def test_truncate_drops_entities_past_the_cut():
    from veil.train.data import truncate

    ex = {"tokenized_text": list("abcdefgh"), "ner": [[0, 1, "person"], [5, 6, "username"]]}
    cut = truncate(ex, 6)
    assert cut["tokenized_text"] == list("abcdef")
    assert cut["ner"] == [[0, 1, "person"]]  # the username ends at word 6: cut off
    assert truncate(ex, 100) is ex
