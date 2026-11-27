from veil import Veil
from veil.detectors import EmailDetector
from veil.eval.dataset import Example, GoldSpan, generate
from veil.eval.scorer import evaluate


def test_dataset_is_deterministic_and_gold_spans_are_correct():
    a, b = generate(50, seed=1), generate(50, seed=1)
    assert [e.text for e in a] == [e.text for e in b]
    for ex in a:
        for s in ex.spans:
            value = ex.text[s.start : s.end]
            assert value and value == value.strip()


def test_generated_ibans_and_cards_pass_their_checksums():
    veil = Veil()
    for ex in generate(200, seed=2):
        for s in ex.spans:
            if s.label in {"IBAN", "CREDIT_CARD"}:
                found = veil.scan(ex.text[s.start : s.end])
                assert [f.label for f in found] == [s.label]


def test_scorer_counts_tp_fn_fp_and_leaks():
    text = "mail a@x.com, call Sarah"
    ex = Example(text, [GoldSpan(5, 12, "EMAIL"), GoldSpan(19, 24, "PERSON")])
    negative = Example("contact b@y.com is fine")  # no gold: any prediction is a false alarm
    report = evaluate(Veil([EmailDetector()]), [ex, negative])
    assert report.per_label["EMAIL"].tp == 1
    assert report.per_label["EMAIL"].fp == 1
    assert report.per_label["PERSON"].fn == 1
    assert report.leaked == 1
    assert report.false_alarms_on_negatives == 1
    assert "PERSON" in report.to_markdown()


# ---------- external dataset conversion & scoring rules ----------

from veil.eval.external import from_privacy_mask  # noqa: E402


def test_given_and_surname_merge_into_one_person():
    text = "Hello Vanderlei Greppi, born July/92."
    mask = [
        {"label": "GIVENNAME", "start": 6, "end": 15, "value": "Vanderlei"},
        {"label": "SURNAME", "start": 16, "end": 22, "value": "Greppi"},
        {"label": "DATEOFBIRTH", "start": 29, "end": 36, "value": "July/92"},
    ]
    ex = from_privacy_mask(text, mask)
    person, dob = ex.spans
    assert (person.label, text[person.start : person.end]) == ("PERSON", "Vanderlei Greppi")
    assert person.in_scope
    assert (dob.label, dob.in_scope) == ("DATE_OF_BIRTH", True)


def test_building_number_and_street_merge_into_one_address():
    text = "Lives at 225, Pines Road now"
    mask = [
        {"label": "BUILDINGNUM", "start": 9, "end": 12, "value": "225"},
        {"label": "STREET", "start": 14, "end": 24, "value": "Pines Road"},
    ]
    [addr] = from_privacy_mask(text, mask).spans
    assert text[addr.start : addr.end] == "225, Pines Road"


def test_names_far_apart_are_not_merged():
    text = "Sarah called. Later, Martin replied."
    mask = [
        {"label": "GIVENNAME", "start": 0, "end": 5, "value": "Sarah"},
        {"label": "SURNAME", "start": 21, "end": 27, "value": "Martin"},
    ]
    assert len(from_privacy_mask(text, mask).spans) == 2


def test_out_of_scope_types_are_reported_apart_and_never_false_alarms():
    # An account number caught by the card detector: good catch, not a false alarm.
    text = "acct 4111 1111 1111 1111 pass hunter2"
    ex = Example(
        text,
        [
            GoldSpan(5, 24, "ACCOUNTNUM", in_scope=False),
            GoldSpan(30, 37, "PASSWORD", in_scope=False),
        ],
    )
    report = evaluate(Veil(), [ex])
    assert sum(s.fp for s in report.per_label.values()) == 0
    assert report.gold_total == 0
    assert report.out_of_scope["ACCOUNTNUM"] == [1, 1]
    assert report.out_of_scope["PASSWORD"] == [0, 1]
    assert "Not targeted yet" in report.to_markdown()


def test_recall_interval_is_wide_for_small_samples():
    from veil.eval.scorer import LabelScore

    lo, hi = LabelScore(tp=21, fn=0).recall_interval()
    assert hi > 0.999 and 0.80 < lo < 0.90
    lo_big, _ = LabelScore(tp=2100, fn=0).recall_interval()
    assert lo_big > 0.99


def test_error_analysis_shows_context():
    text = "mail a@x.com, call Sarah"
    ex = Example(text, [GoldSpan(19, 24, "PERSON")])
    report = evaluate(Veil([EmailDetector()]), [ex])
    md = report.errors_markdown()
    assert "[[Sarah]]" in md and "Missed: PERSON" in md
    assert "[[a@x.com]]" in md and "False alarms: EMAIL" in md


def test_lone_building_number_is_out_of_scope_but_with_street_is_address():
    text = "bâtiment 2 pour la réunion; or 225 Pines Road"
    mask = [
        {"label": "BUILDINGNUM", "start": 9, "end": 10, "value": "2"},
        {"label": "BUILDINGNUM", "start": 31, "end": 34, "value": "225"},
        {"label": "STREET", "start": 35, "end": 45, "value": "Pines Road"},
    ]
    lone, addr = from_privacy_mask(text, mask).spans
    assert (lone.label, lone.in_scope) == ("BUILDINGNUM (alone)", False)
    assert (addr.label, addr.in_scope, text[addr.start : addr.end]) == (
        "ADDRESS",
        True,
        "225 Pines Road",
    )


def test_test_split_excludes_the_tuned_sample(monkeypatch):
    import veil.eval.external as ext

    class FakeStream(list):
        def filter(self, fn):
            return FakeStream(r for r in self if fn(r))

        def take(self, n):
            return self[:n]

    rows = [
        {"uid": i, "source_text": f"row {i}", "privacy_mask": [], "language": "en"}
        for i in range(10)
    ]
    monkeypatch.setattr(ext, "_stream", lambda split, seed, langs: FakeStream(rows))
    monkeypatch.setattr(ext, "_tuned_uids", lambda: {0, 1, 2})
    test = ext.load_ai4privacy(n=5, split="test")
    assert [e.text for e in test] == ["row 3", "row 4", "row 5", "row 6", "row 7"]
    dev = ext.load_ai4privacy(n=3, split="dev")
    assert [e.text for e in dev] == ["row 0", "row 1", "row 2"]
