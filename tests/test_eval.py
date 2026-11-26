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
