"""NER detector tests with a fake model: fast, no download, no torch.

The fake behaves like GLiNER's predict_entities: it returns dicts with
start/end offsets *relative to the text it was given*. That's exactly what
lets us test the tricky parts (chunk offsets, trimming, label mapping)
without the real model.
"""

import re

from veil import Veil
from veil.detectors import GlinerDetector, default_detectors
from veil.detectors.ner import chunk_text


class FakeGliner:
    def __init__(self, entities: dict[str, str], score: float = 0.9):
        self.entities = entities  # surface text -> GLiNER label
        self.score = score
        self.calls: list[str] = []

    def predict_entities(self, text, labels, threshold=0.5):
        self.calls.append(text)
        found = []
        for surface, label in self.entities.items():
            for m in re.finditer(re.escape(surface), text):
                found.append(
                    {
                        "start": m.start(),
                        "end": m.end(),
                        "text": surface,
                        "label": label,
                        "score": self.score,
                    }
                )
        return [e for e in found if e["score"] >= threshold]


def test_finds_names_and_addresses():
    det = GlinerDetector(
        model=FakeGliner({"Sarah Martin": "person", "12 rue de Rivoli": "street address"})
    )
    spans = det.detect("Ship to Sarah Martin, 12 rue de Rivoli, Paris.")
    assert [(s.label, s.value) for s in spans] == [
        ("PERSON", "Sarah Martin"),
        ("ADDRESS", "12 rue de Rivoli"),
    ]


def test_trims_punctuation_the_model_grabbed():
    det = GlinerDetector(model=FakeGliner({"Sarah Martin,": "person"}))
    text = "Hi Sarah Martin, welcome"
    [span] = det.detect(text)
    assert span.value == "Sarah Martin"
    assert text[span.start : span.end] == "Sarah Martin"


def test_low_confidence_dropped():
    det = GlinerDetector(model=FakeGliner({"Apple": "person"}, score=0.3), threshold=0.5)
    assert det.detect("I bought an Apple laptop") == []


def test_unknown_labels_ignored():
    det = GlinerDetector(model=FakeGliner({"Paris": "city"}))
    assert det.detect("Meet in Paris") == []


def test_offsets_correct_across_chunks():
    filler = "This sentence is filler text. " * 40  # ~1200 chars, forces chunking
    text = filler + "Contact Karim Ben Ali today."
    fake = FakeGliner({"Karim Ben Ali": "person"})
    [span] = GlinerDetector(model=fake).detect(text)
    assert len(fake.calls) > 1
    assert text[span.start : span.end] == "Karim Ben Ali"


def test_chunks_cover_text_and_respect_size():
    text = "Word number one. " * 200
    chunks = chunk_text(text, max_chars=300)
    assert "".join(c for _, c in chunks) == text
    assert all(len(c) <= 300 for _, c in chunks)
    assert all(text[o : o + len(c)] == c for o, c in chunks)


def test_full_engine_with_names_round_trip():
    fake = FakeGliner({"Sarah Martin": "person"})
    veil = Veil([*default_detectors(), GlinerDetector(model=fake)])
    text = "Refund Sarah Martin at sarah.martin@gmail.com"
    result = veil.redact(text)
    assert result.text == "Refund <PERSON_1> at <EMAIL_1>"
    assert (
        veil.restore("Done, <PERSON_1> was refunded.", result.vault)
        == "Done, Sarah Martin was refunded."
    )


def test_regex_beats_ner_when_they_overlap():
    # If the model wrongly calls an email a person, the validated pattern wins.
    fake = FakeGliner({"sarah.martin@gmail.com": "person"})
    veil = Veil([*default_detectors(), GlinerDetector(model=fake)])
    assert veil.redact("mail sarah.martin@gmail.com").text == "mail <EMAIL_1>"


def test_empty_text_skips_model():
    fake = FakeGliner({})
    assert GlinerDetector(model=fake).detect("   ") == []
    assert fake.calls == []


def test_model_nonsense_is_vetoed():
    fake = FakeGliner(
        {
            "je": "person",
            "Monsieur Autre": "person",
            "064771443980367": "person",
            "quartier": "street address",
            "00:0e:8c:2e:1c:e8": "street address",
            "Penthouse 412": "street address",
            "Ortiz-Marshall": "person",
        }
    )
    text = (
        "Par la présente, je signe. Monsieur Autre. Patient 064771443980367. "
        "Quel quartier ? MAC 00:0e:8c:2e:1c:e8, Penthouse 412, Ortiz-Marshall."
    )
    kept = {s.value for s in GlinerDetector(model=fake).detect(text)}
    assert kept == {"Penthouse 412", "Ortiz-Marshall"}


def test_username_label_needs_a_handle_shape():
    fake = FakeGliner({"wsgqnpedll06819": "username", "admin": "username", "john doe": "username"})
    kept = {
        s.value for s in GlinerDetector(model=fake).detect("users wsgqnpedll06819, admin, john doe")
    }
    assert kept == {"wsgqnpedll06819"}


def test_person_with_digits_becomes_username_not_dropped():
    fake = FakeGliner({"valer1967": "person", "064771443980367": "person"})
    spans = GlinerDetector(model=fake).detect("Contact valer1967, patient 064771443980367")
    assert [(s.label, s.value) for s in spans] == [("USERNAME", "valer1967")]


def test_greetings_and_browser_versions_vetoed():
    fake = FakeGliner({"Hey": "person", "Opera/8.10": "username"})
    assert GlinerDetector(model=fake).detect("Hey, utilisateur : Opera/8.10 here") == []


def test_per_type_thresholds():
    fake = FakeGliner({"Sarah Martin": "person", "12 rue de Rivoli": "street address"}, score=0.45)
    text = "Sarah Martin, 12 rue de Rivoli"
    both = GlinerDetector(model=fake, threshold=0.4).detect(text)
    assert {s.label for s in both} == {"PERSON", "ADDRESS"}
    strict_person = GlinerDetector(model=fake, threshold=0.4, thresholds={"PERSON": 0.5}).detect(
        text
    )
    assert {s.label for s in strict_person} == {"ADDRESS"}
    loose = GlinerDetector(model=fake, threshold=0.9, thresholds={"ADDRESS": 0.3}).detect(text)
    assert {s.label for s in loose} == {"ADDRESS"}  # model asked at 0.3, PERSON still cut at 0.9


def test_parse_thresholds():
    from veil.detectors.ner import parse_thresholds

    assert parse_thresholds("person=0.4, ADDRESS=0.25,") == {"PERSON": 0.4, "ADDRESS": 0.25}


def test_titles_placeholders_wallets_and_domains_vetoed():
    fake = FakeGliner(
        {
            "Mister": "person",
            "mon enfant": "person",
            "[STREET_21]": "street address",
            "0xdd70e5312435fd69f03f4bdf53054b43569fb2d9": "street address",
            "deshusses.ch": "username",
            "pauline.wittwit": "username",
        }
    )
    text = (
        "Mister signed. Je consens que mon enfant vienne. Address: [STREET_21]. "
        "Wallet 0xdd70e5312435fd69f03f4bdf53054b43569fb2d9 site deshusses.ch user pauline.wittwit"
    )
    kept = {s.value for s in GlinerDetector(model=fake).detect(text)}
    assert kept == {"pauline.wittwit"}


def test_model_phone_vetoed_after_imei_or_inside_code():
    fake = FakeGliner({"251333166604307": "phone number", "201701-9436": "phone number"})
    det = GlinerDetector(model=fake, labels={"phone number": "PHONE"})
    text = "IMEI du téléphone : 251333166604307. Student Account, NUM-201701-9436, ok"
    assert det.detect(text) == []


def test_dob_context_option():
    fake = FakeGliner({"26/03/1999": "date of birth", "08/12/1939": "date of birth"})
    labels = {"date of birth": "DATE_OF_BIRTH"}
    text = "Rapport. Date: 26/03/1999. Patient né(e) le 08/12/1939."
    loose = GlinerDetector(model=fake, labels=labels).detect(text)
    strict = GlinerDetector(model=fake, labels=labels, dob_needs_context=True).detect(text)
    assert {s.value for s in loose} == {"26/03/1999", "08/12/1939"}
    assert {s.value for s in strict} == {"08/12/1939"}
