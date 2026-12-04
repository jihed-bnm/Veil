import pytest

from veil.detectors import (
    CreditCardDetector,
    EmailDetector,
    IbanDetector,
    IpAddressDetector,
    PhoneDetector,
)
from veil.detectors.patterns import iban_valid, luhn_valid


def values(detector, text):
    return [s.value for s in detector.detect(text)]


# ---------- checksums ----------


def test_luhn():
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")


@pytest.mark.parametrize(
    "iban", ["FR7630006000011234567890189", "DE89 3704 0044 0532 0130 00", "GB82WEST12345698765432"]
)
def test_iban_valid(iban):
    assert iban_valid(iban)


def test_iban_invalid_checksum():
    assert not iban_valid("FR7630006000011234567890188")


# ---------- detectors ----------


def test_email():
    text = "Contact sarah.martin+billing@mail.example.fr or bob@corp.io."
    assert values(EmailDetector(), text) == ["sarah.martin+billing@mail.example.fr", "bob@corp.io"]


def test_iban_with_spaces_and_trailing_word():
    text = "Pay to FR76 3000 6000 0112 3456 7890 189 EUR today"
    assert values(IbanDetector(), text) == ["FR76 3000 6000 0112 3456 7890 189"]


def test_iban_rejects_bad_checksum():
    assert values(IbanDetector(), "FR76 3000 6000 0112 3456 7890 188") == []


def test_credit_card():
    det = CreditCardDetector()
    assert values(det, "card 4111 1111 1111 1111 exp 12/29") == ["4111 1111 1111 1111"]
    assert values(det, "order number 4111111111111112") == []  # fails Luhn


@pytest.mark.parametrize(
    "phone",
    [
        "06 12 34 56 78",
        "0612345678",
        "+33 6 12 34 56 78",
        "+216 22 123 456",
        "00216 98 123 456",
        "+44 20 7946 0958",
    ],
)
def test_phone_formats(phone):
    assert values(PhoneDetector(), f"call me at {phone} please") == [phone]


def test_phone_ignores_short_numbers():
    assert values(PhoneDetector(), "room 0612, floor 3") == []


def test_ip():
    det = IpAddressDetector()
    assert values(det, "login from 192.168.1.42 failed") == ["192.168.1.42"]
    assert values(det, "version 999.1.2.3") == []


# ---------- regressions found by the benchmark ----------


def test_phone_not_found_inside_invalid_iban():
    # Mixed grouping "0112 3456 78" used to match as a French phone number.
    assert values(PhoneDetector(), "Reference FR76 3000 6000 0112 3456 7890 188 is invalid") == []


def test_phone_requires_consistent_separators():
    assert values(PhoneDetector(), "call 06 12 34 56 78") == ["06 12 34 56 78"]
    assert values(PhoneDetector(), "code 0612 34 5678") == []


def test_version_numbers_are_not_ips():
    det = IpAddressDetector()
    assert values(det, "We released version 1.2.3.4 today") == []
    assert values(det, "upgrade to v 10.0.0.1") == []
    assert values(det, "server 10.0.0.1 is down") == ["10.0.0.1"]


# ---------- fixes from the ai4privacy error analysis ----------


@pytest.mark.parametrize(
    "email", ["maïssalepers@hotmail.com", "1968fraidoon.königsmark@yahoo.com", "nkaït@hotmail.com"]
)
def test_accented_emails(email):
    assert values(EmailDetector(), f"écris à {email} stp") == [email]


def test_imei_is_not_a_card():
    # 15 digits AND passes Luhn, but it's a phone serial number
    assert values(CreditCardDetector(), "IMEI : 490154203237518.") == []


def test_numbers_not_starting_like_cards_are_ignored():
    assert values(CreditCardDetector(), "Contact 773668466023040 now") == []


def test_card_context_accepts_numbers_failing_luhn():
    det = CreditCardDetector()
    assert values(det, "votre carte de crédit 5081730175831079 pour") == ["5081730175831079"]
    assert values(det, "Payment method: 3114430225228889607 ok") == ["3114430225228889607"]
    assert values(det, "reference 5081730175831079 ok") == []  # no context, fails Luhn


@pytest.mark.parametrize(
    "text, phone",
    [
        ("-Téléphone: 0142.08.003.0945  -E-mail", "0142.08.003.0945"),
        ("Contactez Temps plein au 0246-16646115.", "0246-16646115"),
        ("call (555) 123-4567 today", "(555) 123-4567"),
    ],
)
def test_odd_phone_formats_with_context(text, phone):
    assert values(PhoneDetector(), text) == [phone]


def test_odd_digit_runs_without_context_are_not_phones():
    assert values(PhoneDetector(), "Invoice 0142.08.003.0945 paid") == []


def test_browser_versions_are_not_ips():
    ua = "Mozilla/5.0 (Macintosh; PPC Mac OS X 10_6_6; rv:1.9.3.20) Gecko"
    assert values(IpAddressDetector(), ua) == []


# ---------- dates of birth and usernames ----------

from veil.detectors import DateOfBirthDetector, UsernameDetector  # noqa: E402


@pytest.mark.parametrize(
    "text, dob",
    [
        ("Date de naissance: 28/07/2010.", "28/07/2010"),
        ("DOB: January/54<br/>", "January/54"),
        ("born on 3rd December 1989 in Lyon", "3rd December 1989"),
        ("née le 12 mars 1990 à Sfax", "12 mars 1990"),
        ("Birth date 1990-07-28", "1990-07-28"),
        ("her birthday is December 3, 1989", "December 3, 1989"),
    ],
)
def test_dates_of_birth_with_context(text, dob):
    assert values(DateOfBirthDetector(), text) == [dob]


def test_ordinary_dates_are_left_alone():
    det = DateOfBirthDetector()
    assert values(det, "The invoice is due 21/11/2026.") == []
    assert values(det, "Meeting on 3rd December 2026 at 10:00") == []


@pytest.mark.parametrize(
    "text, user",
    [
        ("follow @casoh_dev for updates", "@casoh_dev"),
        ("Username: wsgqnpedll06819 ", "wsgqnpedll06819"),
        ("ton pseudo est *valer1967*", "valer1967"),
        ("login=jdoe.42", "jdoe.42"),
    ],
)
def test_usernames(text, user):
    assert values(UsernameDetector(), text) == [user]


def test_username_detector_ignores_plain_words_and_emails():
    det = UsernameDetector()
    assert values(det, "open the login page and the username field") == []
    assert values(det, "mail sarah@gmail.com") == []


@pytest.mark.parametrize(
    "text, dob",
    [
        ("santé de Vereni, né(e) le 08/12/1939. Code", "08/12/1939"),
        ("<div>Date of Birth: 1988-07-29T00:00:00</div>", "1988-07-29T00:00:00"),
    ],
)
def test_more_birth_date_formats(text, dob):
    assert values(DateOfBirthDetector(), text) == [dob]


@pytest.mark.parametrize(
    "text, phone",
    [
        ("Numéro de télé: 007-861 6214.", "007-861 6214"),
        ("Le numéro de téléphone est 017-701 395.9967 et", "017-701 395.9967"),
        ("Ensure your telephone number 065 9690122 is updated", "065 9690122"),
    ],
)
def test_phone_context_with_filler_words(text, phone):
    assert values(PhoneDetector(), text) == [phone]


# ---------- libphonenumber detector ----------

from veil.detectors.phonelib import LibPhoneDetector  # noqa: E402


def test_libphone_finds_real_numbers_across_regions():
    text = "call 06 12 34 56 78, +216 22 123 456 or (415) 555-2671"
    assert values(LibPhoneDetector(), text) == [
        "06 12 34 56 78",
        "+216 22 123 456",
        "(415) 555-2671",
    ]


def test_libphone_ignores_ip_addresses():
    assert values(LibPhoneDetector(), "login from 40.57.159.180 at 03:12") == []


def test_libphone_rejects_impossible_numbers():
    assert values(LibPhoneDetector(), "ref 0142.08.003.0945 and order 4111111111111112") == []


# ---------- fixes from the dev-set error analysis ----------


def test_phone_words_rule_out_cards_but_card_words_win():
    det = CreditCardDetector()
    assert values(det, "Numéro de téléphone : 667027285212111") == []
    assert values(det, "Emergency contact: 615528264557577.") == []
    assert values(det, "contact me, carte 5081730175831079 ok") == ["5081730175831079"]


def test_card_never_glued_to_letters():
    assert values(CreditCardDetector(), "IBAN: CH21783768641337119 | Note") == []


def test_more_phone_context_words():
    det = PhoneDetector()
    assert values(det, "Mebrhit Molek, joignable au 003-51.683 4618. Envoyez") == [
        "003-51.683 4618"
    ]
    assert values(det, "Reach on 011818880-0281 anytime") == ["011818880-0281"]
    assert values(det, "CP: 45480. Num: 063.9317-5934. Policy") == ["063.9317-5934"]


def test_french_ordinal_birth_dates():
    assert values(DateOfBirthDetector(), "Date de naissance: mars 22e, 2008.") == ["mars 22e, 2008"]


def test_libphone_skips_document_codes():
    det = LibPhoneDetector()
    assert values(det, "Legal Document No.: TRANS-201206-7494, Credit") == []
    assert values(det, "call (415) 555-2671 today") == ["(415) 555-2671"]


# ---------- fixes from the fine-tuned model's error analysis ----------


@pytest.mark.parametrize(
    "text, card",
    [
        ("Pay fees (534630.35) using 4657020665824525. For help", "4657020665824525"),
        ("billing via 8112377714806304. Secure", "8112377714806304"),
        ("Numéro de carte de crédit: 8234628925334548 (Expiration", "8234628925334548"),
    ],
)
def test_payment_words_count_as_card_context(text, card):
    assert values(CreditCardDetector(), text) == [card]


def test_emergency_numbers_and_plus_prefixed_numbers_are_not_cards():
    det = CreditCardDetector()
    assert values(det, "appelez au numéro d'urgence : 326138468084376. ") == []
    assert values(det, "contact : +381 517 982 2251. Impact") == []
    assert values(det, "reach the advisor at 448466402186327.") == []


@pytest.mark.parametrize("date", ["2026-12-18", "18/12/2026", "18-12-26", "18.12.2026"])
def test_libphone_never_takes_a_date_for_a_phone(date):
    pytest.importorskip("phonenumbers")
    from veil.detectors.phonelib import LibPhoneDetector

    det = LibPhoneDetector(("FR", "US", "GB", "TN"))
    assert det.detect(f"the meeting is on {date} at 14:00") == []


def test_libphone_still_finds_tunisian_numbers():
    pytest.importorskip("phonenumbers")
    from veil.detectors.phonelib import LibPhoneDetector

    spans = LibPhoneDetector(("TN",)).detect("joignable au +216 98 765 432 ou par mail")
    assert [s.value for s in spans] == ["+216 98 765 432"]
