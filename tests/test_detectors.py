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
