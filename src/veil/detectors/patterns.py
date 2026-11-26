"""Pattern detectors: personal data with a fixed shape.

Each one is a regex to find candidates, plus (where possible) a math check
to throw out lookalikes. The checks are what separate this from a naive
"find all long numbers" approach.
"""

from __future__ import annotations

import ipaddress
import re

from veil.detectors.base import RegexDetector
from veil.entities import Span


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def luhn_valid(number: str) -> bool:
    """Luhn checksum, used by every major card network.

    Double every second digit from the right, subtract 9 if > 9, sum everything:
    a real card number always gives a multiple of 10.
    """
    digits = [int(d) for d in number]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def iban_valid(iban: str) -> bool:
    """ISO 13616 mod-97 check.

    Move the first 4 chars to the end, turn letters into numbers (A=10 … Z=35),
    and the result mod 97 must equal 1.
    """
    compact = iban.replace(" ", "").upper()
    if not 15 <= len(compact) <= 34:
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % 97 == 1


class EmailDetector(RegexDetector):
    label = "EMAIL"
    priority = 50
    pattern = re.compile(
        r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
    )


class IbanDetector(RegexDetector):
    label = "IBAN"
    priority = 90
    # Country code + 2 check digits, then groups of up to 4, spaces optional.
    pattern = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")

    def detect(self, text: str) -> list[Span]:
        spans = []
        for match in self.pattern.finditer(text):
            value = match.group(0)
            # The regex can swallow a trailing word ("... 189 EUR").
            # If the full match fails the checksum, retry without its last group.
            if not iban_valid(value) and " " in value:
                value = value.rsplit(" ", 1)[0]
            if iban_valid(value):
                start = match.start()
                spans.append(Span(start, start + len(value), self.label, value, 1.0, self.name))
        return spans


class CreditCardDetector(RegexDetector):
    label = "CREDIT_CARD"
    priority = 80
    pattern = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")

    def validate(self, value: str) -> bool:
        digits = _digits(value)
        return 13 <= len(digits) <= 19 and luhn_valid(digits)


class PhoneDetector(RegexDetector):
    """French, Tunisian, and generic international (+XX) phone numbers."""

    label = "PHONE"
    priority = 40
    _sep = r"[\s.-]?"
    pattern = re.compile(
        "|".join(
            [
                # France: 06 12 34 56 78 / +33 6 12 34 56 78 / 0033612345678
                # (?P=fr) forces the SAME separator between every pair, so digit runs
                # inside other numbers ("0112 3456 78") don't look like a phone.
                rf"(?:\+33{_sep}|0033{_sep}|\b0)[1-9](?P<fr>[\s.-]?)\d{{2}}(?:(?P=fr)\d{{2}}){{3}}(?![\w])",
                # Tunisia: +216 22 123 456 / 00216 98123456
                rf"(?:\+216|00216){_sep}[2-9]\d(?P<tn>[\s.-]?)\d{{3}}(?P=tn)\d{{3}}(?![\w])",
                # Generic international: +44 20 7946 0958, +1 415 555 2671
                r"\+[1-9]\d{0,2}(?:[\s.-]?\d){6,12}",
            ]
        )
    )

    def validate(self, value: str) -> bool:
        return 8 <= len(_digits(value)) <= 15


class IpAddressDetector(RegexDetector):
    label = "IP_ADDRESS"
    priority = 30
    pattern = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
    # "version 1.2.3.4" is a valid IPv4 shape but not an address. Look at context.
    _version_context = re.compile(r"(?:version|release|build|v)\s*$", re.IGNORECASE)

    def detect(self, text: str) -> list[Span]:
        return [
            s
            for s in super().detect(text)
            if not self._version_context.search(text[max(0, s.start - 12) : s.start])
        ]

    def validate(self, value: str) -> bool:
        try:
            ipaddress.IPv4Address(value)
        except ValueError:
            return False
        return True


def default_detectors() -> list[RegexDetector]:
    return [
        IbanDetector(),
        CreditCardDetector(),
        EmailDetector(),
        PhoneDetector(),
        IpAddressDetector(),
    ]
