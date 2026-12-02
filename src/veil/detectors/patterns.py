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


def _before(text: str, start: int, width: int = 40) -> str:
    """The few words just before a match: used to read context like 'IMEI:' or 'carte'."""
    return text[max(0, start - width) : start]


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
        # \w (not A-Za-z) so accented names work: "maïssa.königsmark@yahoo.com".
        r"(?<![\w.+-])[\w.%+-]+@[\w-]+(?:\.[\w-]+)*\.[^\W\d_]{2,}\b"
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
    """Card numbers: a valid checksum OR a clear card context.

    - Real cards start with 2-6 (Mastercard 2/5, Amex/Diners/JCB 3, Visa 4, Discover 6).
      That alone removes most random long numbers.
    - IMEIs (phone serial numbers) are 15 digits AND pass Luhn too, so a nearby
      "IMEI" means it's not a card.
    - A number that fails Luhn but sits right after "card" / "carte" / "payment
      method" is still redacted: for a privacy tool, a typo'd card is still a card.
    """

    label = "CREDIT_CARD"
    priority = 80
    # (?<![\dA-Za-z]): a card is never glued to letters ("IBAN: CH2178..." is not a card)
    pattern = re.compile(r"(?<![\dA-Za-z+])(?:\d[ -]?){12,18}\d(?!\d)")
    _card_context = re.compile(
        r"card|carte|cr[ée]dit|pay(?:ment|able|ing|s)?\b|paiement|billing|factur\w*|"
        r"r[èe]glement|visa|mastercard|amex|\bcb\b",
        re.IGNORECASE,
    )
    # Words that say "this long number is something else": a phone serial, or a phone.
    _not_card_context = re.compile(
        r"imei|serial|s[ée]rie|t[ée]l[ée]phone|phone|\btel\b|contact|urgen|emergency|"
        r"reach|appel",
        re.IGNORECASE,
    )

    def detect(self, text: str) -> list[Span]:
        spans = []
        for match in self.pattern.finditer(text):
            digits = _digits(match.group(0))
            context = _before(text, match.start())
            if not 13 <= len(digits) <= 19:
                continue
            card_words = self._card_context.search(context)
            if not card_words and digits[0] not in "23456":
                continue  # no card words: require a real card prefix
            if not card_words and self._not_card_context.search(context):
                continue  # "Numéro de téléphone : 6670272852..." or "IMEI: ..." passes Luhn too
            if card_words or luhn_valid(digits):
                spans.append(
                    Span(match.start(), match.end(), self.label, match.group(0), 1.0, self.name)
                )
        return spans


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

    # Fallback for odd formats ("0142.08.003.0945", "(555) 123-4567"): any 8-15 digit
    # run is a phone IF the words just before it say so ("Téléphone:", "call", "au").
    _loose = re.compile(r"(?<![\w+])\+?\(?\d[\d\s.()-]{6,22}\d(?![\w])")
    _phone_context = re.compile(
        r"(?:t[ée]l[ée]phone|telephonenum|phone|\btel\b|\btél[ée]?|mobile|portable|gsm|fax|"
        r"whatsapp|call|appel\w*|contact\w*\s+(?:\w+\s+){0,2}(?:au|at|on)|contacts?\s*:?|"
        r"joignable(?:\s+au)?|reach(?:\s+(?:me|us|out))?(?:\s+(?:on|at|via))?|\bnum\b)"
        # "telephone number 065…", "le numéro de téléphone est 017…"
        r"(?:\s+(?:number|no\.?|n°|numéro|est|is))?\W{0,3}$",
        re.IGNORECASE,
    )

    def detect(self, text: str) -> list[Span]:
        spans = super().detect(text)
        for match in self._loose.finditer(text):
            value = match.group(0).rstrip(" .-")
            span = Span(
                match.start(), match.start() + len(value), self.label, value, 0.9, self.name
            )
            if any(span.overlaps(s) for s in spans):
                continue  # the strict patterns already found it
            if self.validate(value) and self._phone_context.search(_before(text, match.start())):
                spans.append(span)
        return spans

    def validate(self, value: str) -> bool:
        return 8 <= len(_digits(value)) <= 15


class IpAddressDetector(RegexDetector):
    label = "IP_ADDRESS"
    priority = 30
    pattern = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
    # "version 1.2.3.4" or a browser's "rv:1.9.3.20" is a valid IPv4 shape, not an address.
    _version_context = re.compile(r"(?:version|release|build|rv:|v)\s*$", re.IGNORECASE)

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


_MONTHS = (
    r"(?:jan(?:uary|vier)?|feb(?:ruary)?|f[ée]v(?:rier)?|mar(?:ch|s)?|apr(?:il)?|avr(?:il)?|"
    r"may|mai|june?|juin|july?|juil(?:let)?|aug(?:ust)?|ao[uû]t|sep(?:t(?:ember)?|tembre)?|"
    r"oct(?:ober|obre)?|nov(?:ember|embre)?|dec(?:ember)?|d[ée]c(?:embre)?)\.?"
)


class DateOfBirthDetector(RegexDetector):
    """Dates of birth, but ONLY dates that the text says are birth dates.

    Redacting every date would break answers ("the invoice is due 21/11/2026"),
    and a date alone rarely identifies anyone. "DOB: 12/03/1990" does.
    """

    label = "DATE_OF_BIRTH"
    priority = 35
    pattern = re.compile(
        "|".join(
            [
                r"\b\d{1,2}[/.-]\d{1,2}[/.-](?:\d{4}|\d{2})\b",  # 28/07/1990, 28.07.90
                r"\b\d{4}-\d{2}-\d{2}(?:T[\d:.]+Z?)?(?!\d)",  # 1990-07-28[T00:00:00]
                rf"\b\d{{1,2}}(?:st|nd|rd|th|er|e)?\s+{_MONTHS}\s+\d{{2,4}}\b",  # 3rd December 1989
                rf"\b{_MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th|er|e)?,?\s+\d{{4}}\b",  # mars 22e, 2008
                rf"\b{_MONTHS}\s*/\s*\d{{2,4}}\b",  # July/92
                rf"\b{_MONTHS}\s+\d{{4}}\b",  # March 1990
            ]
        ),
        re.IGNORECASE,
    )
    _birth_context = re.compile(
        r"birth|\bdob\b|d\.o\.b|\bborn\b|birthday|n[ée](?:e|\(e\))?\s+le|naissance|anniversaire",
        re.IGNORECASE,
    )

    def detect(self, text: str) -> list[Span]:
        return [
            s
            for s in super().detect(text)
            if self._birth_context.search(_before(text, s.start, 35))
        ]


class UsernameDetector(RegexDetector):
    """@handles, and anything right after 'username:' / 'login' / 'pseudo'."""

    label = "USERNAME"
    priority = 30
    _handle = re.compile(r"(?<![\w.@])@[A-Za-z0-9_][A-Za-z0-9_.]{2,29}\b")
    _after_keyword = re.compile(
        r"(?:user\s?name|user\s?id|login|pseudo|identifiant|handle|utilisateur)"
        r"\s*(?:is|est|:|=)?\s*[*'\"]?([\w.-]{3,32})",
        re.IGNORECASE,
    )

    def detect(self, text: str) -> list[Span]:
        spans = [
            Span(m.start(), m.end(), self.label, m.group(0), 1.0, self.name)
            for m in self._handle.finditer(text)
        ]
        for m in self._after_keyword.finditer(text):
            value = m.group(1)
            # Skip plain words ("login page", "username field"): require a digit, _ or .
            if not re.search(r"[\d_.]", value):
                continue
            spans.append(Span(m.start(1), m.end(1), self.label, value, 0.9, self.name))
        return spans


def default_detectors() -> list[RegexDetector]:
    return [
        IbanDetector(),
        CreditCardDetector(),
        EmailDetector(),
        PhoneDetector(),
        IpAddressDetector(),
        DateOfBirthDetector(),
        UsernameDetector(),
    ]
