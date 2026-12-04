"""Phone numbers via libphonenumber (Google's phone metadata, Python port).

Our regex PhoneDetector knows a few formats. libphonenumber knows the real numbering
plan of every country: which lengths and prefixes exist, so "(415) 555-2671" is
valid in the US and "0142.08.003.0945" is valid nowhere.

Numbers written without a country code (06 12 34 56 78) are ambiguous, so they are
parsed against a list of likely regions. Each extra region catches more but also
risks more false alarms (Tunisia uses 8-digit numbers, so many 8-digit IDs look
valid there). That's a tradeoff to measure, not assume.

Install with:  pip install "veil[phone]"
"""

from __future__ import annotations

import ipaddress
import re

from veil.detectors.base import Detector
from veil.entities import Span

# Tunisia (8-digit numbers) left out by default: on dev it cost 6 points of precision
# for 1 point of recall. Tunisian numbers with +216 are still caught by PhoneDetector,
# and local 8-digit ones are caught there when phone words surround them.
DEFAULT_REGIONS = ("FR", "US", "GB")


def _is_ip(value: str) -> bool:
    try:
        ipaddress.IPv4Address(value.strip())
    except ValueError:
        return False
    return True


# Dates parse as valid numbers in some regions: "2026-12-18" is a valid Tunisian number.
_DATE = re.compile(
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"  # 2026-12-18
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"  # 18/12/2026, 18-12-26, 18.12.2026
)


def _is_date(value: str) -> bool:
    return bool(_DATE.fullmatch(value.strip()))


def _inside_code(text: str, start: int) -> bool:
    """True when the number is glued to letters before it: 'DOC-2012...', 'ID7712...'."""
    before = text[max(0, start - 2) : start]
    return bool(before) and (before[-1].isalnum() or (before[-1] == "-" and before[:1].isalpha()))


class LibPhoneDetector(Detector):
    label = "PHONE"
    priority = 45  # above the regex PhoneDetector (40): validated against real numbering plans

    def __init__(self, regions: tuple[str, ...] = DEFAULT_REGIONS) -> None:
        try:
            import phonenumbers
        except ImportError as exc:
            raise ImportError('Phone parsing needs: pip install "veil[phone]"') from exc
        self._lib = phonenumbers
        self.regions = regions

    def detect(self, text: str) -> list[Span]:
        spans: list[Span] = []
        lib = self._lib
        for region in self.regions:
            for match in lib.PhoneNumberMatcher(text, region, leniency=lib.Leniency.VALID):
                span = Span(match.start, match.end, self.label, match.raw_string, 1.0, self.name)
                if _is_ip(match.raw_string):
                    continue  # "40.57.159.180" parses as a valid number in some regions
                if _is_date(match.raw_string):
                    continue  # "2026-12-18" is a date, even where it dials
                if _inside_code(text, match.start):
                    continue  # "FILE-201206-7494" is a document code, not a US number
                if not any(span.overlaps(s) for s in spans):
                    spans.append(span)
        return sorted(spans, key=lambda s: s.start)
