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

from veil.detectors.base import Detector
from veil.entities import Span

DEFAULT_REGIONS = ("FR", "TN", "US", "GB")


def _is_ip(value: str) -> bool:
    try:
        ipaddress.IPv4Address(value.strip())
    except ValueError:
        return False
    return True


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
                if not any(span.overlaps(s) for s in spans):
                    spans.append(span)
        return sorted(spans, key=lambda s: s.start)
