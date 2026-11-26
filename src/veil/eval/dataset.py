"""A synthetic, labeled benchmark dataset.

Each example is a sentence with personal data planted at known positions, so we
know the right answer ("gold spans") and can score detectors against it.
It mixes English, French and Tunisian contexts, and includes *hard negatives*:
sentences with things that look like PII but aren't (invalid IBANs, order
numbers, version strings, company and city names). Those catch over-redaction.

Synthetic data is a starting point, not the final word: real messy text will
score lower. The benchmark is for comparing detectors and catching regressions.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from veil.detectors.patterns import luhn_valid


@dataclass
class GoldSpan:
    start: int
    end: int
    label: str
    # False for PII types veil doesn't try to detect yet (passwords, ID numbers...).
    # They're scored separately so the main numbers stay fair, but still reported.
    in_scope: bool = True


@dataclass
class Example:
    text: str
    spans: list[GoldSpan] = field(default_factory=list)


FIRST = [
    "Sarah",
    "Karim",
    "Amira",
    "Lucas",
    "Yasmine",
    "John",
    "Mohamed",
    "Chloé",
    "Inès",
    "Thomas",
    "Rania",
    "Hugo",
    "Fatma",
    "Emma",
    "Youssef",
    "Léa",
]
LAST = [
    "Martin",
    "Ben Ali",
    "Trabelsi",
    "Dubois",
    "Haddad",
    "Smith",
    "Ben Salah",
    "Lefèvre",
    "Gharbi",
    "Bernard",
    "Jlassi",
    "Moreau",
    "Mansour",
    "Garcia",
]
STREETS = [
    "rue de Rivoli",
    "avenue Habib Bourguiba",
    "Baker Street",
    "boulevard Haussmann",
    "rue de Marseille",
    "avenue de la Liberté",
    "Main Street",
    "rue Charles de Gaulle",
]
DOMAINS = ["gmail.com", "outlook.fr", "yahoo.fr", "topnet.tn", "company.io", "orange.fr"]

TEMPLATES = [
    "Please refund {PERSON} at {EMAIL}, IBAN {IBAN}.",
    "Customer {PERSON} called from {PHONE} about a late delivery.",
    "Merci de contacter {PERSON} au {PHONE} ou par mail : {EMAIL}.",
    "Le virement de 250 EUR vers {IBAN} a été validé pour {PERSON}.",
    "Ship the order to {PERSON}, {ADDRESS}, before Friday.",
    "Adresse de livraison : {ADDRESS}. Destinataire : {PERSON}.",
    "Card {CARD} was declined for {EMAIL}.",
    "Suspicious login for {EMAIL} from {IP} at 03:12.",
    "{PERSON} asked us to update the phone number to {PHONE}.",
    "Bonjour, je suis {PERSON}, ma carte {CARD} a été débitée deux fois.",
    "Forward the contract to {EMAIL} and cc {EMAIL2}.",
    "Résumé : {PERSON} ({EMAIL}) habite au {ADDRESS} et joignable au {PHONE}.",
]

NEGATIVES = [
    "Order 4111111111111112 shipped yesterday.",  # fails Luhn
    "Reference FR76 3000 6000 0112 3456 7890 188 is not a valid account.",  # bad checksum
    "We released version 1.2.3.4 of the app, see build 999.1.2.3.",
    "Apple and Microsoft opened new offices in Paris and Tunis.",
    "The meeting is in room 0612 at 10:30 on 12/05/2026.",
    "Ticket 2026-11-26-0042 was closed by the support team.",
    "Le chiffre d'affaires a progressé de 12 % au troisième trimestre.",
    "Our API handles 15000 requests per second on 8 servers.",
    "Rendez-vous gare de Lyon, quai 7, à 14h.",
    "The invoice total is 1234.56 EUR, due in 30 days.",
]


def _iban_fr(rng: random.Random) -> str:
    bban = "".join(rng.choice("0123456789") for _ in range(23))
    numeric = "".join(str(int(c, 36)) for c in bban + "FR00")
    check = 98 - int(numeric) % 97
    compact = f"FR{check:02d}{bban}"
    return " ".join(compact[i : i + 4] for i in range(0, len(compact), 4))


def _card(rng: random.Random) -> str:
    while True:
        digits = "4" + "".join(rng.choice("0123456789") for _ in range(15))
        if luhn_valid(digits):
            return " ".join(digits[i : i + 4] for i in range(0, 16, 4))


def _phone(rng: random.Random) -> str:
    d = lambda n: "".join(rng.choice("0123456789") for _ in range(n))  # noqa: E731
    return rng.choice(
        [
            f"06 {d(2)} {d(2)} {d(2)} {d(2)}",
            f"+33 7 {d(2)} {d(2)} {d(2)} {d(2)}",
            f"+216 {rng.choice('2459')}{d(1)} {d(3)} {d(3)}",
            f"0{rng.choice('123459')}{d(8)}",
        ]
    )


def _email(rng: random.Random, person: str) -> str:
    parts = re.sub(r"[^a-z ]", "", person.lower().replace("é", "e").replace("è", "e")).split()
    sep = rng.choice([".", "_", ""])
    return f"{sep.join(parts)}{rng.choice(['', str(rng.randint(1, 99))])}@{rng.choice(DOMAINS)}"


def _fill(template: str, rng: random.Random) -> Example:
    person = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    values = {
        "PERSON": person,
        "EMAIL": _email(rng, person),
        "EMAIL2": _email(rng, f"{rng.choice(FIRST)} {rng.choice(LAST)}"),
        "IBAN": _iban_fr(rng),
        "CARD": _card(rng),
        "PHONE": _phone(rng),
        "IP": ".".join(str(rng.randint(1, 254)) for _ in range(4)),
        "ADDRESS": f"{rng.randint(1, 180)} {rng.choice(STREETS)}",
    }
    labels = {"EMAIL2": "EMAIL", "CARD": "CREDIT_CARD", "IP": "IP_ADDRESS"}
    text, spans, cursor = "", [], 0
    for m in re.finditer(r"\{(\w+)\}", template):
        text += template[cursor : m.start()]
        slot = m.group(1)
        value = values[slot]
        spans.append(GoldSpan(len(text), len(text) + len(value), labels.get(slot, slot)))
        text += value
        cursor = m.end()
    text += template[cursor:]
    return Example(text, spans)


def generate(n: int = 300, seed: int = 0, negative_ratio: float = 0.2) -> list[Example]:
    rng = random.Random(seed)
    examples = []
    for _ in range(n):
        if rng.random() < negative_ratio:
            examples.append(Example(rng.choice(NEGATIVES)))
        else:
            examples.append(_fill(rng.choice(TEMPLATES), rng))
    return examples
