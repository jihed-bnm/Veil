"""Real-text sanity check: does veil work on text that doesn't look like ai4privacy?

The benchmark rows are synthetic and share one style. These are the kinds of messages
people actually paste into ChatGPT: support replies, HR notes, dev chatter, French and
English, Tunisian and French formats. All personal data below is invented.

Each case lists:
- must_hide: values that must not reach the LLM
- must_keep: ordinary words that must NOT be redacted (or the answer breaks)

Run:
    uv run python examples/real_text_check.py
    uv run python examples/real_text_check.py --ner-model models/veil-gliner-30k
"""

from __future__ import annotations

import argparse

from veil import Veil
from veil.detectors import GlinerDetector, default_detectors
from veil.detectors.phonelib import LibPhoneDetector

CASES: list[tuple[str, list[str], list[str]]] = [
    (
        "Hi, can you rewrite this more politely? 'Dear Mr. Karim Ben Salah, your refund of "
        "120 TND will be sent to TN59 1000 6035 1835 9847 8831 by Friday.'",
        ["Karim Ben Salah", "TN59 1000 6035 1835 9847 8831"],
        ["120 TND", "Friday"],
    ),
    (
        "Résume ce mail : Bonjour, je suis Amira Trabelsi, joignable au +216 98 765 432 ou "
        "amira.trabelsi@gmail.com. Merci de livrer au 14 rue Ibn Khaldoun, Ariana.",
        ["Amira Trabelsi", "+216 98 765 432", "amira.trabelsi@gmail.com", "14 rue Ibn Khaldoun"],
        ["Bonjour"],
    ),
    (
        "Fix this SQL: SELECT * FROM users WHERE email = 'leo.martin@outlook.fr' AND id = 4521;",
        ["leo.martin@outlook.fr"],
        ["SELECT", "4521"],
    ),
    (
        "The deadline for the Q3 report is 15/01/2027 and the meeting is on 2026-12-18 at "
        "14:00 in Paris. Can you draft an agenda?",
        [],
        ["15/01/2027", "2026-12-18", "Paris", "Q3"],
    ),
    (
        "Patient: Sophie Durand, née le 03/07/1988, tél 06 12 34 56 78. Allergie à la "
        "pénicilline. Rédige une lettre pour son médecin.",
        ["Sophie Durand", "03/07/1988", "06 12 34 56 78"],
        ["pénicilline"],
    ),
    (
        "My laptop runs Python 3.12.1 and Node 20.11.0, the server IP is 192.168.1.42 and "
        "the build failed with error 0x80070005. What's wrong?",
        ["192.168.1.42"],
        ["3.12.1", "20.11.0", "0x80070005"],
    ),
    (
        "Write a LinkedIn recommendation for my colleague Youssef Hammami who worked with me "
        "at Vermeg on the payments team. He's amazing with Apple and Google APIs.",
        ["Youssef Hammami"],
        ["Vermeg", "Apple", "Google"],
    ),
    (
        "Customer complaint from user @nour_dz99: charged twice on card 4970 1012 3456 7890, "
        "order #A-88213. Draft a reply.",
        ["nour_dz99", "4970 1012 3456 7890"],
        ["A-88213"],
    ),
    (
        "Translate to English: Salut Mehdi, c'est Inès. Mon nouveau numéro c'est le "
        "07 81 22 45 90, rappelle-moi avant jeudi.",
        ["Mehdi", "Inès", "07 81 22 45 90"],
        ["jeudi"],
    ),
    (
        "The invoice INV-2026-0042 for 3,450.00 EUR is due on December 31, 2026. "
        "Summarize the payment terms.",
        [],
        ["INV-2026-0042", "3,450.00", "December 31, 2026"],
    ),
    (
        "Contract between Acme SARL and John O'Connor, born 12 March 1979, residing at "
        "221B Baker Street, London NW1 6XE. Check the clauses for issues.",
        ["John O'Connor", "12 March 1979", "221B Baker Street"],
        ["Acme SARL"],
    ),
    (
        "In the novel, Harry meets Hermione at the station. Explain the symbolism of the "
        "train scene.",
        [],
        ["station", "train"],
    ),
]


def build(ner_model: str | None) -> Veil:
    detectors = [*default_detectors(), LibPhoneDetector(("FR", "US", "GB", "TN"))]
    if ner_model:
        ner = GlinerDetector(ner_model, threshold=0.2, dob_needs_context=True)
        ner.load()
        print(f"NER model {ner_model} on {ner.device}\n")
        detectors.append(ner)
    return Veil(detectors)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ner-model", default="urchade/gliner_multi_pii-v1")
    parser.add_argument("--no-ner", action="store_true", help="rules only")
    args = parser.parse_args()
    veil = build(None if args.no_ner else args.ner_model)

    leaks = over = hide_total = keep_total = 0
    for i, (text, must_hide, must_keep) in enumerate(CASES, 1):
        red = veil.redact(text).text
        leaked = [v for v in must_hide if v in red]
        broken = [v for v in must_keep if v not in red]
        leaks += len(leaked)
        over += len(broken)
        hide_total += len(must_hide)
        keep_total += len(must_keep)
        status = "OK" if not leaked and not broken else "!!"
        print(f"[{status}] #{i}: {red}")
        for v in leaked:
            print(f"      LEAKED:      {v}")
        for v in broken:
            print(f"      OVER-REDACTED: {v}")
    print(
        f"\nLeaked {leaks}/{hide_total} values that should be hidden, "
        f"over-redacted {over}/{keep_total} words that should stay."
    )


if __name__ == "__main__":
    main()
