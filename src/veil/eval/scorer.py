"""Score a Veil configuration against labeled examples.

Three numbers matter, per data type:
- precision: of what we redacted, how much was really PII?  (low = over-redaction,
  answers get broken)
- recall: of the real PII, how much did we catch?  (low = privacy leaks)
- F1: the balance of the two

Plus one privacy-first number:
- leak rate: share of real PII values that no detector covered at all,
  even with the wrong label. For a privacy tool this matters most:
  calling an IBAN a "PHONE" is a labeling bug; missing it is a data leak.

A prediction counts as correct if it overlaps a gold span with the same label
("partial match"). Exact boundaries matter less here than coverage.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

from veil import Veil
from veil.eval.dataset import Example


@dataclass
class LabelScore:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


@dataclass
class Report:
    per_label: dict[str, LabelScore] = field(default_factory=lambda: defaultdict(LabelScore))
    gold_total: int = 0
    leaked: int = 0
    false_alarms_on_negatives: int = 0
    negatives: int = 0
    examples: int = 0
    seconds: float = 0.0

    @property
    def leak_rate(self) -> float:
        return self.leaked / self.gold_total if self.gold_total else 0.0

    def to_markdown(self) -> str:
        rows = [
            "| Type | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
        for label in sorted(self.per_label):
            s = self.per_label[label]
            rows.append(
                f"| {label} | {s.precision:.2f} | {s.recall:.2f} | {s.f1:.2f} | {s.tp + s.fn} |"
            )
        total = LabelScore(
            sum(s.tp for s in self.per_label.values()),
            sum(s.fp for s in self.per_label.values()),
            sum(s.fn for s in self.per_label.values()),
        )
        rows.append(
            f"| **All** | **{total.precision:.2f}** | **{total.recall:.2f}** | "
            f"**{total.f1:.2f}** | **{total.tp + total.fn}** |"
        )
        ms = 1000 * self.seconds / max(self.examples, 1)
        rows += [
            "",
            f"- **Leak rate:** {self.leak_rate:.1%} of PII values not covered at all "
            f"({self.leaked}/{self.gold_total})",
            f"- **False alarms on hard negatives:** {self.false_alarms_on_negatives} "
            f"in {self.negatives} PII-free sentences",
            f"- **Speed:** {ms:.1f} ms per example ({self.examples} examples)",
        ]
        return "\n".join(rows)


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def evaluate(veil: Veil, examples: list[Example]) -> Report:
    report = Report(examples=len(examples))
    started = time.perf_counter()
    for ex in examples:
        predicted = veil.scan(ex.text)
        if not ex.spans:
            report.negatives += 1
            report.false_alarms_on_negatives += len(predicted)

        matched_pred: set[int] = set()
        for gold in ex.spans:
            report.gold_total += 1
            covered = False
            hit = None
            for i, p in enumerate(predicted):
                if _overlaps(gold.start, gold.end, p.start, p.end):
                    covered = True
                    if p.label == gold.label and i not in matched_pred:
                        hit = i
                        break
            if not covered:
                report.leaked += 1
            if hit is None:
                report.per_label[gold.label].fn += 1
            else:
                matched_pred.add(hit)
                report.per_label[gold.label].tp += 1

        for i, p in enumerate(predicted):
            if i not in matched_pred:
                report.per_label[p.label].fp += 1
    report.seconds = time.perf_counter() - started
    return report
