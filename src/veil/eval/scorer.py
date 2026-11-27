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

Recall comes with a 95% Wilson confidence interval: with 21 examples, "1.00"
really means "somewhere between ~0.85 and 1.00". Small samples, wide ranges.

Gold spans marked out-of-scope (PII types veil doesn't target yet, like
passwords or ID numbers) are kept out of the main table, and predictions that
land on them aren't counted as false alarms. Their coverage is reported apart.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field

from veil import Veil
from veil.entities import Span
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

    def recall_interval(self, z: float = 1.96) -> tuple[float, float]:
        """95% Wilson score interval for recall (well-behaved even at 0% or 100%)."""
        n = self.tp + self.fn
        if n == 0:
            return (0.0, 1.0)
        p = self.tp / n
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return (max(0.0, centre - margin), min(1.0, centre + margin))


@dataclass
class Report:
    per_label: dict[str, LabelScore] = field(default_factory=lambda: defaultdict(LabelScore))
    gold_total: int = 0
    leaked: int = 0
    false_alarms_on_negatives: int = 0
    negatives: int = 0
    examples: int = 0
    seconds: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)  # per example
    # label -> examples of misses / false alarms, for error analysis
    misses: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    false_alarms: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    # out-of-scope types: label -> [covered, total]
    out_of_scope: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))

    @property
    def total(self) -> LabelScore:
        return LabelScore(
            sum(s.tp for s in self.per_label.values()),
            sum(s.fp for s in self.per_label.values()),
            sum(s.fn for s in self.per_label.values()),
        )

    @property
    def leak_rate(self) -> float:
        return self.leaked / self.gold_total if self.gold_total else 0.0

    def errors_markdown(self, limit: int = 5) -> str:
        """Concrete examples of what went wrong. Error analysis beats guessing."""
        out = ["", "### Error analysis", ""]
        for title, bucket in (("Missed", self.misses), ("False alarms", self.false_alarms)):
            for label in sorted(bucket):
                out.append(f"**{title}: {label}** ({len(bucket[label])} total)")
                out += [f"- `{snippet}`" for snippet in bucket[label][:limit]]
                out.append("")
        return "\n".join(out)

    def to_markdown(self) -> str:
        rows = [
            "| Type | Precision | Recall (95% CI) | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
        for label in sorted(self.per_label):
            s = self.per_label[label]
            if s.tp + s.fn == 0:  # nothing of this type in the data: only false alarms exist
                rows.append(f"| {label} | — ({s.fp} false alarms) | — | — | 0 |")
                continue
            lo, hi = s.recall_interval()
            rows.append(
                f"| {label} | {s.precision:.2f} | {s.recall:.2f} ({lo:.2f}-{hi:.2f}) | "
                f"{s.f1:.2f} | {s.tp + s.fn} |"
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
        rows += [
            "",
            f"- **Leak rate:** {self.leak_rate:.1%} of PII values not covered at all "
            f"({self.leaked}/{self.gold_total})",
            f"- **False alarms on hard negatives:** {self.false_alarms_on_negatives} "
            f"in {self.negatives} PII-free sentences",
            f"- **Speed:** {latency_summary(self.latencies_ms)} ({self.examples} examples)",
        ]
        if self.out_of_scope:
            rows += [
                "",
                "**Not targeted yet** (share caught anyway by other detectors):",
                "",
                "| Type | Covered | Support |",
                "|---|---:|---:|",
            ]
            for label, (covered, total_n) in sorted(
                self.out_of_scope.items(), key=lambda kv: -kv[1][1]
            ):
                rows.append(f"| {label} | {covered / total_n:.2f} | {total_n} |")
        return "\n".join(rows)


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile: p95 = the time 95% of requests stay under."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def latency_summary(latencies_ms: list[float]) -> str:
    if not latencies_ms:
        return "n/a"
    mean = sum(latencies_ms) / len(latencies_ms)
    return (
        f"mean {mean:.1f} ms, p50 {percentile(latencies_ms, 50):.1f} ms, "
        f"p95 {percentile(latencies_ms, 95):.1f} ms per example"
    )


def _context(text: str, start: int, end: int, width: int = 30) -> str:
    """'...text before [[THE SPAN]] text after...' on one line."""
    before = text[max(0, start - width) : start]
    after = text[end : end + width]
    return f"…{before}[[{text[start:end]}]]{after}…".replace("\n", " ").replace("`", "'")


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def evaluate(veil: Veil, examples: list[Example]) -> Report:
    veil.scan("Warm-up: Sarah Martin, sarah@example.com")  # first call pays model/GPU setup
    predictions, latencies = [], []
    for ex in examples:
        started = time.perf_counter()
        predictions.append(veil.scan(ex.text))
        latencies.append(1000 * (time.perf_counter() - started))
    report = score(examples, predictions)
    report.latencies_ms = latencies
    report.seconds = sum(latencies) / 1000
    return report


def score(examples: list[Example], predictions: list[list[Span]]) -> Report:
    """Compare predictions with gold labels. Separate from detection, so the same
    predictions can be re-scored many ways (e.g. at several thresholds)."""
    report = Report(examples=len(examples))
    for ex, predicted in zip(examples, predictions, strict=True):
        if not ex.spans:
            report.negatives += 1
            report.false_alarms_on_negatives += len(predicted)

        matched_pred: set[int] = set()
        excused: set[int] = set()  # predictions landing on out-of-scope PII: not false alarms
        for gold in ex.spans:
            if not gold.in_scope:
                hits = [
                    i
                    for i, p in enumerate(predicted)
                    if _overlaps(gold.start, gold.end, p.start, p.end)
                ]
                excused.update(hits)
                entry = report.out_of_scope[gold.label]
                entry[0] += bool(hits)
                entry[1] += 1
                continue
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
                report.misses[gold.label].append(_context(ex.text, gold.start, gold.end))
            else:
                matched_pred.add(hit)
                report.per_label[gold.label].tp += 1

        for i, p in enumerate(predicted):
            if i not in matched_pred and i not in excused:
                report.per_label[p.label].fp += 1
                report.false_alarms[p.label].append(_context(ex.text, p.start, p.end))
    return report
