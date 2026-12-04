"""Threshold sweep: how should GLiNER's confidence cut-off be set?

Every model prediction comes with a confidence score. The threshold decides which
ones we trust:
- low threshold  -> catch more PII (recall up), but more junk (precision down)
- high threshold -> fewer false alarms, but more leaks

Instead of guessing "0.5", we measure every option and choose with data.

The trick: run the model ONCE at the lowest threshold, keep every span with its
score, then re-filter for each higher threshold. GLiNER picks non-overlapping
spans greedily by score, so "spans >= t from the low run" is exactly what a run at
threshold t would return. Same answer, a fraction of the compute.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from veil.detectors import GlinerDetector, default_detectors
from veil.engine import resolve_overlaps
from veil.entities import Span
from veil.eval.dataset import Example
from veil.eval.scorer import Report, score

# The labels the threshold actually affects: everything the model can emit. The
# fine-tuned model also predicts phones and dates of birth, so those are tuned too.
FOCUS = ("PERSON", "ADDRESS", "USERNAME", "PHONE", "DATE_OF_BIRTH")


@dataclass
class SweepPoint:
    threshold: float
    report: Report


def sweep(
    examples: list[Example],
    thresholds: list[float],
    ner: GlinerDetector | None = None,
    patterns: list | None = None,
) -> tuple[list[SweepPoint], list[float]]:
    """`patterns`: the rule detectors to fuse with (default: the built-in set).

    Pass the same ones the benchmark uses (e.g. with libphonenumber), or the tuned
    thresholds won't match what the benchmark and proxy actually run.
    """
    thresholds = sorted(thresholds)
    patterns = default_detectors() if patterns is None else patterns
    ner = ner or GlinerDetector()
    ner.threshold, ner.thresholds = thresholds[0], {}  # one run at the lowest cut-off
    ner.load()
    print(f"NER model running on: {ner.device}")
    priorities = {d.name: d.priority for d in [*patterns, ner]}

    ner.detect("Warm-up: Sarah Martin lives at 12 rue de Rivoli")
    pattern_spans, ner_spans, latencies = [], [], []
    for ex in examples:
        started = time.perf_counter()
        pattern_spans.append([s for d in patterns for s in d.detect(ex.text)])
        ner_spans.append(ner.detect(ex.text))
        latencies.append(1000 * (time.perf_counter() - started))

    points = []
    for t in thresholds:
        predictions: list[list[Span]] = [
            resolve_overlaps(p + [s for s in n if s.score >= t], priorities)
            for p, n in zip(pattern_spans, ner_spans, strict=True)
        ]
        points.append(SweepPoint(t, score(examples, predictions)))
    return points, latencies


def recommend(
    points: list[SweepPoint], min_precision: float = 0.80, labels: tuple[str, ...] = FOCUS
) -> dict[str, tuple[float, float, float, str]]:
    """Per type: the threshold with the highest recall whose precision is >= min_precision.

    A privacy tool should catch as much as possible, as long as redactions stay mostly
    right. If no threshold reaches the precision floor, take the most precise one and say so.
    Ties on recall go to the higher threshold (same catch, fewer false alarms).
    Returns label -> (threshold, precision, recall, note).
    """
    out = {}
    for label in labels:
        rows = [
            (p.threshold, p.report.per_label[label]) for p in points if label in p.report.per_label
        ]
        if not rows:
            continue
        ok = [(t, s) for t, s in rows if s.precision >= min_precision]
        if ok:
            t, s = max(ok, key=lambda r: (r[1].recall, r[0]))
            note = f"max recall with precision >= {min_precision:.2f}"
        else:
            t, s = max(rows, key=lambda r: (r[1].precision, r[1].recall))
            note = f"no threshold reaches precision {min_precision:.2f}: most precise"
        out[label] = (t, s.precision, s.recall, note)
    return out


def recommendation_markdown(rec: dict[str, tuple[float, float, float, str]]) -> str:
    rows = ["| Type | Threshold | Precision | Recall | Rule |", "|---|---:|---:|---:|---|"]
    for label, (t, p, r, note) in rec.items():
        rows.append(f"| {label} | {t:.2f} | {p:.2f} | {r:.2f} | {note} |")
    spec = ",".join(f"{label}={t:g}" for label, (t, *_rest) in rec.items())
    rows += [
        "",
        f"Apply in the benchmark: `--thresholds {spec}`",
        f"Apply in the proxy: `VEIL_NER_THRESHOLDS={spec}`",
        "",
        "_Each type is tuned on its own here; the fused result can differ slightly because types",
        "compete for overlapping text. Re-run with `--thresholds` to confirm._",
    ]
    return "\n".join(rows)


def to_markdown(points: list[SweepPoint]) -> str:
    head = "| Threshold | Precision | Recall | F1 | Leak rate |"
    sep = "|---:|---:|---:|---:|---:|"
    for label in FOCUS:
        head += f" {label} P / R |"
        sep += "---:|"
    rows = [head, sep]
    best_f1 = max(points, key=lambda p: p.report.total.f1).threshold
    least_leak = min(points, key=lambda p: (p.report.leak_rate, -p.threshold)).threshold
    for p in points:
        t, r = p.report.total, p.report
        mark = []
        if p.threshold == best_f1:
            mark.append("best F1")
        if p.threshold == least_leak:
            mark.append("fewest leaks")
        label = f"{p.threshold:.2f}" + (f" ({', '.join(mark)})" if mark else "")
        row = f"| {label} | {t.precision:.3f} | {t.recall:.3f} | {t.f1:.3f} | {r.leak_rate:.1%} |"
        for name in FOCUS:
            s = r.per_label.get(name)
            row += f" {s.precision:.2f} / {s.recall:.2f} |" if s else " — |"
        rows.append(row)
    return "\n".join(rows)


def plot(points: list[SweepPoint], path: str) -> None:
    """Precision-recall curve, one dot per threshold. Needs matplotlib (veil[bench])."""
    import matplotlib

    matplotlib.use("Agg")  # no window, just write the file
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    recalls = [p.report.total.recall for p in points]
    precisions = [p.report.total.precision for p in points]
    ax1.plot(recalls, precisions, marker="o", color="#2a6fdb")
    for p, x, y in zip(points, recalls, precisions, strict=True):
        ax1.annotate(f"{p.threshold:.2f}", (x, y), textcoords="offset points", xytext=(6, 4))
    ax1.set_xlabel("Recall (share of PII caught)")
    ax1.set_ylabel("Precision (share of redactions that were PII)")
    ax1.set_title("All PII types: precision vs recall by threshold")
    ax1.grid(alpha=0.3)

    xs = [p.threshold for p in points]
    for name, color in zip(
        FOCUS, ("#2a6fdb", "#e07b39", "#3a9e5f", "#8e44ad", "#c0392b"), strict=True
    ):
        if not any(name in p.report.per_label for p in points):
            continue  # type absent from this data: don't draw a fake flat line at 0
        f1 = [p.report.per_label[name].f1 if name in p.report.per_label else 0 for p in points]
        ax2.plot(xs, f1, marker="o", label=name, color=color)
    ax2.plot(xs, [p.report.leak_rate for p in points], "k--", marker="x", label="leak rate (all)")
    ax2.set_xlabel("GLiNER threshold")
    ax2.set_ylabel("F1  /  leak rate")
    ax2.set_title("Per-type F1 and overall leak rate")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
