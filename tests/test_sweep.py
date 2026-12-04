"""The sweep's shortcut (run once at the lowest threshold, filter afterwards) must
give exactly the same numbers as running the detector at each threshold."""

import re

from veil import Veil
from veil.detectors import GlinerDetector, default_detectors
from veil.eval.dataset import Example, GoldSpan
from veil.eval.scorer import evaluate
from veil.eval.sweep import plot, sweep, to_markdown


class ScoredFake:
    """Fake GLiNER where each entity has its own confidence."""

    def __init__(self, entities):  # surface -> (label, score)
        self.entities = entities

    def predict_entities(self, text, labels, threshold=0.5):
        out = []
        for surface, (label, sc) in self.entities.items():
            for m in re.finditer(re.escape(surface), text):
                if sc >= threshold:
                    out.append({"start": m.start(), "end": m.end(), "label": label, "score": sc})
        return out


ENTITIES = {
    "Sarah Martin": ("person", 0.9),
    "Karim": ("person", 0.45),  # only caught at low thresholds
    "Apple": ("person", 0.35),  # junk, only at the lowest threshold
    "12 rue de Rivoli": ("street address", 0.65),
}

EXAMPLES = [
    Example(
        "Sarah Martin lives at 12 rue de Rivoli",
        [GoldSpan(0, 12, "PERSON"), GoldSpan(22, 38, "ADDRESS")],
    ),
    Example(
        "Karim bought an Apple laptop, mail k@x.com",
        [GoldSpan(0, 5, "PERSON"), GoldSpan(35, 42, "EMAIL")],
    ),
]


def test_sweep_matches_running_each_threshold_separately():
    thresholds = [0.3, 0.4, 0.5, 0.7]
    points, _ = sweep(EXAMPLES, thresholds, ner=GlinerDetector(model=ScoredFake(ENTITIES)))
    for point in points:
        direct = GlinerDetector(model=ScoredFake(ENTITIES), threshold=point.threshold)
        expected = evaluate(Veil([*default_detectors(), direct]), EXAMPLES)
        assert point.report.total == expected.total, point.threshold
        assert point.report.leaked == expected.leaked


def test_tradeoff_shows_up():
    points, _ = sweep(EXAMPLES, [0.3, 0.5, 0.7], ner=GlinerDetector(model=ScoredFake(ENTITIES)))
    low, mid, high = (p.report for p in points)
    assert low.total.recall >= mid.total.recall >= high.total.recall
    assert low.total.precision < mid.total.precision  # "Apple" only gets in at 0.3


def test_markdown_and_plot(tmp_path):
    points, _ = sweep(EXAMPLES, [0.3, 0.5, 0.7], ner=GlinerDetector(model=ScoredFake(ENTITIES)))
    md = to_markdown(points)
    assert "best F1" in md and "fewest leaks" in md
    out = tmp_path / "sweep.png"
    plot(points, str(out))
    assert out.stat().st_size > 10_000


def test_recommend_picks_max_recall_above_precision_floor():
    from veil.eval.sweep import recommend

    points, _ = sweep(
        EXAMPLES, [0.3, 0.4, 0.5, 0.7], ner=GlinerDetector(model=ScoredFake(ENTITIES))
    )
    rec = recommend(points, min_precision=0.8)
    t, p, r, _ = rec["PERSON"]
    assert t == 0.4 and p == 1.0 and r == 1.0  # 0.3 lets "Apple" in (precision 0.67)
    assert rec["ADDRESS"][0] == 0.5  # recall ties at 1.0 up to 0.5: prefer the higher cut-off


def test_latency_percentiles():
    from veil.eval.scorer import latency_summary, percentile

    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == 50 and percentile(values, 95) == 95
    assert "p95 95.0 ms" in latency_summary(values)


def test_sweep_uses_the_given_rule_detectors():
    # The benchmark adds libphonenumber with --phonelib; the sweep must fuse with the same
    # rules, or its threshold picks won't match what the benchmark and proxy actually run.
    def fake():
        return GlinerDetector(model=ScoredFake(ENTITIES))

    with_rules, _ = sweep(EXAMPLES, [0.5], ner=fake())
    no_rules, _ = sweep(EXAMPLES, [0.5], ner=fake(), patterns=[])
    assert with_rules[0].report.per_label["EMAIL"].recall == 1.0  # the email regex ran
    assert no_rules[0].report.per_label["EMAIL"].recall == 0.0  # it didn't
