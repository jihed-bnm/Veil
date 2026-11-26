"""Run the benchmark:

uv run python -m veil.eval            # pattern detectors only
uv run python -m veil.eval --ner      # + GLiNER names/addresses (needs veil[ner])
"""

from __future__ import annotations

import argparse

from veil import Veil
from veil.detectors import GlinerDetector, default_detectors
from veil.eval.dataset import generate
from veil.eval.scorer import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark veil's detectors.")
    parser.add_argument("--n", type=int, default=300, help="number of examples")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ner", action="store_true", help="add the GLiNER detector")
    parser.add_argument("--threshold", type=float, default=0.5, help="NER confidence cut-off")
    args = parser.parse_args()

    detectors = default_detectors()
    name = "patterns only"
    if args.ner:
        ner = GlinerDetector(threshold=args.threshold)
        print("Loading NER model (downloads ~1GB the first time, then loads from cache)...")
        ner.load()
        detectors.append(ner)
        name = f"patterns + GLiNER (threshold {args.threshold})"

    report = evaluate(Veil(detectors), generate(args.n, args.seed))
    print(f"\n### veil benchmark: {name}\n")
    print(report.to_markdown())


if __name__ == "__main__":
    main()
