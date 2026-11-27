"""Run the benchmark:

uv run python -m veil.eval                          # synthetic set, patterns only
uv run python -m veil.eval --ner                    # + GLiNER names/addresses
uv run python -m veil.eval --dataset ai4privacy     # external, real-looking data
uv run python -m veil.eval --dataset ai4privacy --ner --n 1000 --lang fr
"""

from __future__ import annotations

import argparse

from veil import Veil
from veil.detectors import GlinerDetector, default_detectors
from veil.eval.dataset import generate
from veil.eval.scorer import evaluate


def load_examples(args: argparse.Namespace) -> tuple[list, str]:
    if args.dataset == "synthetic":
        return generate(args.n or 300, args.seed), "synthetic EN/FR/TN set"
    from veil.eval.external import DATASET, load_ai4privacy

    langs = tuple(code.strip() for code in args.lang.split(","))
    print(f"Streaming a sample of {DATASET} ({', '.join(langs)})...")
    examples = load_ai4privacy(args.n or 500, args.seed, langs)
    return examples, f"{DATASET}, {len(examples)} examples, languages: {', '.join(langs)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark veil's detectors.")
    parser.add_argument("--dataset", choices=["synthetic", "ai4privacy"], default="synthetic")
    parser.add_argument("--n", type=int, help="number of examples (default 300 / 500)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lang", default="en,fr", help="ai4privacy languages, comma-separated")
    parser.add_argument("--ner", action="store_true", help="add the GLiNER detector")
    parser.add_argument(
        "--errors", type=int, default=0, metavar="K", help="show K examples of each error type"
    )
    parser.add_argument(
        "--sweep", metavar="T1,T2,...", help="compare GLiNER thresholds (implies --ner)"
    )
    parser.add_argument("--plot", metavar="FILE.png", help="with --sweep: save a chart")
    parser.add_argument("--threshold", type=float, default=0.3, help="NER confidence cut-off")
    args = parser.parse_args()

    examples, source = load_examples(args)

    if args.sweep:
        from veil.eval import sweep as sw

        thresholds = [float(t) for t in args.sweep.split(",")]
        print("Loading NER model and running it once at the lowest threshold...")
        points, per_example = sw.sweep(examples, thresholds)
        print(f"\n### veil threshold sweep\n\n_Data: {source}_\n")
        print(sw.to_markdown(points))
        print(f"\n_Detection speed: {1000 * per_example:.0f} ms per example._")
        if args.plot:
            sw.plot(points, args.plot)
            print(f"\nChart saved to {args.plot}")
        return

    detectors = default_detectors()
    name = "patterns only"
    if args.ner:
        ner = GlinerDetector(threshold=args.threshold)
        print("Loading NER model (downloads ~1GB the first time, then loads from cache)...")
        ner.load()
        detectors.append(ner)
        name = f"patterns + GLiNER (threshold {args.threshold})"

    report = evaluate(Veil(detectors), examples)
    print(f"\n### veil benchmark: {name}\n\n_Data: {source}_\n")
    print(report.to_markdown())
    if args.errors:
        print(report.errors_markdown(args.errors))


if __name__ == "__main__":
    main()
