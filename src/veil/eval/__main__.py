"""Run the benchmark.

uv run python -m veil.eval                                    # synthetic set, patterns only
uv run python -m veil.eval --ner                              # + GLiNER names/addresses
uv run python -m veil.eval --dataset ai4privacy --ner         # DEV set: tune here
uv run python -m veil.eval --dataset ai4privacy --sweep 0.1,0.2,0.3,0.4,0.5,0.6
uv run python -m veil.eval --dataset ai4privacy --ner --thresholds PERSON=0.4,ADDRESS=0.3
uv run python -m veil.eval --dataset ai4privacy --ner --phonelib
uv run python -m veil.eval --dataset ai4privacy --split test --ner   # final numbers only
"""

from __future__ import annotations

import argparse

from veil import Veil
from veil.detectors import GlinerDetector, default_detectors
from veil.detectors.ner import DEFAULT_MODEL, parse_thresholds
from veil.eval.dataset import generate
from veil.eval.scorer import evaluate, latency_summary


def load_examples(args: argparse.Namespace) -> tuple[list, str]:
    if args.dataset == "synthetic":
        return generate(args.n or 300, args.seed), "synthetic EN/FR/TN set"
    from veil.eval.external import DATASET, SPLITS, load_ai4privacy

    langs = tuple(code.strip() for code in args.lang.split(","))
    hf_split = SPLITS[args.split][0]
    if args.split == "test":
        print("TEST SET: for final reporting only. Don't tune anything on these numbers.")
    print(f"Streaming the {args.split} set ({DATASET} '{hf_split}' split, {', '.join(langs)})...")
    examples = load_ai4privacy(args.n, args.seed, langs, args.split)
    source = (
        f"{DATASET}, {args.split} set ('{hf_split}' split), {len(examples)} examples, "
        f"seed {args.seed}, languages: {', '.join(langs)}"
    )
    return examples, source


def build_detectors(args: argparse.Namespace) -> tuple[list, str]:
    detectors = default_detectors()
    parts = ["patterns"]
    if args.phonelib:
        from veil.detectors.phonelib import LibPhoneDetector

        regions = tuple(r.strip().upper() for r in args.phone_regions.split(","))
        detectors.append(LibPhoneDetector(regions))
        parts.append(f"libphonenumber ({','.join(regions)})")
    if args.ner:
        per_type = parse_thresholds(args.thresholds) if args.thresholds else {}
        ner = GlinerDetector(
            args.ner_model,
            threshold=args.threshold,
            device=args.device,
            thresholds=per_type,
            dob_needs_context=args.dob_context,
        )
        print("Loading NER model (downloads ~1GB the first time, then loads from cache)...")
        ner.load()
        print(f"NER model running on: {ner.device}")
        detectors.append(ner)
        cut = f"threshold {args.threshold}" + (f", per type {args.thresholds}" if per_type else "")
        dob = ", DOB needs context" if args.dob_context else ""
        parts.append(f"GLiNER {args.ner_model} ({cut}{dob}, {ner.device})")
    return detectors, " + ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark veil's detectors.")
    parser.add_argument("--dataset", choices=["synthetic", "ai4privacy"], default="synthetic")
    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default="dev",
        help="ai4privacy: dev (tune here, 2000 ex.) or test (final numbers only, 5000 ex.)",
    )
    parser.add_argument("--n", type=int, help="number of examples (default 300 / 2000 / 5000)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lang", default="en,fr", help="ai4privacy languages, comma-separated")
    parser.add_argument("--ner", action="store_true", help="add the GLiNER detector")
    parser.add_argument("--threshold", type=float, default=0.3, help="default NER cut-off")
    parser.add_argument(
        "--thresholds", metavar="LABEL=T,...", help="per-type NER cut-offs, e.g. PERSON=0.4"
    )
    parser.add_argument("--device", default="auto", help="NER device: auto / cuda / cpu")
    parser.add_argument(
        "--ner-model",
        default=DEFAULT_MODEL,
        help="GLiNER model id or local folder (e.g. models/veil-gliner-ft)",
    )
    parser.add_argument(
        "--phonelib", action="store_true", help="add the libphonenumber phone detector"
    )
    parser.add_argument(
        "--dob-context",
        action="store_true",
        help="keep the model's dates of birth only next to birth words",
    )
    parser.add_argument(
        "--phone-regions", default="FR,US,GB", help="with --phonelib: regions to try"
    )
    parser.add_argument(
        "--errors", type=int, default=0, metavar="K", help="show K examples of each error type"
    )
    parser.add_argument(
        "--sweep", metavar="T1,T2,...", help="compare GLiNER thresholds (implies --ner)"
    )
    parser.add_argument("--plot", metavar="FILE.png", help="with --sweep: save a chart")
    parser.add_argument(
        "--min-precision",
        type=float,
        default=0.80,
        help="with --sweep: precision floor for the per-type threshold picks",
    )
    args = parser.parse_args()

    examples, source = load_examples(args)

    if args.sweep:
        from veil.eval import sweep as sw

        thresholds = [float(t) for t in args.sweep.split(",")]
        print("Loading NER model and running it once at the lowest threshold...")
        ner = GlinerDetector(args.ner_model, device=args.device, dob_needs_context=args.dob_context)
        # Same rule detectors as the benchmark (--phonelib), so the picks transfer.
        args.ner = False
        patterns, name = build_detectors(args)
        points, latencies = sw.sweep(examples, thresholds, ner=ner, patterns=patterns)
        dob = ", DOB needs context" if args.dob_context else ""
        print(f"\n### veil threshold sweep: {name} + GLiNER {args.ner_model}{dob}")
        print(f"\n_Data: {source}_\n")
        print(sw.to_markdown(points))
        print(f"\n_Detection speed: {latency_summary(latencies)}._")
        print("\n### Recommended per-type thresholds\n")
        print(sw.recommendation_markdown(sw.recommend(points, args.min_precision)))
        if args.plot:
            sw.plot(points, args.plot)
            print(f"\nChart saved to {args.plot}")
        return

    detectors, name = build_detectors(args)
    report = evaluate(Veil(detectors), examples)
    print(f"\n### veil benchmark: {name}\n\n_Data: {source}_\n")
    print(report.to_markdown())
    if args.errors:
        print(report.errors_markdown(args.errors))


if __name__ == "__main__":
    main()
