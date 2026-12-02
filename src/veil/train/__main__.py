"""Fine-tune GLiNER on ai4privacy's train split.

    uv run python -m veil.train --dry-run              # convert data + print stats, no training
    uv run python -m veil.train                        # 30k examples, 1 epoch, ~8GB GPU
    uv run python -m veil.train --n 60000 --epochs 2   # bigger run once the first one helps

Then evaluate on dev, side by side with the original model:

    uv run python -m veil.eval --dataset ai4privacy --ner --ner-model models/veil-gliner-ft

License: ai4privacy allows non-commercial use with credit and requires a separate
license for derivative works. A model trained on it is a derivative work, so the
weights stay local (models/ is git-ignored). Publish code and results, not weights,
unless AI4Privacy agrees.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from veil.detectors.ner import DEFAULT_MODEL
from veil.train.data import (
    DEFAULT_TRAIN_LABELS,
    dev_uids,
    to_gliner_example,
    training_rows,
    truncate,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune GLiNER for veil on ai4privacy.")
    p.add_argument("--base", default=DEFAULT_MODEL, help="model to start from")
    p.add_argument("--out", default="models/veil-gliner-ft", help="where to save the result")
    p.add_argument("--n", type=int, default=30_000, help="training examples")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=5e-6, help="learning rate for the encoder")
    p.add_argument("--others-lr", type=float, default=1e-5, help="learning rate for GLiNER heads")
    p.add_argument("--batch", type=int, default=4, help="per-step batch (lower if out of memory)")
    p.add_argument("--grad-accum", type=int, default=4, help="steps per optimizer update")
    p.add_argument("--max-words", type=int, default=256, help="cut longer rows (bounds GPU memory)")
    p.add_argument("--lang", default="en,fr")
    p.add_argument("--seed", type=int, default=1, help="sampling seed (dev uses 0)")
    p.add_argument("--eval-frac", type=float, default=0.02, help="share kept aside for eval loss")
    p.add_argument("--dry-run", action="store_true", help="prepare data and stop")
    args = p.parse_args()

    from veil.eval.external import _stream

    langs = tuple(code.strip() for code in args.lang.split(","))

    print("Collecting dev-set uids to exclude from training...")
    excluded = dev_uids(0, ("en", "fr"))
    print(f"  {len(excluded)} dev rows will never be trained on.")

    print(f"Streaming {args.n} training rows from ai4privacy 'train' split ({', '.join(langs)})...")
    stream = _stream("train", args.seed, langs)  # never 'validation': that's the test set
    started = time.perf_counter()
    examples = [
        truncate(to_gliner_example(row["source_text"], row["privacy_mask"]), args.max_words)
        for row in training_rows(stream, excluded, args.n)
    ]
    print(f"  converted {len(examples)} rows in {time.perf_counter() - started:.0f}s")

    counts = Counter(label for ex in examples for *_, label in ex["ner"])
    empty = sum(1 for ex in examples if not ex["ner"])
    longest = max(len(ex["tokenized_text"]) for ex in examples)
    print("\nEntities in the training data:")
    for label, count in counts.most_common():
        print(f"  {label:<16} {count}")
    print(f"  rows with none of these: {empty}  |  longest row: {longest} words")

    random.Random(args.seed).shuffle(examples)
    n_eval = max(50, int(len(examples) * args.eval_frac))
    eval_set, train_set = examples[:n_eval], examples[n_eval:]
    print(f"\nTrain: {len(train_set)}  |  eval (loss only): {len(eval_set)}")

    if args.dry_run:
        print("\nDry run: stopping before training.")
        return

    import torch
    from gliner import GLiNER

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("\nWARNING: no CUDA GPU found. Training on CPU will take a very long time.")
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    model = GLiNER.from_pretrained(args.base).to(device)
    steps_per_epoch = max(1, len(train_set) // (args.batch * args.grad_accum))
    max_steps = int(steps_per_epoch * args.epochs)
    print(f"\nTraining on {device} (bf16={bf16}): {max_steps} optimizer steps.")
    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"GPU memory: {total:.1f} GB. If a step takes more than ~2 s, memory is spilling")
        print("into system RAM (Task Manager > GPU > Shared memory): lower --batch.")

    training_args = model.create_training_args(  # defined on the loaded model class
        output_dir=str(Path(args.out) / "checkpoints"),
        learning_rate=args.lr,
        others_lr=args.others_lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=max_steps,
        save_steps=max(100, max_steps // 4),
        save_total_limit=2,
        eval_strategy="steps",
        eval_steps=max(100, max_steps // 4),
        logging_steps=25,
        bf16=bf16,
        use_cpu=device == "cpu",
        dataloader_num_workers=0,  # Windows-safe
        report_to="none",
        seed=args.seed,
    )
    started = time.perf_counter()
    model.train_model(train_set, eval_set, training_args=training_args)
    minutes = (time.perf_counter() - started) / 60

    out = Path(args.out)
    model.save_pretrained(out)
    # Tell veil which prompt means which label, so the detector uses the trained prompts.
    labels = {prompt: veil_label for veil_label, prompt in DEFAULT_TRAIN_LABELS.items()}
    (out / "veil_labels.json").write_text(json.dumps(labels, indent=2))
    (out / "train_config.json").write_text(
        json.dumps(
            {
                "base_model": args.base,
                "dataset": "ai4privacy/pii-masking-400k (train split)",
                "languages": langs,
                "examples_train": len(train_set),
                "examples_eval": len(eval_set),
                "dev_rows_excluded": len(excluded),
                "entity_counts": dict(counts),
                "epochs": args.epochs,
                "max_steps": max_steps,
                "learning_rate": args.lr,
                "others_lr": args.others_lr,
                "batch": args.batch,
                "grad_accum": args.grad_accum,
                "max_words": args.max_words,
                "seed": args.seed,
                "device": device,
                "bf16": bf16,
                "minutes": round(minutes, 1),
                "finished": datetime.now(UTC).isoformat(timespec="seconds"),
            },
            indent=2,
        )
    )
    print(f"\nDone in {minutes:.0f} min. Saved to {out}/")
    print(
        f"Next: uv run python -m veil.eval --dataset ai4privacy --ner --ner-model {out.as_posix()}"
    )


if __name__ == "__main__":
    main()
