# veil

**Keep personal data out of LLM prompts, and put it back in the answers.**

```python
from veil import Veil

veil = Veil()
result = veil.redact("Refund sarah.martin@gmail.com to FR76 3000 6000 0112 3456 7890 189")
result.text
# 'Refund <EMAIL_1> to <IBAN_1>'      <- this is all the LLM ever sees

answer = "Done: <IBAN_1> refunded, confirmation sent to <email_1>."  # from the LLM
veil.restore(answer, result.vault)
# 'Done: FR76 3000 6000 0112 3456 7890 189 refunded, confirmation sent to sarah.martin@gmail.com.'
```

## Why

Sending customer data to a US-hosted LLM is a GDPR problem for most European companies.
veil swaps personal data for placeholders **before** the request leaves your
infrastructure, and swaps it back in the response.

## Run it as a proxy

Point any OpenAI-compatible client at veil instead of the real API. veil redacts the
request, forwards it, and restores the answer.

```bash
uv sync --extra proxy
uv run veil-proxy            # listens on http://127.0.0.1:8080, forwards to Ollama by default
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="ollama")  # the only change
client.chat.completions.create(model="llama3.2", messages=[...])
```

| Env var | Default | Meaning |
|---|---|---|
| `VEIL_UPSTREAM_URL` | `http://127.0.0.1:11434/v1` (Ollama) | Any OpenAI-compatible API: OpenAI, Mistral, Groq, vLLM... |
| `VEIL_UPSTREAM_API_KEY` | unset | Upstream key. If unset, the client's `Authorization` header is passed through. |
| `VEIL_TIMEOUT_SECONDS` | `120` | Upstream timeout |
| `VEIL_NER` | `0` | `1` = also detect names and addresses with GLiNER |
| `VEIL_NER_MODEL` | `urchade/gliner_multi_pii-v1` | Any GLiNER model |
| `VEIL_NER_THRESHOLD` | `0.3` | Higher = fewer false alarms, more misses (see below) |
| `VEIL_NER_THRESHOLDS` | unset | Per-type overrides, e.g. `PERSON=0.4,ADDRESS=0.3` |
| `VEIL_NER_DEVICE` | `auto` | `auto` uses an NVIDIA GPU when available, else CPU |

**Streaming** (`stream=true`) works too: veil holds back any tail that could be a
half-received placeholder (`<IB` … `AN_1>`) and releases it once complete.

**Names and addresses** need a small ML model ([GLiNER](https://github.com/urchade/GLiNER), runs on CPU):
```bash
uv sync --extra proxy --extra ner
set VEIL_NER=1            # PowerShell: $env:VEIL_NER=1 · Linux/macOS: export VEIL_NER=1
uv run veil-proxy         # first start downloads the model (~1GB), then it's cached
```

Every response carries `x-veil-redacted` (values protected) and `x-veil-latency-ms` headers.
Logs record *which types* were redacted, token usage and latency, **never the values**.

**Docker:**
```bash
docker build -t veil .
docker run -p 8080:8080 veil      # reaches Ollama on your host via host.docker.internal
```

**Try it:** `uv run python examples/demo.py` shows what you sent, what the model saw, and what came back.

## Benchmark

`uv run python -m veil.eval` scores detectors on 300 synthetic EN/FR/TN sentences,
including hard negatives (invalid IBANs, order numbers, version strings, brand and city names).
Add `--ner` to include GLiNER.

**Patterns only:**

| Type | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| ADDRESS | 1.00 | 0.00 | 0.00 | 69 |
| CREDIT_CARD | 1.00 | 1.00 | 1.00 | 36 |
| EMAIL | 1.00 | 1.00 | 1.00 | 148 |
| IBAN | 1.00 | 1.00 | 1.00 | 38 |
| IP_ADDRESS | 1.00 | 1.00 | 1.00 | 21 |
| PERSON | 1.00 | 0.00 | 0.00 | 180 |
| PHONE | 1.00 | 1.00 | 1.00 | 78 |
| **All** | **1.00** | **0.56** | **0.72** | **570** |

- **Leak rate:** 43.7% of PII values not covered at all (249/570)
- **False alarms on hard negatives:** 0 in 59 PII-free sentences
- **Speed:** 0.0 ms per example (300 examples)

The leaks are exactly the names and addresses, which regex can't see. That's what `--ner` is for.
Synthetic data is a regression guard, not a promise: real-world text will score lower.

**Evaluation protocol.** Tuning and reporting use different data, so the reported numbers
aren't inflated by decisions made while looking at them:

| Set | Source | Size | Used for |
|---|---|---:|---|
| dev | ai4privacy `train` split | 2,000 | error analysis, rules, thresholds |
| test | ai4privacy `validation` split | 5,000 | final numbers only |

The test set automatically excludes the 500 validation rows used during early development.

```bash
uv run python -m veil.eval --dataset ai4privacy --ner                     # dev
uv run python -m veil.eval --dataset ai4privacy --sweep 0.1,0.2,0.3,0.4,0.5,0.6   # pick thresholds on dev
uv run python -m veil.eval --dataset ai4privacy --split test --ner --thresholds ...  # report once
```

**External benchmark** on [ai4privacy/pii-masking-400k](https://huggingface.co/datasets/ai4privacy/pii-masking-400k)
(text we didn't write, with many PII types and messy formats):

```bash
uv sync --extra ner --extra bench
uv run python -m veil.eval --dataset ai4privacy --ner --n 500 --lang en,fr
```

**Development results** (the 500 EN/FR validation examples used *while* building veil, so
these are optimistic: every fix below was made by looking at them. Held-out test numbers to come):

| Type | Precision | Recall (95% CI) | F1 | Support |
|---|---:|---:|---:|---:|
| ADDRESS | 0.76 | 0.85 (0.75-0.92) | 0.81 | 68 |
| CREDIT_CARD | 0.86 | 0.80 (0.63-0.90) | 0.83 | 30 |
| DATE_OF_BIRTH | 1.00 | 0.57 (0.44-0.68) | 0.72 | 60 |
| EMAIL | 1.00 | 1.00 (0.96-1.00) | 1.00 | 92 |
| PERSON | 0.78 | 0.93 (0.89-0.96) | 0.85 | 263 |
| PHONE | 0.98 | 0.67 (0.56-0.76) | 0.79 | 78 |
| USERNAME | 0.98 | 0.58 (0.48-0.68) | 0.73 | 96 |
| **All** | **0.86** | **0.82** | **0.84** | **687** |

Leak rate (PII not covered at all): **16.2%**. Speed: ~115 ms per example.

**How it got here.** Each round: run the benchmark, read the actual misses and false alarms
(`--errors`), fix the cause, re-run on the same sample.

| Round | What the errors showed | Effect |
|---|---|---|
| 1 | Accented emails, IMEIs mistaken for cards, real cards failing Luhn next to "carte de crédit", odd phone formats, browser versions read as IPs, "je"/"Male" tagged as names | F1 0.77 → 0.86, leaks 21.4% → 12.2% (7 types) |
| 2 | Added usernames and dates of birth (scope grew to 687 values, so F1 reset to 0.79) | new types in the score |
| 3 | The model called `valer1967` a person and a "no digits in names" rule threw it away: relabel instead of drop | username recall 0.19 → 0.58 |
| 4 | `né(e) le`, ISO timestamps, "telephone number 065…", "Hey" as a name | F1 0.84, leaks 16.2% |

**Choosing GLiNER's threshold** (`--sweep 0.2,0.3,0.4,0.5,0.6,0.7 --plot ...`):

![Threshold sweep](benchmarks/threshold_sweep.png)

| Threshold | Precision | Recall | F1 | Leak rate | PERSON P / R |
|---:|---:|---:|---:|---:|---:|
| 0.20 | 0.807 | 0.836 | 0.821 | 14.1% | 0.71 / 0.96 |
| **0.30 (default)** | **0.821** | **0.827** | **0.824** | **15.1%** | **0.73 / 0.95** |
| 0.40 | 0.838 | 0.822 | 0.830 | 15.6% | 0.76 / 0.94 |
| 0.50 | 0.856 | 0.817 | 0.836 | 16.2% | 0.78 / 0.93 |
| 0.60 | 0.869 | 0.809 | 0.838 | 16.9% | 0.80 / 0.93 |
| 0.70 | 0.881 | 0.795 | 0.836 | 18.3% | 0.82 / 0.92 |

- **F1 barely moves** (0.821 to 0.838), so "best F1" isn't a meaningful way to choose here.
  Note the chart's axes are zoomed: the whole curve spans ~4 points of precision and recall.
- What does move is the tradeoff: going from 0.7 to 0.2 lowers the leak rate by ~4 points
  and costs ~7 points of precision.
- **veil uses 0.3:** a privacy tool should prefer an extra redaction over a leaked name, but 0.2
  sits at the edge of the tested range, and choosing an endpoint is risky.
- Differences of 1-2 points between neighbouring thresholds are within sampling noise at
  687 values. Only the overall trend is reliable.
- The threshold is **not the lever for the remaining ~15% of leaks**: even at 0.2 they stay above
  14%. Those come from pattern gaps (usernames, dates of birth, phone formats), not from the cut-off.

**Design choices visible in the numbers:**
- Dates of birth are redacted only when the text says so ("DOB", "né le", "born"). Redacting every
  date would break answers ("due 21/11/2026"), so precision is 1.00 and recall is the price.
- Cards must pass Luhn *or* sit next to card words. Random digit strings with neither are kept visible.
- Part of round 1's gain comes from scoring lone building numbers ("bâtiment 2") separately, since no
  detector can know a bare "2" is personal data.
- Some false alarms are missing labels in the dataset (an IBAN written as "the IBAN GB33…" has no
  IBAN label; "Hi Rebecca" has no PERSON label), so precision is a lower bound.

PII types veil doesn't target yet (passwords, ID numbers, dates of birth...) are reported
separately instead of being silently dropped. Dataset by [AI4Privacy](https://huggingface.co/ai4privacy),
used for non-commercial evaluation under its license. It's streamed at run time, never redistributed.

## Fine-tuning GLiNER (experimental)

`python -m veil.train` fine-tunes GLiNER on ai4privacy's `train` split for the five types veil asks
the model for (person, street address, username, date of birth, phone number). The dev rows are
excluded from training and the test split is never read, so dev/test numbers stay honest.

```bash
uv sync --extra train --extra bench
uv run python -m veil.train --dry-run          # data stats only
uv run python -m veil.train                    # 30k examples, 1 epoch, fits an 8GB GPU
uv run python -m veil.eval --dataset ai4privacy --ner --ner-model models/veil-gliner-ft
```

The fine-tuned weights are a derivative of the ai4privacy dataset, whose license requires
permission for derivative works, so they stay local (`models/` is git-ignored). The code and
results are published, not the weights.

## What it detects

| Type | How | False-alarm guard |
|---|---|---|
| Email | pattern | — |
| IBAN | pattern | ISO 13616 mod-97 checksum |
| Credit card | pattern | Luhn checksum |
| Phone | FR, TN, and international `+XX` formats | digit-count check |
| IPv4 | pattern | real address validation, ignores `version 1.2.3.4` |
| Person name | GLiNER (optional) | confidence threshold |
| Street address | GLiNER (optional) | confidence threshold |

## Known limitations

- Partial names: "Sarah Martin" and later "Sarah" alone get different placeholders.
- Streamed **tool-call arguments** are not restored yet (non-streamed ones are).
- Small local models sometimes paraphrase placeholders away. Restore can't bring back what the model didn't write.

## Design choices

- **Consistent placeholders.** The same value always maps to the same placeholder, even
  when it's formatted differently (`06 12 34 56 78` = `+33 6 12 34 56 78`), so the model can still reason about who is who.
- **Validated, not just matched.** Checksums stop random numbers from being redacted.
- **Forgiving restore.** LLMs rewrite `<EMAIL_1>` as `[email_1]` or `EMAIL 1`. Restore accepts
  those variants, but only for placeholders that actually exist in the vault.
- **Overlap resolution.** When detectors disagree (an IBAN contains phone-like digits), the
  stronger, validated detector wins.

## Roadmap

- [x] v0.1: core engine, pattern detectors, vault, redact/restore
- [x] v0.2: OpenAI-compatible proxy (FastAPI), PII-free logs, Docker
- [x] v0.3: name/address detection (GLiNER), streaming, evaluation benchmark
- [ ] v0.4: LangChain integration, MCP server

## Development

```bash
uv sync --all-extras
uv run pytest
uv run ruff check .
```

## License

MIT
