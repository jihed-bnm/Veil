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
| `VEIL_NER_THRESHOLD` | `0.5` | Higher = fewer false alarms, more misses |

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

**External benchmark** on [ai4privacy/pii-masking-400k](https://huggingface.co/datasets/ai4privacy/pii-masking-400k)
(text we didn't write, with many PII types and messy formats):

```bash
uv sync --extra ner --extra bench
uv run python -m veil.eval --dataset ai4privacy --ner --n 500 --lang en,fr
```

**Results** (500 EN/FR examples, seed 0, patterns + GLiNER), before and after one round of error analysis:

| | Before | After |
|---|---:|---:|
| Overall F1 | 0.77 | **0.86** |
| Leak rate (PII not covered at all) | 21.4% | **12.2%** |
| Credit card F1 | 0.07 | 0.83 |
| Email recall | 0.92 | 1.00 |
| Phone recall | 0.38 | 0.63 |
| Person precision / recall | 0.75 / 0.94 | 0.81 / 0.92 |
| Speed (CPU) | | ~110 ms per example |

What the error analysis found: accented email addresses, IMEIs mistaken for cards, real cards failing
Luhn next to "carte de crédit", odd phone formats, browser versions mistaken for IPs, and model
noise ("je", "Male") tagged as names. Part of the "after" also comes from scoring lone building
numbers ("bâtiment 2") separately, since no detector can know a bare "2" is personal data.
Some remaining false alarms are missing labels in the dataset (an IBAN written as "the IBAN GB33…"
has no IBAN label), so precision is a lower bound.

PII types veil doesn't target yet (passwords, ID numbers, dates of birth...) are reported
separately instead of being silently dropped. Dataset by [AI4Privacy](https://huggingface.co/ai4privacy),
used for non-commercial evaluation under its license. It's streamed at run time, never redistributed.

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
