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

Every response carries `x-veil-redacted` (values protected) and `x-veil-latency-ms` headers.
Logs record *which types* were redacted, token usage and latency, **never the values**.

**Docker:**
```bash
docker build -t veil .
docker run -p 8080:8080 veil      # reaches Ollama on your host via host.docker.internal
```

**Try it:** `uv run python examples/demo.py` shows what you sent, what the model saw, and what came back.

## What it detects (v0.1)

| Type | How | False-alarm guard |
|---|---|---|
| Email | pattern | — |
| IBAN | pattern | ISO 13616 mod-97 checksum |
| Credit card | pattern | Luhn checksum |
| Phone | FR, TN, and international `+XX` formats | digit-count check |
| IPv4 | pattern | real address validation |

Names and addresses (ML-based detection) are coming in v0.3.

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
- [ ] v0.3: name/address detection (GLiNER), streaming, evaluation benchmark
- [ ] v0.4: LangChain integration, MCP server

## Development

```bash
uv sync --all-extras
uv run pytest
uv run ruff check .
```

## License

MIT
