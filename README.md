# veil

**Keep personal data out of LLM prompts, and put it back in the answers.**

Use it as a Python library, an OpenAI-compatible proxy, a LangChain chat model, or an MCP
server for Claude and other agents. Measured on 5,000 held-out texts: 0.92 F1, about 6%
of personal values missed ([results](#results)).

![veil as an MCP server: Claude answers three customer emails without seeing any personal data](docs/demo.gif)

*Claude Code answering customer emails through veil's MCP server. Claude only receives
placeholders; the real names, emails and address only exist in the file on disk. Replay of a
real session: the text comes from its tool calls and output file, redrawn by
[`docs/make_gif.py`](docs/make_gif.py).*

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
| `VEIL_DOB_CONTEXT` | `1` | `1` = dates of birth only redacted next to birth words; `0` = trust the model |
| `VEIL_PHONE_REGIONS` | `FR,US,GB` | Regions for local-format phone numbers (libphonenumber). Add `TN` for Tunisia |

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

## Use it with LangChain

Wrap any chat model. It stays a normal LangChain model: chains, `.stream()`, async and
tools all work, and your tools receive the real values in their arguments.

```bash
uv sync --extra langchain
```

```python
from langchain_openai import ChatOpenAI
from veil.integrations.langchain import VeilChatModel

llm = VeilChatModel(llm=ChatOpenAI(model="gpt-4o-mini"))
llm.invoke("Draft a refund note for sarah.martin@gmail.com, IBAN FR76 3000 6000 0112 3456 7890 189")
# OpenAI received "<EMAIL_1>" and "<IBAN_1>"; the answer you get has the real values back.

agent_llm = llm.bind_tools([send_email])   # tool calls arrive with real values restored
```

Detection follows the same `VEIL_*` environment variables as the proxy, or pass your own:
`VeilChatModel(llm=..., veil=Veil([...]))`.

## Use it from Claude, Cursor or any MCP client

The MCP server lets an AI agent work on files full of personal data **without ever seeing
that data**. The agent reads files through veil and gets placeholders. It writes its
results through veil, and the real values only land in the file on your disk.

```
customers.txt  --read_file_redacted-->   agent sees "<PERSON_1> <EMAIL_1> wants a refund"
agent drafts:  "Dear <PERSON_1>, your refund..."
               --write_file_restored-->  reply.txt: "Dear Sarah Martin, your refund..."
```

| Tool | What it does |
|---|---|
| `read_file_redacted` | Reads a text file, returns it with personal data replaced |
| `write_file_restored` | Writes text to a file with the real values put back (returns counts only) |
| `redact_text` | Redacts text, e.g. before sending it to another tool or service |
| `list_placeholders` | Lists the placeholders in a session, never the values |

The tools can only touch files inside `--root`, and won't overwrite a file unless asked.
The first tool call loads the name model (10–60 s on a cold start); later calls are instant.
Placeholders stay consistent across files in the same session.

```bash
uv sync --extra mcp --extra ner
```

**Claude Desktop** (`claude_desktop_config.json`), Windows example:

```json
{
  "mcpServers": {
    "veil": {
      "command": "uv",
      "args": ["--directory", "C:\\path\\to\\veil", "run", "veil-mcp",
               "--root", "C:\\Users\\you\\Documents\\customers"],
      "env": { "VEIL_NER": "1" }
    }
  }
}
```

**Claude Code:**
```bash
claude mcp add veil -e VEIL_NER=1 -- uv --directory /path/to/veil run veil-mcp --root /path/to/data
```

**On Windows, skip `uv run`** and point the client at the virtualenv's Python directly. Through
`uv run`, the stdio connection can stall until the client's 30-second timeout:
```cmd
claude mcp add veil -e VEIL_NER=1 -- C:\path\to\veil\.venv\Scripts\python.exe -m veil.mcp_server --root C:\path\to\data
```
The same applies to Claude Desktop: use that `python.exe` path as `"command"`.

`uv run python examples/mcp_demo/check_server.py` starts the server like a client does and
times each step, if you need to debug a connection.

Honest scope: this protects data the agent reads *through veil*. If the agent also has a
plain file-reading tool, it can still open the original file. Give it veil instead, not
alongside.

## Results

Measured once on **5,000 held-out English and French texts** from
[ai4privacy/pii-masking-400k](https://huggingface.co/datasets/ai4privacy/pii-masking-400k)
(the `validation` split), after all tuning was finished on a separate dev set.
Rules + libphonenumber + GLiNER, dates of birth only redacted next to birth words.

| | Original GLiNER (default) | Fine-tuned GLiNER |
|---|---:|---:|
| **Leak rate** (PII not covered at all) | 12.5% | **9.3%** |
| **Estimated real leak rate** (see the audit below) | ~9% | **~6%** (5.7–6.4%) |
| Precision | 0.81 | **0.94** |
| Recall | 0.85 | **0.91** |
| F1 | 0.83 | **0.92** |
| Speed, p50 / p95 (RTX 4060) | 110 / 130 ms | **76 / 120 ms** |

Per type, fine-tuned model:

| Type | Precision | Recall (95% CI) | F1 | Support |
|---|---:|---:|---:|---:|
| EMAIL | 1.00 | 1.00 (1.00-1.00) | 1.00 | 899 |
| PERSON | 0.95 | 0.98 (0.98-0.99) | 0.97 | 2600 |
| PHONE | 0.89 | 1.00 (0.99-1.00) | 0.94 | 747 |
| USERNAME | 0.97 | 0.85 (0.82-0.87) | 0.91 | 971 |
| ADDRESS | 0.90 | 0.80 (0.77-0.83) | 0.85 | 644 |
| CREDIT_CARD | 0.84 | 0.78 (0.73-0.83) | 0.81 | 265 |
| DATE_OF_BIRTH | 0.95 | 0.57 (0.53-0.61) | 0.71 | 587 |
| **All** | **0.94** | **0.91** | **0.92** | **6713** |

**The goal was under 5% leaks. veil gets to about 6%.** Emails and phones meet the stricter
under-2% bar for high-severity types; credit cards (22% missed) do not.

### Why "estimated real leak rate"

Most of the remaining "leaks" are dates the dataset labels as dates of birth. veil only
redacts a date when the text says it's a birth date ("born", "DOB", "né le"), because
redacting every date breaks answers ("the invoice is due 31/12/2026").

So I read 40 of these "missed dates of birth" by hand. **Only 4 were plausibly real birth
dates.** The rest were deadlines, report dates and contract dates ("Motion déposée le…",
"Review date", "Agreement Date") that the dataset labels as dates of birth. With the
redact-every-date policy the measured leak rate drops, but only by scoring well on that
label noise while breaking real answers. Applying the audited 10% to the ~250 date "misses"
gives the ~6% estimate (range from the audit's uncertainty).

### Real-text check

The benchmark rows are synthetic and share one style, so `examples/real_text_check.py`
runs 12 messages written like real prompts: support replies, a medical note, SQL, build
logs, a contract, French and English, Tunisian and French phone formats, plus words that
must survive (deadlines, versions, invoice IDs, "Paris", "Apple").
**Both models: 0 of 20 personal values leaked, 0 of 24 ordinary words redacted.**

### How it got here

Every round: run on the dev set, read the actual misses and false alarms (`--errors`), fix
the cause, re-run. Dev leak rate (2,000 texts):

| Step | Dev leak rate |
|---|---:|
| Rules + original GLiNER, first version | 15.6% |
| Rule fixes: French phone formats via libphonenumber, cards vs. IMEIs vs. phones, document codes, French dates | 13.2% |
| Fine-tuned GLiNER on 2k ai4privacy rows (3 min) | 7.3% |
| Fine-tuned on 30k rows (38 min on an RTX 4060) | 5.7% |
| Card and phone fixes from the fine-tuned model's errors | 5.2% (8.8% with strict dates of birth) |

- **More data has diminishing returns:** 2k rows bring most of the gain, 28k more bring 1.6 points.
- **The threshold doesn't matter for the fine-tuned model.** A sweep from 0.1 to 0.7 moves the dev
  leak rate between 8.6% and 9.3% only: the model is either confident or silent. veil uses 0.2.
- **Dev (8.8%) and test (9.3%) agree**, so tuning on dev didn't overfit.

### Evaluation protocol

| Set | Source | Size | Used for |
|---|---|---:|---|
| dev | ai4privacy `train` split | 2,000 | error analysis, rules, thresholds |
| training | ai4privacy `train` split, dev rows excluded | 30,000 | fine-tuning only |
| test | ai4privacy `validation` split | 5,000 | the numbers above, run once |

The test set also excludes the 500 validation rows used in early development.

```bash
uv sync --extra ner --extra phone --extra bench
uv run python -m veil.eval --dataset ai4privacy --ner --phonelib --dob-context              # dev
uv run python -m veil.eval --dataset ai4privacy --ner --phonelib --dob-context --errors 20  # read the mistakes
uv run python -m veil.eval --dataset ai4privacy --split test --ner --phonelib --dob-context # report once
uv run python examples/real_text_check.py                                                  # real-text check
```

`uv run python -m veil.eval` without `--dataset` runs a fast synthetic regression suite
(300 EN/FR/TN sentences with hard negatives: invalid IBANs, order numbers, versions, city
and brand names). It runs in CI.

Dataset by [AI4Privacy](https://huggingface.co/ai4privacy), used for non-commercial evaluation
under its license. It's streamed at run time, never redistributed.

## Fine-tuning GLiNER

`python -m veil.train` fine-tunes GLiNER on ai4privacy's `train` split for the five types veil asks
the model for (person, street address, username, date of birth, phone number). Dev rows are
excluded from training and the test split is never read.

```bash
uv sync --extra train --extra bench
uv run python -m veil.train --dry-run          # data stats only
uv run python -m veil.train                    # 30k examples, 1 epoch, ~40 min on an 8GB GPU
uv run python -m veil.eval --dataset ai4privacy --ner --ner-model models/veil-gliner-ft --threshold 0.2 --phonelib --dob-context
VEIL_NER_MODEL=models/veil-gliner-ft VEIL_NER_THRESHOLD=0.2 uv run veil-proxy
```

**The fine-tuned weights aren't published.** They're a derivative of the ai4privacy dataset,
whose license requires permission for derivative works. veil ships with the original GLiNER;
the training script lets you build the better model yourself.

## What it detects

| Type | How | False-alarm guard |
|---|---|---|
| Email | pattern | — |
| IBAN | pattern | ISO 13616 mod-97 checksum |
| Credit card | pattern | Luhn checksum, or card/payment words nearby |
| Phone | patterns + libphonenumber (FR, US, GB; add TN and others) + GLiNER | real numbering plans; dates, IPs and document codes excluded |
| IPv4 | pattern | real address validation, ignores `version 1.2.3.4` |
| Person name | GLiNER | confidence threshold, pronouns and titles filtered |
| Street address | GLiNER | confidence threshold |
| Username | GLiNER | handle-shape check |
| Date of birth | pattern + GLiNER | only next to birth words ("born", "DOB", "né le") |

## Known limitations

- **About 6% of personal data still gets through** on the benchmark (estimated; 9.3% measured). Don't treat veil as the only safeguard.
- **Credit cards:** 22% missed on the test set.
- **Cities, postcodes and ID numbers aren't targeted.** The fine-tuned model also caught fewer
  cities and postcodes than the original (13% vs 25%, 6% vs 49%), because it learned the dataset's
  narrow idea of an address.
- **Dates of birth without context are kept visible** by design (see the audit above).
- Partial names: "Sarah Martin" and later "Sarah" alone get different placeholders.
- Streamed **tool-call arguments** are not restored yet, in the proxy or in LangChain (non-streamed ones are).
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
- [x] fine-tuning pipeline, held-out test results
- [x] v0.4: LangChain integration, MCP server

## Development

```bash
uv sync --all-extras
uv run pytest
uv run ruff check .
```

## License

MIT
