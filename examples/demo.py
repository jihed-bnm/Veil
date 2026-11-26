"""Talk to a model through veil and see what each side saw.

1. Start Ollama and pull a model:   ollama pull qwen2.5:7b
2. Start the proxy:                 uv run veil-proxy
3. In another terminal:             uv run python examples/demo.py

Uses only httpx (already installed with the proxy extra), so there's no OpenAI SDK to set up.
"""

import sys

import httpx

from veil import Veil

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5:7b"

PROMPT = (
    "Write a 2-sentence reply to our customer Sarah. Her email is sarah.martin@gmail.com "
    "and her IBAN is FR76 3000 6000 0112 3456 7890 189. Confirm the refund goes to her IBAN "
    "and that the receipt goes to her email. Keep any <PLACEHOLDER> tokens exactly as written."
)

print("YOU SENT:\n ", PROMPT, "\n")
print("THE MODEL RECEIVED:\n ", Veil().redact(PROMPT).text, "\n")

resp = httpx.post(
    "http://127.0.0.1:8080/v1/chat/completions",
    json={"model": MODEL, "messages": [{"role": "user", "content": PROMPT}]},
    timeout=180,
)
if resp.status_code != 200:
    sys.exit(f"veil returned {resp.status_code}: {resp.json()['error']['message']}")

print("YOU GOT BACK:\n ", resp.json()["choices"][0]["message"]["content"], "\n")
print(
    f"({resp.headers['x-veil-redacted']} values protected, {resp.headers['x-veil-latency-ms']} ms)"
)
