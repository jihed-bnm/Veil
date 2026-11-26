"""Talk to a model through veil and see what each side saw.

1. Have Ollama running with a model:   ollama pull qwen2.5:7b
2. Start the proxy:                    uv run veil-proxy
3. In another terminal:                uv run python examples/demo.py
                                       uv run python examples/demo.py --stream
                                       uv run python examples/demo.py mistral-nemo

Uses only httpx (installed with the proxy extra), so there's no OpenAI SDK to set up.
"""

import argparse
import json
import sys

import httpx

from veil import Veil

parser = argparse.ArgumentParser()
parser.add_argument("model", nargs="?", default="qwen2.5:7b")
parser.add_argument("--stream", action="store_true", help="stream the answer word by word")
args = parser.parse_args()

PROMPT = (
    "Write a 2-sentence reply to our customer Sarah Martin. Her email is sarah.martin@gmail.com "
    "and her IBAN is FR76 3000 6000 0112 3456 7890 189. Confirm the refund goes to her IBAN "
    "and that the receipt goes to her email. Keep any <PLACEHOLDER> tokens exactly as written."
)
URL = "http://127.0.0.1:8080/v1/chat/completions"
payload = {"model": args.model, "messages": [{"role": "user", "content": PROMPT}]}

print("YOU SENT:\n ", PROMPT, "\n")
print("THE MODEL RECEIVED (pattern detectors only; with VEIL_NER=1 the name is hidden too):")
print(" ", Veil().redact(PROMPT).text, "\n")
print("YOU GOT BACK:\n  ", end="", flush=True)

if not args.stream:
    resp = httpx.post(URL, json=payload, timeout=180)
    if resp.status_code != 200:
        sys.exit(f"veil returned {resp.status_code}: {resp.json()['error']['message']}")
    print(resp.json()["choices"][0]["message"]["content"], "\n")
    print(
        f"({resp.headers['x-veil-redacted']} values protected, "
        f"{resp.headers['x-veil-latency-ms']} ms)"
    )
else:
    with httpx.stream("POST", URL, json={**payload, "stream": True}, timeout=180) as resp:
        if resp.status_code != 200:
            resp.read()
            sys.exit(f"veil returned {resp.status_code}: {resp.json()['error']['message']}")
        for line in resp.iter_lines():
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                for choice in json.loads(line[5:])["choices"]:
                    print(choice["delta"].get("content") or "", end="", flush=True)
        print(f"\n\n({resp.headers['x-veil-redacted']} values protected, streamed)")
