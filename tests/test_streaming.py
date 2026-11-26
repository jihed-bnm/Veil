"""Streaming tests.

The key test splits the answer at EVERY possible position (and into random
small pieces) and checks the user always gets the exact restored text.
That's how you trust a buffer: not with a few hand-picked cases.
"""

import json
import random

import httpx
import pytest
from fastapi.testclient import TestClient

from veil import Veil
from veil.proxy import Settings, create_app
from veil.streaming import StreamRestorer

EMAIL = "sarah.martin@gmail.com"
IBAN = "FR76 3000 6000 0112 3456 7890 189"


@pytest.fixture
def setup():
    veil = Veil()
    vault = veil.redact(f"{EMAIL} {IBAN}").vault
    return veil, vault


ANSWERS = [
    "Refund to <IBAN_1> done, receipt sent to <EMAIL_1>.",
    "Refund to [iban_1] done, receipt sent to EMAIL_1",
    "<EMAIL_1>",
    "Math: 3 < 5 and [note] stays, <EMAIL_9> is unknown.",
]


def stream(restorer, pieces):
    out = "".join(restorer.feed(p) for p in pieces)
    return out + restorer.flush()


@pytest.mark.parametrize("answer", ANSWERS)
def test_every_two_piece_split(setup, answer):
    veil, vault = setup
    expected = veil.restore(answer, vault)
    for i in range(len(answer) + 1):
        assert stream(StreamRestorer(veil, vault), [answer[:i], answer[i:]]) == expected


@pytest.mark.parametrize("answer", ANSWERS)
def test_random_tiny_pieces(setup, answer):
    veil, vault = setup
    expected = veil.restore(answer, vault)
    rng = random.Random(0)
    for _ in range(200):
        pieces, i = [], 0
        while i < len(answer):
            step = rng.randint(1, 4)
            pieces.append(answer[i : i + step])
            i += step
        assert stream(StreamRestorer(veil, vault), pieces) == expected


def test_placeholder_never_leaks_half_restored(setup):
    veil, vault = setup
    r = StreamRestorer(veil, vault)
    assert r.feed("Refund to <IB") == "Refund to "
    assert r.feed("AN_1> done") == f"{IBAN} done"


def test_no_holdback_when_nothing_was_redacted():
    veil = Veil()
    vault = veil.redact("nothing personal").vault
    assert StreamRestorer(veil, vault).feed("a < b and EMAIL") == "a < b and EMAIL"


# ---------- through the proxy ----------


def sse(*pieces, finish=True):
    lines = []
    for i, p in enumerate(pieces):
        last = finish and i == len(pieces) - 1
        chunk = {
            "id": "c1",
            "object": "chat.completion.chunk",
            "model": "m",
            "choices": [
                {"index": 0, "delta": {"content": p}, "finish_reason": "stop" if last else None}
            ],
        }
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines)


def make_client(body, sent):
    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    app = create_app(Settings(upstream_url="http://up/v1"), transport=httpx.MockTransport(handler))
    return TestClient(app)


def collect(resp):
    text, done = "", False
    for line in resp.iter_lines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            continue
        for c in json.loads(payload)["choices"]:
            text += c["delta"].get("content") or ""
    return text, done


@pytest.mark.parametrize("finish", [True, False])
def test_proxy_streams_and_restores_split_placeholders(finish):
    sent = []
    body = sse("Refund to <IB", "AN_1> done, mail <EM", "AIL_1>.", finish=finish)
    with (
        make_client(body, sent) as client,
        client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "m",
                "stream": True,
                "messages": [{"role": "user", "content": f"refund {EMAIL} to {IBAN}"}],
            },
        ) as resp,
    ):
        assert resp.status_code == 200
        assert resp.headers["x-veil-redacted"] == "2"
        text, done = collect(resp)
    assert sent[0]["messages"][0]["content"] == "refund <EMAIL_1> to <IBAN_1>"
    assert text == f"Refund to {IBAN} done, mail {EMAIL}."
    assert done
