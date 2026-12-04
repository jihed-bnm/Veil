"""Proxy tests against a fake upstream, so no real model or network is needed.

The fake upstream records exactly what it received: that's how we prove
personal data never left the proxy.
"""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from veil.proxy import Settings, create_app

SECRET_EMAIL = "sarah.martin@gmail.com"
SECRET_IBAN = "FR76 3000 6000 0112 3456 7890 189"


class FakeUpstream:
    def __init__(self, reply: str = "Refund sent to <IBAN_1>, receipt to <email_1>.", status=200):
        self.reply = reply
        self.status = status
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "llama3.2"}]})
        if self.status >= 400:
            return httpx.Response(self.status, json={"error": {"message": "bad key"}})
        return httpx.Response(
            200,
            json={
                "choices": [{"index": 0, "message": {"role": "assistant", "content": self.reply}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )

    @property
    def last_body(self) -> dict:
        return json.loads(self.requests[-1].content)


def make_client(upstream: FakeUpstream, **settings) -> TestClient:
    app = create_app(
        Settings(upstream_url="http://upstream/v1", **settings),
        transport=httpx.MockTransport(upstream.handler),
    )
    return TestClient(app)


def chat(client: TestClient, content: str, **extra):
    return client.post(
        "/v1/chat/completions",
        json={"model": "llama3.2", "messages": [{"role": "user", "content": content}], **extra},
    )


def test_pii_never_reaches_upstream_and_comes_back_restored():
    upstream = FakeUpstream()
    with make_client(upstream) as client:
        resp = chat(client, f"Refund {SECRET_EMAIL} to {SECRET_IBAN}")

    sent = json.dumps(upstream.last_body)
    assert SECRET_EMAIL not in sent
    assert "FR76" not in sent
    assert upstream.last_body["messages"][0]["content"] == "Refund <EMAIL_1> to <IBAN_1>"

    assert resp.status_code == 200
    answer = resp.json()["choices"][0]["message"]["content"]
    assert answer == f"Refund sent to {SECRET_IBAN}, receipt to {SECRET_EMAIL}."
    assert resp.headers["x-veil-redacted"] == "2"


def test_tool_call_arguments_are_restored():
    upstream = FakeUpstream()

    def handler(request):
        upstream.requests.append(request)
        call = {"function": {"name": "send_email", "arguments": '{"to": "<EMAIL_1>"}'}}
        msg = {"role": "assistant", "content": None, "tool_calls": [call]}
        return httpx.Response(200, json={"choices": [{"message": msg}]})

    upstream.handler = handler
    with make_client(upstream) as client:
        resp = chat(client, f"email {SECRET_EMAIL}")
    args = resp.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(args) == {"to": SECRET_EMAIL}


def test_other_request_fields_are_forwarded_unchanged():
    upstream = FakeUpstream(reply="ok")
    with make_client(upstream) as client:
        chat(client, "hi", temperature=0.2, max_tokens=50)
    assert upstream.last_body["temperature"] == 0.2
    assert upstream.last_body["max_tokens"] == 50
    assert upstream.requests[-1].url.path == "/v1/chat/completions"


def test_server_api_key_overrides_client_header():
    upstream = FakeUpstream(reply="ok")
    with make_client(upstream, upstream_api_key="server-key") as client:
        client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer client-key"},
        )
    assert upstream.requests[-1].headers["authorization"] == "Bearer server-key"


def test_client_key_passed_through_when_no_server_key():
    upstream = FakeUpstream(reply="ok")
    with make_client(upstream) as client:
        client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer client-key"},
        )
    assert upstream.requests[-1].headers["authorization"] == "Bearer client-key"


def test_upstream_error_is_passed_through():
    with make_client(FakeUpstream(status=401)) as client:
        resp = chat(client, "hi")
    assert resp.status_code == 401
    assert resp.json()["error"]["message"] == "bad key"


def test_upstream_down_returns_502():
    def boom(request):
        raise httpx.ConnectError("refused")

    app = create_app(
        Settings(upstream_url="http://upstream/v1"), transport=httpx.MockTransport(boom)
    )
    with TestClient(app) as client:
        resp = chat(client, "hi")
    assert resp.status_code == 502


@pytest.mark.parametrize(
    "payload, status",
    [
        ({"model": "m", "messages": "not a list"}, 400),
    ],
)
def test_bad_requests_rejected(payload, status):
    with make_client(FakeUpstream()) as client:
        assert client.post("/v1/chat/completions", json=payload).status_code == status


def test_logs_never_contain_pii(caplog):
    caplog.set_level("INFO", logger="veil.proxy")
    with make_client(FakeUpstream()) as client:
        chat(client, f"Refund {SECRET_EMAIL} to {SECRET_IBAN}")
    logs = caplog.text
    assert "EMAIL" in logs and "IBAN" in logs  # we log the types...
    assert SECRET_EMAIL not in logs and "FR76" not in logs  # ...never the values


def test_models_and_health():
    with make_client(FakeUpstream()) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/v1/models").json()["data"][0]["id"] == "llama3.2"


def test_proxy_runs_the_benchmarked_phone_detector():
    # The published numbers use libphonenumber; the proxy must run the same detectors.
    with TestClient(create_app(Settings(upstream_url="http://upstream/v1"))) as client:
        assert "LibPhoneDetector" in client.get("/health").json()["detectors"]
    plain = Settings(upstream_url="http://upstream/v1", phone_regions="")
    with TestClient(create_app(plain)) as client:
        assert "LibPhoneDetector" not in client.get("/health").json()["detectors"]
