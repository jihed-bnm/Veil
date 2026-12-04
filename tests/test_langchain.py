"""The LangChain adapter: the wrapped model only ever sees placeholders."""

import asyncio
from typing import Any

import pytest

pytest.importorskip("langchain_core")

from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult  # noqa: E402

from veil import Veil  # noqa: E402
from veil.integrations.langchain import VeilChatModel  # noqa: E402

EMAIL = "sarah.martin@gmail.com"
IBAN = "FR76 3000 6000 0112 3456 7890 189"


class Recorder(BaseChatModel):
    """Fake model: remembers what it received, answers with a fixed message."""

    answer: AIMessage
    seen: list = []

    @property
    def _llm_type(self) -> str:
        return "recorder"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.answer)])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs: Any):
        self.seen.append(messages)
        text = self.answer.content
        for i in range(0, len(text), 3):  # tiny chunks split placeholders: "<EM" "AIL" "_1>"
            yield ChatGenerationChunk(message=AIMessageChunk(content=text[i : i + 3]))

    def bind_tools(self, tools, **kwargs):
        return self


def wrap(answer: AIMessage) -> tuple[VeilChatModel, Recorder]:
    inner = Recorder(answer=answer, seen=[])
    return VeilChatModel(llm=inner, veil=Veil()), inner


def test_model_sees_placeholders_user_gets_real_values():
    llm, inner = wrap(AIMessage(content="Refund sent to <IBAN_1>, receipt to <EMAIL_1>."))
    out = llm.invoke(f"Refund {IBAN} and email {EMAIL}")
    sent = inner.seen[0][0].content
    assert EMAIL not in sent and IBAN not in sent
    assert "<EMAIL_1>" in sent and "<IBAN_1>" in sent
    assert out.content == f"Refund sent to {IBAN}, receipt to {EMAIL}."


def test_one_vault_per_call_shared_across_the_conversation():
    llm, inner = wrap(AIMessage(content="ok"))
    llm.invoke([HumanMessage(f"mail {EMAIL}"), AIMessage("noted"), HumanMessage(f"again {EMAIL}")])
    texts = [m.content for m in inner.seen[0]]
    assert texts[0] == "mail <EMAIL_1>" and texts[2] == "again <EMAIL_1>"


def test_streaming_never_shows_a_broken_placeholder():
    llm, _ = wrap(AIMessage(content="Write to <EMAIL_1> today."))
    pieces = [c.content for c in llm.stream(f"Contact {EMAIL}")]
    assert "".join(pieces) == f"Write to {EMAIL} today."
    assert not any("<" in p for p in pieces)


def test_tool_call_arguments_are_restored_for_the_tool():
    call = {"name": "send_email", "args": {"to": "<EMAIL_1>", "cc": ["<EMAIL_1>"]}, "id": "1"}
    llm, _ = wrap(AIMessage(content="", tool_calls=[call]))
    out = llm.bind_tools([]).invoke(f"Email {EMAIL}")
    assert out.tool_calls[0]["args"] == {"to": EMAIL, "cc": [EMAIL]}


def test_earlier_tool_calls_are_redacted_on_the_way_out():
    llm, inner = wrap(AIMessage(content="done"))
    past = AIMessage(content="", tool_calls=[{"name": "f", "args": {"to": EMAIL}, "id": "1"}])
    llm.invoke([HumanMessage(f"email {EMAIL}"), past])
    assert inner.seen[0][1].tool_calls[0]["args"] == {"to": "<EMAIL_1>"}


def test_async_invoke():
    llm, inner = wrap(AIMessage(content="Hi <EMAIL_1>"))
    out = asyncio.run(llm.ainvoke(f"greet {EMAIL}"))
    assert out.content == f"Hi {EMAIL}" and EMAIL not in inner.seen[0][0].content
