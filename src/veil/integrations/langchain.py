"""LangChain adapter: wrap any chat model so personal data never reaches it.

    from langchain_openai import ChatOpenAI
    from veil.integrations.langchain import VeilChatModel

    llm = VeilChatModel(llm=ChatOpenAI(model="gpt-4o-mini"))
    llm.invoke("Write to sarah.martin@gmail.com about her refund")
    # ChatOpenAI received "Write to <EMAIL_1> about her refund";
    # you get the answer with the real email put back.

It's a regular LangChain chat model, so it works in chains, with `.stream()`, and with
tools: `llm.bind_tools([...])` keeps the protection, and the arguments of the model's
tool calls are restored, so your tools receive the real values.

Every call gets its own vault. Within one call, the whole conversation shares it, so a
person named in message 1 and in message 5 gets the same placeholder.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

try:
    from langchain_core.callbacks import (
        AsyncCallbackManagerForLLMRun,
        CallbackManagerForLLMRun,
    )
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
    from langchain_core.runnables import Runnable
except ImportError as exc:  # pragma: no cover
    raise ImportError('The LangChain adapter needs: pip install "veil[langchain]"') from exc

from pydantic import ConfigDict, Field

from veil.engine import Veil
from veil.streaming import StreamRestorer
from veil.vault import Vault


def _default_veil() -> Veil:
    from veil.config import build_detectors

    return Veil(build_detectors())  # same env-configured detectors as the proxy


def _map_strings(value: Any, fn) -> Any:
    """Apply `fn` to every string inside nested dicts/lists (tool-call arguments)."""
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, dict):
        return {k: _map_strings(v, fn) for k, v in value.items()}
    if isinstance(value, list):
        return [_map_strings(v, fn) for v in value]
    return value


def _map_content(content: str | list, fn) -> str | list:
    """Apply `fn` to the text of a message: a string, or the text parts of a list."""
    if isinstance(content, str):
        return fn(content)
    out = []
    for part in content:
        if isinstance(part, str):
            out.append(fn(part))
        elif isinstance(part, dict) and part.get("type") == "text":
            out.append({**part, "text": fn(part.get("text", ""))})
        else:
            out.append(part)  # images and other parts pass through untouched
    return out


class VeilChatModel(BaseChatModel):
    """A chat model that redacts every message before `llm` sees it and restores the answer."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    llm: Runnable  # a chat model, or one with tools bound (`model.bind_tools(...)`)
    veil: Veil = Field(default_factory=_default_veil)

    @property
    def _llm_type(self) -> str:
        return "veil"

    # ---------- message transforms ----------

    def _redact(self, messages: Sequence[BaseMessage], vault: Vault) -> list[BaseMessage]:
        def red(text: str) -> str:
            return self.veil.redact(text, vault).text

        out = []
        for msg in messages:
            update: dict[str, Any] = {"content": _map_content(msg.content, red)}
            if isinstance(msg, AIMessage) and msg.tool_calls:
                # Earlier turns: the real values the tools received must not go back out.
                update["tool_calls"] = [
                    {**call, "args": _map_strings(call["args"], red)} for call in msg.tool_calls
                ]
            out.append(msg.model_copy(update=update))
        return out

    def _restore(self, message: BaseMessage, vault: Vault) -> AIMessage:
        def res(text: str) -> str:
            return self.veil.restore(text, vault)

        update: dict[str, Any] = {"content": _map_content(message.content, res)}
        if isinstance(message, AIMessage) and message.tool_calls:
            update["tool_calls"] = [
                {**call, "args": _map_strings(call["args"], res)} for call in message.tool_calls
            ]
        restored = message.model_copy(update=update)
        if not isinstance(restored, AIMessage):
            restored = AIMessage(content=restored.content)
        return restored

    # ---------- LangChain hooks ----------

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        vault = Vault()
        answer = self.llm.invoke(self._redact(messages, vault), stop=stop, **kwargs)
        return ChatResult(generations=[ChatGeneration(message=self._restore(answer, vault))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        vault = Vault()
        answer = await self.llm.ainvoke(self._redact(messages, vault), stop=stop, **kwargs)
        return ChatResult(generations=[ChatGeneration(message=self._restore(answer, vault))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        vault = Vault()
        restorer = StreamRestorer(self.veil, vault)
        for chunk in self.llm.stream(self._redact(messages, vault), stop=stop, **kwargs):
            out = self._restore_chunk(chunk, restorer)
            if out is not None:
                if run_manager and isinstance(out.message.content, str):
                    run_manager.on_llm_new_token(out.message.content, chunk=out)
                yield out
        tail = restorer.flush()
        if tail:
            yield ChatGenerationChunk(message=AIMessageChunk(content=tail))

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        vault = Vault()
        restorer = StreamRestorer(self.veil, vault)
        async for chunk in self.llm.astream(self._redact(messages, vault), stop=stop, **kwargs):
            out = self._restore_chunk(chunk, restorer)
            if out is not None:
                if run_manager and isinstance(out.message.content, str):
                    await run_manager.on_llm_new_token(out.message.content, chunk=out)
                yield out
        tail = restorer.flush()
        if tail:
            yield ChatGenerationChunk(message=AIMessageChunk(content=tail))

    @staticmethod
    def _restore_chunk(chunk: BaseMessage, restorer: StreamRestorer) -> ChatGenerationChunk | None:
        text = chunk.content if isinstance(chunk.content, str) else ""
        released = restorer.feed(text) if text else ""
        tool_chunks = getattr(chunk, "tool_call_chunks", None) or []
        # Streamed tool-call arguments arrive as JSON fragments and are passed through
        # unrestored (a known limitation). Use .invoke() when tools need real values.
        if not released and not tool_chunks:
            return None
        return ChatGenerationChunk(
            message=AIMessageChunk(
                content=released,
                tool_call_chunks=tool_chunks,
                id=getattr(chunk, "id", None),
            )
        )

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> VeilChatModel:
        """Bind tools on the wrapped model, keeping the protection around it."""
        return VeilChatModel(llm=self.llm.bind_tools(tools, **kwargs), veil=self.veil)
