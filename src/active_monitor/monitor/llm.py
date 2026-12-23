"""Minimal chat-model interface.

Works with any OpenAI-compatible endpoint: OpenAI, OpenRouter, or a local
vLLM / SGLang server (``--base-url http://localhost:8000/v1``). The monitor
code only depends on :class:`ChatModel`, so tests use a scripted fake.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.calls += other.calls


@dataclass
class Completion:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # [{"id","name","arguments"(str)}]
    usage: Usage = field(default_factory=Usage)
    raw_message: dict[str, Any] = field(default_factory=dict)


class ChatModel(Protocol):
    name: str

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> Completion: ...


class OpenAIChatModel:
    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        retries: int = 4,
        extra_body: dict[str, Any] | None = None,
    ):
        from openai import OpenAI

        self.name = model
        self.client = OpenAI(
            base_url=base_url or os.environ.get("AM_BASE_URL"),
            api_key=api_key or os.environ.get("AM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY",
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries
        self.extra_body = extra_body or {}

    def complete(self, messages, tools=None) -> Completion:
        kwargs: dict[str, Any] = dict(
            model=self.name, messages=messages, temperature=self.temperature, max_tokens=self.max_tokens
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                r = self.client.chat.completions.create(**kwargs)
                break
            except Exception as e:  # rate limits, transient 5xx
                last = e
                time.sleep(min(30, 2**attempt))
        else:
            raise RuntimeError(f"model call failed after {self.retries} attempts: {last}")
        msg = r.choices[0].message
        tcs = [{"id": t.id, "name": t.function.name, "arguments": t.function.arguments or "{}"} for t in (msg.tool_calls or [])]
        u = r.usage
        usage = Usage(getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0, 1)
        raw = {"role": "assistant", "content": msg.content or ""}
        if tcs:
            raw["tool_calls"] = [
                {"id": t["id"], "type": "function", "function": {"name": t["name"], "arguments": t["arguments"]}} for t in tcs
            ]
        return Completion(content=msg.content or "", tool_calls=tcs, usage=usage, raw_message=raw)


class ScriptedModel:
    """Deterministic fake for tests: returns pre-written completions in order."""

    def __init__(self, completions: list[Completion], name: str = "scripted"):
        self.name = name
        self._c = list(completions)
        self.seen: list[list[dict[str, Any]]] = []

    def complete(self, messages, tools=None) -> Completion:
        self.seen.append(list(messages))
        if not self._c:
            return Completion(content="<score>50</score>")
        c = self._c.pop(0)
        if c.tool_calls and not c.raw_message:
            c.raw_message = {"role": "assistant", "content": c.content, "tool_calls": [
                {"id": t["id"], "type": "function", "function": {"name": t["name"], "arguments": t["arguments"]}}
                for t in c.tool_calls]}
        elif not c.raw_message:
            c.raw_message = {"role": "assistant", "content": c.content}
        return c
