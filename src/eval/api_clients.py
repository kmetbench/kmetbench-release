from __future__ import annotations

import logging
import os
import time
from typing import Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _resolve_chat_template_kwargs() -> dict[str, Any] | None:
    flag = os.environ.get("KMETBENCH_ENABLE_THINKING")
    if flag is None:
        return None
    if flag.lower() in {"1", "true", "yes", "on"}:
        return {"enable_thinking": True}
    if flag.lower() in {"0", "false", "no", "off"}:
        return {"enable_thinking": False}
    return None


def _is_thinking_mode_enabled() -> bool:
    flag = os.environ.get("KMETBENCH_ENABLE_THINKING", "")
    return flag.lower() in {"1", "true", "yes", "on"}


# Qwen3 official recommended sampling for thinking mode. Without these the
# model hits ramble loops on Korean QA (same phrase repeating until max_tokens)
# — verified empirically: T=0.1 ramble→empty at 8192 tokens; T=0.6 + top_k=20
# + presence_penalty=1.5 gives a clean answer in ~3K tokens.
THINKING_MODE_TEMPERATURE = 0.6
THINKING_MODE_TOP_P = 0.95
THINKING_MODE_TOP_K = 20
THINKING_MODE_PRESENCE_PENALTY = 1.5


class OpenAIClient:
    def __init__(self, api_key: str = "", base_url: str = "http://0.0.0.0:8192/v1", timeout: int = 60, max_retries: int = 3):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.max_retries = max_retries

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int | None = None,
    ) -> str:
        if model is None:
            raise ValueError("model must be provided")

        chat_template_kwargs = _resolve_chat_template_kwargs()
        thinking_enabled = _is_thinking_mode_enabled()

        effective_temperature = THINKING_MODE_TEMPERATURE if thinking_enabled else temperature
        effective_top_p = THINKING_MODE_TOP_P if thinking_enabled else top_p

        for attempt in range(self.max_retries):
            try:
                request_kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": effective_temperature,
                    "top_p": effective_top_p,
                }
                if max_tokens is not None:
                    request_kwargs["max_tokens"] = max_tokens
                extra_body: dict[str, Any] = {}
                if chat_template_kwargs is not None:
                    extra_body["chat_template_kwargs"] = chat_template_kwargs
                if thinking_enabled:
                    extra_body["top_k"] = THINKING_MODE_TOP_K
                    extra_body["presence_penalty"] = THINKING_MODE_PRESENCE_PENALTY
                if extra_body:
                    request_kwargs["extra_body"] = extra_body

                response = self.client.chat.completions.create(
                    **request_kwargs,
                )
                message = response.choices[0].message
                content = message.content or ""
                reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None) or ""
                if reasoning and not content.startswith(reasoning):
                    return f"<think>{reasoning}</think>{content}"
                return content
            except Exception as exc:
                logger.warning("Attempt %s failed: %s", attempt + 1, exc)
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2**attempt)


class ChatGPTClient:
    def __init__(
        self,
        api_key: str = "",
        base_url: str = "http://0.0.0.0:8192/v1",
        timeout: int = 60,
        max_retries: int = 10,
        thinking: bool = False,
    ):
        from openai import OpenAI

        if "google" in base_url:
            self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        else:
            self.client = OpenAI(api_key=api_key, timeout=timeout)
        self.max_retries = max_retries
        self.thinking = thinking

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.6,
        top_p: float = 0.95,
    ) -> tuple[str, Any]:
        if model is None:
            raise ValueError("model must be provided")

        for attempt in range(self.max_retries):
            try:
                if self.thinking:
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=messages,
                        reasoning_effort="high",
                    )
                else:
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=temperature,
                        top_p=top_p,
                        reasoning_effort="none",
                    )
                return response.choices[0].message.content or "", response
            except Exception as exc:
                logger.warning("Attempt %s failed: %s", attempt + 1, exc)
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(1)
