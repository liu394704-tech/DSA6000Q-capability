"""Async OpenAI-compatible client with retry/backoff and per-model rate limiting.

All target models share a single relay endpoint (``RELAY_BASE_URL`` /
``RELAY_API_KEY``). The judge model can optionally use a separate endpoint
(``JUDGE_BASE_URL`` / ``JUDGE_API_KEY``); if those are unset the judge falls
back to the relay endpoint.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Any, Optional

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)


class LLMRequestError(RuntimeError):
    """Raised after retries are exhausted or for non-retryable HTTP errors."""


@dataclass
class ChatResponse:
    text: str
    raw: dict[str, Any]
    latency_s: float
    model_id: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


class OpenAICompatibleClient:
    """Minimal async chat-completions client for OpenAI-compatible APIs.

    We deliberately avoid the official ``openai`` SDK here so that the relay's
    quirks (header names, auth schemes, exotic ``model_id`` strings such as
    ``"Claude Code/claude-opus-4-7-cc"``) are easy to control end-to-end.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout_s: float = 120.0,
        max_retries: int = 4,
        per_model_concurrency: int = 4,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is empty; set RELAY_BASE_URL in the environment")
        if not api_key:
            raise ValueError("api_key is empty; set RELAY_API_KEY in the environment")

        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._per_model_concurrency = per_model_concurrency
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "OpenAICompatibleClient":
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout_s),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _semaphore_for(self, model_id: str) -> asyncio.Semaphore:
        if model_id not in self._semaphores:
            self._semaphores[model_id] = asyncio.Semaphore(self._per_model_concurrency)
        return self._semaphores[model_id]

    async def chat(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        seed: Optional[int] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> ChatResponse:
        if self._client is None:
            raise RuntimeError("OpenAICompatibleClient must be used as an async context manager")

        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if extra:
            payload.update(extra)

        url = f"{self._base_url}/chat/completions"
        sem = self._semaphore_for(model_id)

        async def _do_request() -> ChatResponse:
            t0 = time.perf_counter()
            assert self._client is not None
            resp = await self._client.post(url, json=payload)
            latency = time.perf_counter() - t0
            if resp.status_code >= 500 or resp.status_code in (408, 425, 429):
                raise httpx.HTTPStatusError(
                    f"retryable status {resp.status_code}: {resp.text[:300]}",
                    request=resp.request,
                    response=resp,
                )
            if resp.status_code >= 400:
                raise LLMRequestError(
                    f"non-retryable HTTP {resp.status_code} from {url}: {resp.text[:500]}"
                )
            data = resp.json()
            try:
                text = data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError) as e:
                raise LLMRequestError(f"malformed response: {data}") from e
            usage = data.get("usage") or {}
            return ChatResponse(
                text=text,
                raw=data,
                latency_s=latency,
                model_id=model_id,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
            )

        async with sem:
            try:
                async for attempt in AsyncRetrying(
                    reraise=True,
                    stop=stop_after_attempt(self._max_retries),
                    wait=wait_exponential(multiplier=2, min=2, max=32),
                    retry=retry_if_exception_type(
                        (httpx.HTTPStatusError, httpx.TransportError, httpx.TimeoutException)
                    ),
                ):
                    with attempt:
                        return await _do_request()
            except Exception as e:  # noqa: BLE001
                raise LLMRequestError(f"chat() failed for model {model_id}: {e}") from e
        raise LLMRequestError("unreachable")  # pragma: no cover


def build_relay_client(
    *,
    timeout_s: float = 120.0,
    max_retries: int = 4,
    per_model_concurrency: int = 4,
) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        base_url=os.environ.get("RELAY_BASE_URL", ""),
        api_key=os.environ.get("RELAY_API_KEY", ""),
        timeout_s=timeout_s,
        max_retries=max_retries,
        per_model_concurrency=per_model_concurrency,
    )


def build_judge_client(
    *,
    timeout_s: float = 120.0,
    max_retries: int = 4,
    per_model_concurrency: int = 4,
) -> OpenAICompatibleClient:
    base_url = os.environ.get("JUDGE_BASE_URL") or os.environ.get("RELAY_BASE_URL", "")
    api_key = os.environ.get("JUDGE_API_KEY") or os.environ.get("RELAY_API_KEY", "")
    return OpenAICompatibleClient(
        base_url=base_url,
        api_key=api_key,
        timeout_s=timeout_s,
        max_retries=max_retries,
        per_model_concurrency=per_model_concurrency,
    )
