"""
Lightweight local Ollama HTTP client for PolicyQA-AI (Phase 4).

Uses ``requests`` and Ollama's native ``/api/chat`` endpoint with
non-streaming generation, ``temperature=0.0``, structured JSON schema
output (with graceful fallback to JSON mode / plain prompting), and
explicit error classification.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import requests

from .config import AppConfig

logger = logging.getLogger(__name__)


# ── Typed LLM exceptions ────────────────────────────────────────────


class LLMError(RuntimeError):
    """Base error for local LLM inference failures."""


class LLMConnectionError(LLMError):
    """Raised when the Ollama server cannot be reached."""


class LLMTimeoutError(LLMError):
    """Raised when Ollama inference exceeds the configured timeout."""


class LLMModelNotFoundError(LLMError):
    """Raised when the requested model is not available in Ollama."""


class LLMHTTPError(LLMError):
    """Raised on unexpected HTTP status codes from Ollama."""


class LLMMalformedResponseError(LLMError):
    """Raised when the Ollama response JSON lacks expected fields."""


# ── Response container ──────────────────────────────────────────────


@dataclass
class LLMResponse:
    """Result of a single non-streaming Ollama chat call."""

    content: str
    model: str
    latency_ms: float
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    used_fallback_format: bool = False
    http_attempts: int = 1


# ── URL normalization ───────────────────────────────────────────────


def normalize_ollama_base_url(base_url: str) -> str:
    """
    Normalize ``LLM_BASE_URL`` for Ollama's native ``/api/chat`` endpoint.

    * Strips trailing slashes.
    * Strips a trailing ``/v1`` suffix if the user supplied an OpenAI-
      compatible base URL so ``/api/chat`` always resolves cleanly.
    """
    url = (base_url or "http://localhost:11434").strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3].rstrip("/")
    return url


# ── OllamaClient ────────────────────────────────────────────────────


class OllamaClient:
    """Synchronous, CPU-friendly client for Ollama ``/api/chat``."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 640,
        num_ctx: int = 8192,
        timeout_seconds: int = 120,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = normalize_ollama_base_url(base_url or "http://localhost:11434")
        self.model = (model or "").strip()
        if not self.model:
            raise ValueError("LLM model name must be non-empty")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx
        self.timeout_seconds = timeout_seconds
        self._session = session or requests.Session()

    @classmethod
    def from_config(cls, config: AppConfig) -> OllamaClient:
        return cls(
            base_url=config.llm_base_url,
            model=config.llm_model,
            temperature=config.llm_temperature,
            max_tokens=config.llm_max_tokens,
            num_ctx=config.llm_num_ctx,
            timeout_seconds=config.llm_timeout_seconds,
        )

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """
        Send a single non-streaming chat request to ``/api/chat``.

        Tries structured JSON schema output first (if ``response_schema``
        is given), falling back once to ``format="json"`` or plain mode
        only if Ollama rejects the ``format`` parameter with HTTP 400.
        """
        endpoint = f"{self.base_url}/api/chat"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        options = {
            "temperature": self.temperature,
            "num_predict": self.max_tokens,
            "num_ctx": self.num_ctx,
        }

        if response_schema is not None:
            try:
                return self._post_chat(
                    endpoint, messages, options, fmt=response_schema, fallback=False, attempts=1
                )
            except LLMHTTPError as exc:
                if "400" in str(exc):
                    logger.warning(
                        "Structured schema rejected by Ollama (%s); falling back to JSON mode.",
                        exc,
                    )
                    return self._post_chat(
                        endpoint, messages, options, fmt="json", fallback=True, attempts=2
                    )
                raise

        return self._post_chat(endpoint, messages, options, fmt="json", fallback=False, attempts=1)

    def _post_chat(
        self,
        endpoint: str,
        messages: list[dict[str, str]],
        options: dict[str, Any],
        fmt: dict[str, Any] | str | None,
        fallback: bool,
        attempts: int = 1,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if fmt is not None:
            payload["format"] = fmt

        t0 = time.perf_counter()
        try:
            resp = self._session.post(
                endpoint,
                json=payload,
                timeout=self.timeout_seconds,
            )
        except requests.exceptions.Timeout as exc:
            raise LLMTimeoutError(
                f"Ollama request timed out after {self.timeout_seconds}s"
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise LLMConnectionError(
                f"Could not connect to Ollama at {self.base_url}: {exc}"
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise LLMHTTPError(f"HTTP request failed: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code == 404:
            raise LLMModelNotFoundError(
                f"Ollama model '{self.model}' not found (HTTP 404): {resp.text[:200]}"
            )
        if resp.status_code >= 400:
            body_lc = resp.text.lower()
            if "model" in body_lc and ("not found" in body_lc or "pull" in body_lc):
                raise LLMModelNotFoundError(
                    f"Ollama model '{self.model}' unavailable: {resp.text[:200]}"
                )
            raise LLMHTTPError(
                f"Ollama HTTP {resp.status_code}: {resp.text[:300]}"
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMMalformedResponseError(
                f"Ollama returned non-JSON body: {resp.text[:200]}"
            ) from exc

        if not isinstance(data, dict):
            raise LLMMalformedResponseError("Ollama response JSON is not an object")

        msg = data.get("message")
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
            raise LLMMalformedResponseError(
                f"Ollama response missing 'message.content': {list(data.keys())}"
            )

        return LLMResponse(
            content=msg["content"],
            model=str(data.get("model") or self.model),
            latency_ms=round(latency_ms, 2),
            prompt_eval_count=data.get("prompt_eval_count"),
            eval_count=data.get("eval_count"),
            used_fallback_format=fallback,
            http_attempts=attempts,
        )


# ── Backward-compatible functional stub ─────────────────────────────


def generate(prompt: str, system: str = "", temperature: float = 0.0) -> str:
    """Convenience wrapper using ``AppConfig`` defaults."""
    cfg = AppConfig()
    client = OllamaClient(
        base_url=cfg.llm_base_url,
        model=cfg.llm_model,
        temperature=temperature,
    )
    return client.chat(system_prompt=system, user_prompt=prompt).content
