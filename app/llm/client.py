from __future__ import annotations

import json
from typing import Protocol
from urllib import error, request
from urllib.parse import urlparse


class LLMUnavailableError(RuntimeError):
    """Raised when configured generation cannot be performed."""


class LLMClient(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


class ConfiguredLLMClient:
    """Small client for OpenAI-compatible chat-completions endpoints."""

    def __init__(self, provider: str, model: str, api_key: str, timeout_seconds: int = 120) -> None:
        self.provider = provider.strip().lower()
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if not self.provider or not self.model or not self.api_key:
            raise LLMUnavailableError("LLM provider, model, and API key are required")
        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 1024,
        }).encode("utf-8")
        http_request = request.Request(
            self._completion_endpoint(),
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "SANKALP-Parliamentary-QA/1.0",
            },
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (error.HTTPError, error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LLMUnavailableError("LLM request failed") from exc
        try:
            content = str(body["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMUnavailableError("LLM response did not contain message content") from exc
        if not content:
            raise LLMUnavailableError("LLM response did not contain message content")
        return content

    def _completion_endpoint(self) -> str:
        if self.provider == "openai":
            return "https://api.openai.com/v1/chat/completions"

        parsed = urlparse(self.provider)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise LLMUnavailableError(f"Unsupported LLM provider: {self.provider}")
        base_url = self.provider.rstrip("/")
        if not base_url.endswith("/chat/completions"):
            base_url = f"{base_url}/chat/completions"
        return base_url
