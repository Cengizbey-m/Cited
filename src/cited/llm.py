"""A small client for any endpoint that speaks the OpenAI chat format: Ollama on this machine, or a hosted model."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Protocol

import httpx

RETRY_ON = {429, 500, 502, 503, 504}
MAX_TOKENS = 4000  # a model that thinks first spends this on its thoughts too, so it is far above what an answer needs


class ModelError(RuntimeError):
    """The model server failed or answered with something that is not the JSON it was asked for."""


class ChatModel(Protocol):
    def json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]: ...

    def variant(self, api_key: str | None = None, chat_model: str | None = None) -> ChatModel:
        """The same model for one request, with that request's own key or another model behind the same address."""
        ...


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    chat_model: str
    timeout: float
    reasoning: str = "none"  # sent as reasoning_effort; "omit" for a server that does not know the field
    tries: int = 5  # fewer where somebody is waiting for the answer
    models: tuple[str, ...] = ()  # everything a caller may choose from; the first one is chat_model

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ.get
        models = tuple(name.strip() for name in env("CITED_MODEL", "qwen3:4b").split(","))
        return cls(
            base_url=env("CITED_BASE_URL", "http://localhost:11434/v1").rstrip("/"),
            api_key=env("CITED_API_KEY", "not-needed-locally"),
            chat_model=models[0],
            timeout=float(env("CITED_TIMEOUT", "300")),
            reasoning=env("CITED_REASONING", "none"),
            tries=int(env("CITED_TRIES", "5")),
            models=models,
        )


class OpenAICompatible:
    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.settings = settings or Settings.from_env()
        self._client = client or httpx.Client(timeout=self.settings.timeout)
        self._sleep = sleep

    def variant(self, api_key: str | None = None, chat_model: str | None = None) -> OpenAICompatible:
        mine = self.settings
        settings = replace(mine, api_key=api_key or mine.api_key, chat_model=chat_model or mine.chat_model)
        return OpenAICompatible(settings, self._client, self._sleep)

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.settings.base_url}/{path}"
        headers = {"Authorization": f"Bearer {self.settings.api_key}"}
        try:
            for attempt in range(1, self.settings.tries + 1):
                response = self._client.post(url, json=body, headers=headers)
                if response.status_code not in RETRY_ON or attempt == self.settings.tries:
                    break
                self._sleep(_pause(response, attempt))
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise ModelError(f"{path}: {self._reason(error)}") from error

    def _reason(self, error: Exception) -> str:
        """What the server said, for whoever runs this. A server may repeat the key it was sent, so that is taken out."""
        if not isinstance(error, httpx.HTTPStatusError):
            return type(error).__name__
        said = " ".join(error.response.text.split())
        return f"{error.response.status_code} {said}".replace(self.settings.api_key, "[key]")[:500]

    def json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        body = {
            "model": self.settings.chat_model,
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": schema}},
        }
        if self.settings.reasoning != "omit":
            body["reasoning_effort"] = self.settings.reasoning
        data = self._post("chat/completions", body)
        try:
            reply = json.loads(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise ModelError("the model did not return the requested JSON") from error
        if not isinstance(reply, dict):
            raise ModelError("the model returned JSON that is not an object")
        return reply


def _pause(response: httpx.Response, attempt: int) -> float:
    """What the server asks for. Without a hint: longer after a 429, because free quotas count per minute. At most a minute."""
    asked = response.headers.get("retry-after", "")
    if asked.isdigit():
        return min(float(asked), 60.0)
    return 15.0 * attempt if response.status_code == 429 else 2.0**attempt
