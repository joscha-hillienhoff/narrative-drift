"""LLM backends behind one interface: recorded replies, a local Ollama server, OpenRouter.

`replay` is the default. It answers from JSON files keyed by a hash of the model, the prompt
version and the rendered prompt, makes no network call and costs nothing. `ollama` calls a local
Ollama server. `openrouter` is a paid API and is used only when it is selected explicitly, with
an explicit model and an `OPENROUTER_API_KEY`. A real backend can also record its replies as
replay files.
"""

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

REPLAY = "replay"
OLLAMA = "ollama"
OPENROUTER = "openrouter"
PROVIDERS = (REPLAY, OLLAMA, OPENROUTER)

DEFAULT_MODELS = {REPLAY: "hand-written", OLLAMA: "llama3.2:3b"}
"""Model used when none is configured. OpenRouter has none: a paid model is always chosen."""

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class LLMError(Exception):
    """Base class of the errors below."""


class ProviderConfigError(LLMError):
    """The requested provider cannot be used as configured."""


class ProviderUnavailable(LLMError):
    """The backend cannot serve any request: unreachable, unknown model or rejected key."""


class CallError(LLMError):
    """One request failed; other requests may still succeed."""


@dataclass(frozen=True)
class Completion:
    content: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    """None when a paid backend did not report the cost."""
    latency_ms: float
    cache_hit: bool
    """Served from a recorded reply instead of a model."""


class Provider(Protocol):
    name: str
    model: str

    def complete(self, prompt: str, prompt_version: str) -> Completion: ...


def replay_key(model: str, prompt_version: str, prompt: str) -> str:
    payload = json.dumps([model, prompt_version, prompt], ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def write_replay(
    directory: Path,
    model: str,
    prompt_version: str,
    prompt: str,
    response: str,
    input_tokens: int,
    output_tokens: int,
    source: str,
) -> Path:
    """Store a reply as a replay file; `source` says where it came from."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{replay_key(model, prompt_version, prompt)}.json"
    record = {
        "model": model,
        "prompt_version": prompt_version,
        "source": source,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "prompt": prompt,
        "response": response,
    }
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return path


class ReplayProvider:
    name = REPLAY

    def __init__(self, model: str, directory: Path) -> None:
        self.model = model
        self.directory = directory

    def complete(self, prompt: str, prompt_version: str) -> Completion:
        start = time.perf_counter()
        key = replay_key(self.model, prompt_version, prompt)
        path = self.directory / f"{key}.json"
        try:
            record = json.loads(path.read_text())
        except FileNotFoundError:
            raise CallError(
                f"no recorded reply {key} for model {self.model!r} in {self.directory}; "
                "record one with a real provider and --record"
            ) from None
        return Completion(
            content=record["response"],
            input_tokens=record["input_tokens"],
            output_tokens=record["output_tokens"],
            cost_usd=0.0,
            latency_ms=(time.perf_counter() - start) * 1000,
            cache_hit=True,
        )


def _post(url: str, payload: dict[str, Any], timeout: float, **kwargs: Any) -> dict[str, Any]:
    try:
        response = httpx.post(url, json=payload, timeout=timeout, **kwargs)
    except httpx.TransportError as error:
        raise ProviderUnavailable(f"cannot reach {url}: {error}") from error
    if response.status_code in (401, 402, 403, 404):
        raise ProviderUnavailable(f"{url} answered {response.status_code}: {response.text[:200]}")
    if response.is_error:
        raise CallError(f"{url} answered {response.status_code}: {response.text[:200]}")
    try:
        return response.json()
    except ValueError as error:
        raise CallError(f"{url} sent a body that is not JSON") from error


class OllamaProvider:
    """Ollama's chat endpoint, in JSON mode, at temperature 0."""

    name = OLLAMA

    def __init__(self, model: str, base_url: str, timeout: float) -> None:
        self.model = model
        self.url = base_url.rstrip("/") + "/api/chat"
        self.timeout = timeout

    def complete(self, prompt: str, prompt_version: str) -> Completion:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        }
        start = time.perf_counter()
        body = _post(self.url, payload, self.timeout)
        latency_ms = (time.perf_counter() - start) * 1000
        try:
            return Completion(
                content=body["message"]["content"],
                input_tokens=int(body.get("prompt_eval_count", 0)),
                output_tokens=int(body.get("eval_count", 0)),
                cost_usd=0.0,
                latency_ms=latency_ms,
                cache_hit=False,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise CallError(f"unexpected Ollama reply: {str(body)[:200]}") from error


class OpenRouterProvider:
    """OpenRouter's chat-completions endpoint, in JSON mode, at temperature 0. Paid."""

    name = OPENROUTER

    def __init__(self, model: str, api_key: str, timeout: float) -> None:
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def complete(self, prompt: str, prompt_version: str) -> Completion:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "temperature": 0,
        }
        start = time.perf_counter()
        body = _post(
            OPENROUTER_URL,
            payload,
            self.timeout,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        latency_ms = (time.perf_counter() - start) * 1000
        try:
            usage = body["usage"]
            cost = usage.get("cost")
            return Completion(
                content=body["choices"][0]["message"]["content"],
                input_tokens=int(usage["prompt_tokens"]),
                output_tokens=int(usage["completion_tokens"]),
                cost_usd=None if cost is None else float(cost),
                latency_ms=latency_ms,
                cache_hit=False,
            )
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise CallError(f"unexpected OpenRouter reply: {str(body)[:200]}") from error


class RecordingProvider:
    """A real backend whose replies are also written as replay files."""

    def __init__(self, inner: Provider, directory: Path) -> None:
        self.inner = inner
        self.name = inner.name
        self.model = inner.model
        self.directory = directory

    def complete(self, prompt: str, prompt_version: str) -> Completion:
        completion = self.inner.complete(prompt, prompt_version)
        write_replay(
            self.directory,
            self.model,
            prompt_version,
            prompt,
            completion.content,
            completion.input_tokens,
            completion.output_tokens,
            source=f"recorded from {self.name}",
        )
        return completion


def make_provider(
    name: str,
    model: str | None,
    *,
    replay_dir: Path,
    ollama_url: str,
    timeout: float,
    openrouter_api_key: str | None,
    record: bool = False,
) -> Provider:
    """The backend `name` for `model` (or the backend's default model).

    OpenRouter is refused unless a model is given and an API key is set, so it is never used
    by accident.
    """
    if name == REPLAY:
        if record:
            raise ProviderConfigError("--record needs a real provider (ollama or openrouter)")
        return ReplayProvider(model or DEFAULT_MODELS[REPLAY], replay_dir)
    if name == OLLAMA:
        provider: Provider = OllamaProvider(model or DEFAULT_MODELS[OLLAMA], ollama_url, timeout)
    elif name == OPENROUTER:
        if not model:
            raise ProviderConfigError(
                "openrouter is a paid API and has no default model; choose one with --model "
                "or NARRATIVE_DRIFT_LLM_MODEL"
            )
        if not openrouter_api_key:
            raise ProviderConfigError(
                "openrouter needs the environment variable OPENROUTER_API_KEY"
            )
        provider = OpenRouterProvider(model, openrouter_api_key, timeout)
    else:
        raise ProviderConfigError(f"unknown provider {name!r}; choose one of {PROVIDERS}")
    return RecordingProvider(provider, replay_dir) if record else provider
