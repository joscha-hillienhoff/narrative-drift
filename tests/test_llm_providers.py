"""LLM backends without any network access: replay files, and Ollama and OpenRouter clients
against a stub HTTP server on localhost."""

import json
import socket
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from narrative_drift.cli import main
from narrative_drift.config import Settings
from narrative_drift.llm import providers
from narrative_drift.llm.providers import (
    CallError,
    Completion,
    OllamaProvider,
    OpenRouterProvider,
    ProviderConfigError,
    ProviderUnavailable,
    RecordingProvider,
    ReplayProvider,
    make_provider,
    replay_key,
    write_replay,
)


@dataclass
class Stub:
    """A local HTTP server that answers every POST with `status` and `body`."""

    url: str
    status: int = 200
    body: object = field(default_factory=dict)
    requests: list[tuple[str, dict, dict]] = field(default_factory=list)


@pytest.fixture
def stub() -> Iterator[Stub]:
    state = Stub(url="")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            state.requests.append(
                (self.path, dict(self.headers), json.loads(self.rfile.read(length)))
            )
            payload = json.dumps(state.body).encode()
            self.send_response(state.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    state.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield state
    server.shutdown()
    server.server_close()


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_replay_answers_from_a_recorded_reply(tmp_path: Path) -> None:
    write_replay(tmp_path, "model-a", "v1", "Say hi.", '{"hi": 1}', 12, 3, source="hand-written")
    completion = ReplayProvider("model-a", tmp_path).complete("Say hi.", "v1")
    assert completion.content == '{"hi": 1}'
    assert (completion.input_tokens, completion.output_tokens) == (12, 3)
    assert completion.cost_usd == 0.0
    assert completion.cache_hit


def test_replay_key_covers_model_version_and_prompt(tmp_path: Path) -> None:
    keys = {
        replay_key("model-a", "v1", "Say hi."),
        replay_key("model-b", "v1", "Say hi."),
        replay_key("model-a", "v2", "Say hi."),
        replay_key("model-a", "v1", "Say hi!"),
    }
    assert len(keys) == 4
    write_replay(tmp_path, "model-a", "v1", "Say hi.", "{}", 0, 0, source="hand-written")
    with pytest.raises(CallError, match=replay_key("model-a", "v2", "Say hi.")):
        ReplayProvider("model-a", tmp_path).complete("Say hi.", "v2")


def test_committed_replay_files_are_labelled_and_match_their_key() -> None:
    files = sorted((Path(__file__).parent / "fixtures" / "llm").glob("*.json"))
    assert files
    for path in files:
        record = json.loads(path.read_text())
        assert record["source"] == "hand-written"
        assert path.stem == replay_key(record["model"], record["prompt_version"], record["prompt"])
        json.loads(record["response"])


class FakeProvider:
    name = "ollama"
    model = "fake-model"

    def complete(self, prompt: str, prompt_version: str) -> Completion:
        return Completion(f'{{"echo": {json.dumps(prompt)}}}', 5, 2, 0.0, 1.0, cache_hit=False)


def test_recording_writes_replies_that_replay_returns(tmp_path: Path) -> None:
    recorder = RecordingProvider(FakeProvider(), tmp_path)
    recorded = recorder.complete("Echo me.", "v1")
    (path,) = tmp_path.glob("*.json")
    assert json.loads(path.read_text())["source"] == "recorded from ollama"
    replayed = ReplayProvider("fake-model", tmp_path).complete("Echo me.", "v1")
    assert replayed.content == recorded.content
    assert (replayed.input_tokens, replayed.output_tokens) == (5, 2)


def _make(name: str, model: str | None = None, key: str | None = None, record: bool = False):
    return make_provider(
        name,
        model,
        replay_dir=Path("replies"),
        ollama_url="http://localhost:11434",
        timeout=5,
        openrouter_api_key=key,
        record=record,
    )


def test_provider_selection() -> None:
    assert Settings(database_url="postgresql://unused").llm_provider == "replay"
    replay = _make("replay")
    assert isinstance(replay, ReplayProvider)
    assert replay.model == "hand-written"
    ollama = _make("ollama")
    assert isinstance(ollama, OllamaProvider)
    assert ollama.model == providers.DEFAULT_MODELS["ollama"]
    assert isinstance(_make("ollama", record=True), RecordingProvider)
    assert isinstance(_make("openrouter", "vendor/model", key="sk-test"), OpenRouterProvider)
    with pytest.raises(ProviderConfigError, match="real provider"):
        _make("replay", record=True)


def test_openrouter_is_refused_without_model_or_key() -> None:
    with pytest.raises(ProviderConfigError, match="no default model"):
        _make("openrouter", key="sk-test")
    with pytest.raises(ProviderConfigError, match="OPENROUTER_API_KEY"):
        _make("openrouter", "vendor/model")


def test_cli_refuses_openrouter_without_a_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", "postgresql+psycopg://unused@localhost/x")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    for command in ("label", "interpret"):
        with pytest.raises(SystemExit) as exit_info:
            main([command, "--provider", "openrouter", "--model", "vendor/model"])
        assert exit_info.value.code == 1
        assert "OPENROUTER_API_KEY" in capsys.readouterr().err


def test_openrouter_key_is_read_without_the_package_prefix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    key = Settings(database_url="postgresql://unused").openrouter_api_key
    assert key is not None
    assert key.get_secret_value() == "sk-test"


def test_ollama_client_sends_a_json_mode_chat_request(stub: Stub) -> None:
    stub.body = {
        "model": "tiny-model",
        "message": {"role": "assistant", "content": '{"label": "x"}'},
        "prompt_eval_count": 31,
        "eval_count": 7,
    }
    completion = OllamaProvider("tiny-model", stub.url + "/", timeout=5).complete("Name it.", "v1")
    assert completion.content == '{"label": "x"}'
    assert (completion.input_tokens, completion.output_tokens) == (31, 7)
    assert completion.cost_usd == 0.0
    assert not completion.cache_hit
    ((path, _, payload),) = stub.requests
    assert path == "/api/chat"
    assert payload["model"] == "tiny-model"
    assert payload["messages"] == [{"role": "user", "content": "Name it."}]
    assert payload["stream"] is False
    assert payload["format"] == "json"
    assert payload["options"] == {"temperature": 0}


def test_ollama_errors(stub: Stub) -> None:
    provider = OllamaProvider("tiny-model", stub.url, timeout=5)
    stub.status, stub.body = 404, {"error": "model 'tiny-model' not found"}
    with pytest.raises(ProviderUnavailable, match="not found"):
        provider.complete("Name it.", "v1")
    stub.status, stub.body = 500, {"error": "out of memory"}
    with pytest.raises(CallError, match="500"):
        provider.complete("Name it.", "v1")
    stub.status, stub.body = 200, {"done": True}
    with pytest.raises(CallError, match="unexpected Ollama reply"):
        provider.complete("Name it.", "v1")
    unreachable = OllamaProvider("tiny-model", f"http://127.0.0.1:{_closed_port()}", timeout=5)
    with pytest.raises(ProviderUnavailable, match="cannot reach"):
        unreachable.complete("Name it.", "v1")


def test_openrouter_client_reads_tokens_and_cost(
    stub: Stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(providers, "OPENROUTER_URL", stub.url + "/api/v1/chat/completions")
    stub.body = {
        "model": "vendor/model",
        "choices": [{"message": {"role": "assistant", "content": '{"label": "x"}'}}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 9, "cost": 0.00012},
    }
    provider = OpenRouterProvider("vendor/model", "sk-test", timeout=5)
    completion = provider.complete("Name it.", "v1")
    assert completion.content == '{"label": "x"}'
    assert (completion.input_tokens, completion.output_tokens) == (40, 9)
    assert completion.cost_usd == pytest.approx(0.00012)
    ((_, headers, payload),) = stub.requests
    assert headers["Authorization"] == "Bearer sk-test"
    assert payload["response_format"] == {"type": "json_object"}

    del stub.body["usage"]["cost"]
    assert provider.complete("Name it.", "v1").cost_usd is None
    stub.status, stub.body = 401, {"error": {"message": "invalid key"}}
    with pytest.raises(ProviderUnavailable, match="401"):
        provider.complete("Name it.", "v1")
