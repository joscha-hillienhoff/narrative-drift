"""Runtime settings, read from environment variables and an optional `.env` file."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Settings for the package. Each field maps to `NARRATIVE_DRIFT_<FIELD>`."""

    model_config = SettingsConfigDict(
        env_prefix="NARRATIVE_DRIFT_",
        env_file=".env",
        # The shared .env also holds variables for docker-compose (POSTGRES_*).
        extra="ignore",
    )

    database_url: str
    """SQLAlchemy URL, e.g. `postgresql+psycopg://user:password@localhost:5432/narrative_drift`."""

    techcrunch_revision: str = "f1f4ced345899b75fa9b7dd4ba3b5a351ec6d993"
    """Commit of the Hugging Face dataset `EhsanShahbazi/techcrunch-articles` to download."""

    embedding_model: str = "BAAI/bge-m3"
    """sentence-transformers model on Hugging Face; its name is stored with every embedding."""

    embedding_revision: str | None = None
    """Model commit to load. Defaults to the commit pinned in `embed.PINNED_REVISIONS`."""

    embedding_max_tokens: int = 512
    """Input tokens per article; the rest of a long article is cut off."""

    llm_provider: Literal["replay", "ollama", "openrouter"] = "replay"
    """Backend of `label`, `interpret` and `briefing`. `openrouter` is paid and needs `llm_model`
    and `OPENROUTER_API_KEY`."""

    llm_model: str | None = None
    """Model name; defaults to `hand-written` for replay and `llama3.2:3b` for Ollama."""

    llm_replay_dir: Path = Path("llm-replay")
    """Directory of recorded replies, read by `replay` and written by `--record`."""

    ollama_url: str = "http://localhost:11434"

    llm_timeout_seconds: float = 120.0

    openrouter_api_key: SecretStr | None = Field(
        default=None, validation_alias="OPENROUTER_API_KEY"
    )
    """Read from `OPENROUTER_API_KEY`, without the package prefix."""

    api_cors_origins: Annotated[list[str], NoDecode] = []
    """Origins allowed to call the read API from a browser, comma-separated in the environment
    (`*` allows any). Empty, the API sends no CORS headers."""

    ui_dir: Path = Path("web/dist")
    """Build of the web UI, which `serve` serves at `/ui/` when it contains an `index.html`."""

    @field_validator("api_cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value
