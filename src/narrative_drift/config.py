"""Runtime settings, read from environment variables and an optional `.env` file."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    """Backend of `label` and `interpret`. `openrouter` is paid and needs `llm_model` and
    `OPENROUTER_API_KEY`."""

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
