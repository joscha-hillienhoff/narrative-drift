"""Runtime settings, read from environment variables and an optional `.env` file."""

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
