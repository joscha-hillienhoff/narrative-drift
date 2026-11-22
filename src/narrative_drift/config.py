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
