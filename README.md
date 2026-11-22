# narrative-drift

narrative-drift watches a stream of tech-news articles and flags when the story changes. It
clusters articles into topics as they arrive (DenStream on sentence embeddings, c-TF-IDF
keywords), tracks each topic's volume, vocabulary and semantic centroid, and flags births,
deaths, volume spikes and centroid drift. Each flag is traced back to the articles and keywords
that caused it. An optional LLM layer turns a flagged shift into a short before/after
explanation, checks that the cited terms really appear in the attributed articles, and records
the token cost of every call. It is designed to run end to end on a public TechCrunch dataset
that each user downloads, with a demo mode that needs no API key.

**Status: work in progress.** The repository currently contains the project skeleton: package,
database schema and CI. Ingestion, the topic model, shift detection, the LLM layer, the API and
the UI follow.

## Setup

Requirements: [uv](https://docs.astral.sh/uv/) and Docker with Compose.

```sh
uv sync
cp .env.example .env        # then replace the placeholder password in both places
docker compose up -d db
uv run narrative-drift db upgrade
```

`docker compose` starts PostgreSQL with pgvector on `127.0.0.1:5432`. The package reads its
settings from environment variables prefixed `NARRATIVE_DRIFT_` or from `.env`; see
`.env.example`. The schema is described in [docs/schema.md](docs/schema.md).

## Tests

```sh
uv run ruff check
uv run ruff format --check
uv run pytest
```

Database tests run against the database named by `NARRATIVE_DRIFT_TEST_DATABASE_URL` and are
skipped when it is unset. They migrate that database up and down, so point it at a disposable
database, not the one holding your data:

```sh
docker compose exec db createdb -U narrative_drift narrative_drift_test
NARRATIVE_DRIFT_TEST_DATABASE_URL=postgresql+psycopg://narrative_drift:change-me@localhost:5432/narrative_drift_test \
  uv run pytest
```

Install the Git hooks with `uv run pre-commit install`.

## Background

This project is a solo re-implementation that builds on an earlier team project; this repository
contains only newly written code.

## License

[MIT](LICENSE)
