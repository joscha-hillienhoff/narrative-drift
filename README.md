# narrative-drift

narrative-drift watches a stream of tech-news articles and flags when the story changes. It
clusters articles into topics as they arrive (DenStream on sentence embeddings, c-TF-IDF
keywords), tracks each topic's volume, vocabulary and semantic centroid, and flags births,
deaths, volume spikes and centroid drift. Each flag is traced back to the articles and keywords
that caused it. An optional LLM layer turns a flagged shift into a short before/after
explanation, checks that the cited terms really appear in the attributed articles, and records
the token cost of every call. It is designed to run end to end on a public TechCrunch dataset
that each user downloads, with a demo mode that needs no API key.

**Status: work in progress.** The repository currently contains the project skeleton (package,
database schema, CI), article ingestion with cleaning and de-duplication, embeddings, keyword
extraction, the streaming topic model, and shift detection with attribution. The LLM layer, the
API and the UI follow.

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

## Data

The primary corpus is the Hugging Face dataset
[`EhsanShahbazi/techcrunch-articles`](https://huggingface.co/datasets/EhsanShahbazi/techcrunch-articles):
about 275,000 TechCrunch articles in Parquet with URL, title, description, publication time,
categories, keywords and full body text. The dataset is gated. Request access on its page with
your own Hugging Face account, then authenticate with `uv run hf auth login` or by setting
`HF_TOKEN`.

The article text is copyrighted by its publisher. This repository never contains or
redistributes it: `ingest` downloads the files into your local Hugging Face cache, at the dataset
revision pinned in `NARRATIVE_DRIFT_TECHCRUNCH_REVISION`, and loads them into your own database.
Tests use small invented articles.

```sh
uv run narrative-drift db upgrade
uv run narrative-drift ingest techcrunch                       # 2022-01-01 to 2026-02-15
uv run narrative-drift ingest techcrunch --since 2025-01-01 --until 2025-03-31 --limit 5000
```

`--since` and `--until` are inclusive publication days (UTC); `--limit` keeps the earliest N
articles of that range; `--data-dir` reads already downloaded Parquet files instead. Each body is
cleaned (HTML tags, embedded script debris, event-promo copy, whitespace). Articles without a URL,
title, body or readable publication time are skipped, and so are duplicates of an article already
kept, by canonical URL, normalised title or hash of the cleaned text. The command reports each
count. Re-running it is safe: articles already in the database count as duplicates.

## Pipeline

After ingestion, three steps turn articles into topics and a fourth flags their shifts. Each
processes only what is missing, commits batch by batch and can be interrupted and re-run.

```sh
uv sync --extra embeddings                  # sentence-transformers, needed by `embed` only
uv run narrative-drift keywords             # spaCy keyword text for every cleaned article
uv run narrative-drift embed                # sentence embedding per article (pgvector)
uv run narrative-drift topics run --period week
uv run narrative-drift topics quality       # cluster-quality table per checkpoint
uv run narrative-drift signals run          # births, deaths, volume spikes and centroid drift
uv run narrative-drift signals list --type drift --type volume
```

**Keywords.** spaCy (`en_core_web_sm`) tags the title and cleaned body. Multi-word names of
organisations, products, people and places become single tokens such as `elon_musk`; of the other
words only nouns (as lemmas) and proper nouns are kept, without stop words, numbers, generic
news vocabulary and the publisher's own name. The token string is stored in
`articles.keyword_text` and feeds the topic keywords.

**Embeddings.** The default model is [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3), set by
`NARRATIVE_DRIFT_EMBEDDING_MODEL`. It runs slowly on a CPU; for quick runs use
`BAAI/bge-small-en-v1.5`. Both are loaded at a pinned Hugging Face commit; any other
sentence-transformers model needs `NARRATIVE_DRIFT_EMBEDDING_REVISION`. The text embedded is the
title and cleaned body, cut to `NARRATIVE_DRIFT_EMBEDDING_MAX_TOKENS` (512) tokens. Each embedding
is stored under its model name, so several models can coexist; `--batch-size` and `--limit`
control a run.

**Topics.** The streaming topic model runs DenStream on PCA-reduced embeddings. Each period's
articles join, grow or start micro-clusters, and clusters that stop receiving articles fade and
are retired. A topic is a potential micro-cluster with a stable ID, and topics with close centres
form macro clusters. Each topic keeps a faded c-TF-IDF keyword state with hysteresis, so its
keyword list changes only when the vocabulary really shifts. The first periods of a new run (at
least 2,000 articles) fit the PCA projection, the cluster radius and the vocabulary. Each period
is then committed as a checkpoint holding the model state, the topic states (articles, centroid,
keywords, status, macro cluster) and the topic of every article in it.

`topics run` processes complete periods (`day`, `week` or `month`, in UTC) from `--since` to
`--until`. Both default to the first and last day of articles that have keyword text and an
embedding. A run is named by `--run` (default `default`) and keeps its period, embedding model and
parameters for life. Running it again resumes after its latest checkpoint, so
`topics run --until 2024-06-30` followed by `topics run` gives the same topics as one run to the
end. Articles added later to an already processed period are not picked up by that run.

`topics quality --run NAME` prints, per checkpoint, the articles, the topics they were assigned
to, the outlier share, the silhouette and Davies-Bouldin index of the assigned articles in the
PCA space, and the adjusted Rand index (ARI) between the previous period's assignments and the
same articles assigned again by this checkpoint's model.

**Signals.** `signals run --run NAME` reads the topic states of every checkpoint of a topic run
and flags four kinds of shift per topic. A *birth* is a topic's first period and a *death* the
period it was retired. A *volume* signal fires when a topic's article count deviates from its
own previous 7 periods by a z-score of at least 2 and by at least 4 articles. A *drift* signal
fires when the distance between the topic's centroid now and 7 periods earlier exceeds the
topic's own earlier distances at that lag by a z-score of at least 2, with at least 3 new
articles in between. A drift episode that lasts several periods yields one signal from its onset,
whose last period moves on while the episode lasts. A window with a missing period (no articles
at all) is skipped rather than stretched.

Each signal is traced back to its causes. Its keywords are those whose c-TF-IDF weight changed
most between the compared periods (entered, left, rose or fell). Its articles are those assigned
to the topic in the signal's window, nearest to the topic's centroid or, for a drift, furthest
along the centroid's movement. Signals, parameters and attribution are stored per checkpoint
(see [docs/schema.md](docs/schema.md)); re-running processes only new checkpoints, and gives the
same result as one pass. Parameters are kept per run; `--recompute` replaces a run's signals.

`signals list` prints the signals of a run with their onset, the last period of a drift episode,
the score, the main keyword changes and the best-ranked article; `--type` restricts the table to
`birth`, `death`, `volume` or `drift` and can be repeated.

## Tests

```sh
uv run ruff check
uv run ruff format --check
uv run pytest
```

Tests need no model download: the embedding step is tested with a stub encoder, and the spaCy
model is a regular dependency. Database tests run against the database named by
`NARRATIVE_DRIFT_TEST_DATABASE_URL` and are skipped when it is unset. They migrate that database
up and down, so point it at a disposable database, not the one holding your data:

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
