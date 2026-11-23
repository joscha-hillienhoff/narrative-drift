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
extraction, the streaming topic model, shift detection with attribution, the LLM layer
(topic labels and shift interpretations), a read-only HTTP API and a web UI. The evaluation and
a self-contained demo follow.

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
uv run narrative-drift label                # optional: LLM topic labels
uv run narrative-drift interpret            # optional: LLM explanation of each signal
uv run narrative-drift llm costs            # calls, tokens and cost per provider and model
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

**Labels.** `label --run NAME` gives each topic a short name and a one-sentence description,
generated from its 15 keywords and the titles of its 8 articles nearest the topic's centre. A
topic is labelled at its first checkpoint with articles and again once its keywords have moved
away from those of its label (Jaccard overlap below 0.5), so most topics need one or two labels.

**Interpretations.** `interpret --run NAME` explains each signal from its attribution. A drift
prompt shows the keyword changes and the attributed articles and asks what the topic covered
before and after, and whether the articles cover a new event or subject (`content_shift`) or the
same subject framed differently (`narrative_shift`). A volume prompt asks the same, but also
allows `volume_change`, more or less coverage of the usual subject. A birth gets a description of
the new topic and a death a short retrospective, with no articles and no cause. Births within 60
days of a run's first period are skipped, since every topic is new at the start of a run, and so
is a drift without attributed articles; `--type` restricts the run to some signal types.

Every interpretation is checked against its evidence. The prompt lists the keywords and asks,
for each, which articles discuss it. *Term coverage* is the share of keywords the model cites
that really occur among the attributed articles' keyword tokens; below 0.8 the interpretation is
flagged as low grounding. The number of (keyword, article) pairs where the model's claim and the
keyword tokens disagree is stored as well. Prompts show no scores, and articles are referred to
by rank, so a rank the model makes up is dropped.

Both commands store each result once and request only what is missing, so they can be
interrupted and re-run; `--limit N` stops after N requests. Every answered request, even one
whose reply cannot be used, is a row in the cost ledger with its provider, model, prompt version,
tokens, cost, latency and whether it was replayed. `llm costs` sums the ledger per provider,
model and purpose.

**LLM providers.** `--provider` and `--model` (or `NARRATIVE_DRIFT_LLM_PROVIDER` and
`NARRATIVE_DRIFT_LLM_MODEL`) choose the backend:

| provider | what it does | cost |
|---|---|---|
| `replay` (default) | answers from recorded replies in `NARRATIVE_DRIFT_LLM_REPLAY_DIR` (`llm-replay`), keyed by a hash of model, prompt version and prompt; a prompt without a recorded reply fails | none, no network |
| `ollama` | a local [Ollama](https://ollama.com) server at `NARRATIVE_DRIFT_OLLAMA_URL`, default model `llama3.2:3b` | none, local |
| `openrouter` | [OpenRouter](https://openrouter.ai), only with an explicit `--model` and `OPENROUTER_API_KEY` | **paid**, per token |

To run the LLM layer locally and for free, install Ollama, pull a model and select it:

```sh
ollama pull llama3.2:3b
uv run narrative-drift label --provider ollama --model llama3.2:3b
uv run narrative-drift interpret --provider ollama --model llama3.2:3b
```

OpenRouter is opt-in: it is never the default, has no default model and is refused without a
key. Each call is billed to that key, and the ledger records the cost OpenRouter reports.

```sh
export OPENROUTER_API_KEY=...
uv run narrative-drift interpret --provider openrouter --model openai/gpt-4o-mini --limit 20
```

`--record` with `ollama` or `openrouter` also writes every reply to the replay directory, so the
same prompts can later be replayed at no cost. Recorded replies contain the prompts, and with them
article text, so the default directory `llm-replay/` is excluded from Git; keep recordings of
copyrighted articles out of the repository.

## API

`serve` starts a read-only HTTP API over the database, with the pipeline's results as JSON:

```sh
uv run narrative-drift serve                       # http://127.0.0.1:8000
uv run narrative-drift serve --host 0.0.0.0 --port 9000
```

Interactive documentation is served at `/docs` and the OpenAPI schema at `/openapi.json`. The
API has no endpoint that writes, runs a pipeline step or calls an LLM, and each request runs in a
read-only transaction. It has no authentication; keep it on a trusted network.

| endpoint | returns |
|---|---|
| `GET /system` | version, row counts, the latest checkpoint and the LLM cost summary from the ledger |
| `GET /runs`, `GET /runs/{run}` | topic runs with their period, checkpoints and signal counts |
| `GET /runs/{run}/topics` | topic states at a checkpoint (default the latest): label, description, article count, top keywords; `checkpoint_id`, `status`, `keywords`, `limit`, `offset` |
| `GET /runs/{run}/topics/{topic_id}` | a topic's labels and its volume and keywords at every checkpoint |
| `GET /runs/{run}/timeline` | article counts per topic for each checkpoint, plus shift markers; `since`, `until`, `topic_id` |
| `GET /shifts` | signals; `run`, `type`, `topic_id`, `since`, `until` (onset period), `order`, `limit`, `offset` |
| `GET /shifts/{signal_id}` | a signal with its keyword changes, attributed articles, interpretation, grounding score and LLM call (provider, model, tokens, cost) |
| `GET /articles/{article_id}`, `GET /articles/by-url?url=` | one article |

Lists are paged with `limit` (default 50, at most 200) and `offset` and answer with `items`,
`total`, `limit` and `offset`. Dates are `YYYY-MM-DD`, inclusive and in UTC. An unknown run,
checkpoint, topic, signal or article is a `404`; an invalid parameter is a `422`.

A browser app on another origin can call the API once its origin is listed, comma-separated, in
`NARRATIVE_DRIFT_API_CORS_ORIGINS` (for example `http://localhost:5173`; `*` allows any). By
default no CORS headers are sent.

## Web UI

The web UI in `web/` (React, Vite and TypeScript) shows what the pipeline found, read-only:

- **Topics**: the topics of a run at a checkpoint, largest first, with label (or top keywords
  while unlabelled), size and keywords.
- **Timeline**: articles per topic and checkpoint as a line chart with a marker at each shift's
  onset, filtered by date range and by up to eight topics.
- **Shifts**: signals filtered by type and onset, and per shift its keyword changes before and
  after, the attributed articles, the LLM interpretation with its term coverage and low-coverage
  flag, and the cost of the call.
- **Topic** and **article** pages, with a topic's label and keyword history, and a **System**
  page with row counts, runs and the LLM cost summary.

`serve` also serves a production build of the UI at `/ui/` (and redirects `/` there) whenever
`web/dist/index.html` exists; `NARRATIVE_DRIFT_UI_DIR` points it at another build. The UI calls
the API on the same origin, so no CORS setting is needed. Building needs Node.js 22.22 or later
(`web/.nvmrc` names the version CI uses):

```sh
cd web
npm ci
npm run build
cd ..
uv run narrative-drift serve        # UI at http://127.0.0.1:8000/ui/
```

For development, run the API and the Vite dev server side by side. The dev server reloads on
every change and forwards API requests to `NARRATIVE_DRIFT_API_URL` (default
`http://127.0.0.1:8000`); `npm run preview` serves the production build the same way.

```sh
uv run narrative-drift serve        # in one terminal
cd web && npm run dev               # in another: http://localhost:5173/ui/
```

### Docker

The `Dockerfile` builds the UI with Node and installs it with the package into a slim Python
image, which serves the API and the UI on port 8000. The `app` service in `docker-compose.yml`
runs it next to the database:

```sh
docker compose up -d --build                                   # db and app
docker compose run --rm app narrative-drift db upgrade         # once, on a new database
```

The UI is then at http://127.0.0.1:8000/ui/ (`APP_PORT` in `.env` changes the port). The image
can run the other pipeline commands too, for example
`docker compose run --rm app narrative-drift signals list`; it leaves out the optional
`embeddings` extra, so run `embed` outside the container.

## Tests

```sh
uv run ruff check
uv run ruff format --check
uv run pytest
```

Tests need no model download and make no network call: the embedding step is tested with a stub
encoder, the spaCy model is a regular dependency, the LLM layer runs on hand-written replay files
in `tests/fixtures/llm` written for the invented test stream, and the Ollama and OpenRouter
clients are tested against a local stub server. Database tests run against the database named by
`NARRATIVE_DRIFT_TEST_DATABASE_URL` and are skipped when it is unset. They migrate that database
up and down, so point it at a disposable database, not the one holding your data:

```sh
docker compose exec db createdb -U narrative_drift narrative_drift_test
NARRATIVE_DRIFT_TEST_DATABASE_URL=postgresql+psycopg://narrative_drift:change-me@localhost:5432/narrative_drift_test \
  uv run pytest
```

The UI has its own checks; its tests render the pages against mocked API responses:

```sh
cd web
npm run lint        # ESLint and Prettier
npm run typecheck
npm test
```

Install the Git hooks with `uv run pre-commit install`.

## Background

This project is a solo re-implementation that builds on an earlier team project; this repository
contains only newly written code.

## License

[MIT](LICENSE)
