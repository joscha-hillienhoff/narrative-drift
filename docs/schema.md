# Database schema

PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension. The schema is
managed by Alembic migrations in `src/narrative_drift/migrations/versions/`; the baseline is
revision `0001`, and `0002` adds source metadata to `articles`. Apply them with
`narrative-drift db upgrade`.

| table | one row per | written by |
|---|---|---|
| `articles` | ingested article | ingestion and cleaning |
| `article_embeddings` | article and embedding model | embedding step |
| `topic_checkpoints` | run and period of the streaming topic model | topic model |
| `topic_states` | topic in a checkpoint | topic model |
| `shift_signals` | detected shift for a topic in a checkpoint | shift detection |
| `llm_calls` | LLM request | LLM layer (cost ledger) |

## `articles`

| column | type | notes |
|---|---|---|
| `id` | bigint identity | primary key |
| `source` | text | dataset or feed the article came from |
| `url` | text | unique; canonical article URL |
| `title` | text | |
| `title_key` | text | indexed; title case-folded with punctuation removed, used for de-duplication |
| `description` | text, nullable | summary supplied by the source |
| `published_at` | timestamptz | indexed; drives period slicing |
| `categories` | text[] | as supplied by the source; empty when unknown |
| `keywords` | text[] | tags supplied by the source, not the model's extracted keywords |
| `body` | text | text as ingested |
| `clean_text` | text, nullable | body after cleaning; null until the cleaning step ran |
| `content_hash` | text | indexed; hash of the normalised text, used for de-duplication |
| `created_at` | timestamptz | insertion time |

## `article_embeddings`

Primary key `(article_id, model_name)`, so several models can be stored side by side.
`embedding` is an untyped `vector` because the dimension depends on the configured model; an
approximate-nearest-neighbour index needs a fixed dimension and is added per model when required.
Rows are deleted with their article.

## `topic_checkpoints`

One row per processed period of a named run (`run_name`), unique on `(run_name, period_end)`.
`params` holds the run configuration as JSON; `model_state` is the serialised streaming model, so
a run can resume from its last checkpoint.

## `topic_states`

Primary key `(checkpoint_id, topic_id)`. Holds the per-topic snapshot at a checkpoint: article
count, centroid (`vector`), weighted keywords (JSON list) and an optional label. Rows are deleted
with their checkpoint.

## `shift_signals`

A signal for one topic at one checkpoint. `signal_type` is one of `birth`, `death`, `volume`,
`drift`; `score` is the type-specific strength; `attribution` (JSON) records the articles and
keywords that caused it. Rows are deleted with their checkpoint.

## `llm_calls`

Ledger of every LLM request: `provider`, `model`, `prompt_version`, `purpose`, token counts and
`cost_usd` (zero for local and replayed responses). Token counts and cost must be non-negative.
