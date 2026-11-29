# Database schema

PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension. The schema is
managed by Alembic migrations in `src/narrative_drift/migrations/versions/`; the baseline is
revision `0001`, `0002` adds source metadata to `articles`, `0003` adds keyword text, topic
status and macro cluster, and topic assignments, `0004` adds shift-signal episodes with their
attributed articles and keywords, `0005` adds topic labels, shift interpretations and the
ledger's latency and cache hits, `0006` adds user topics with their results, `0007` adds
daily briefings, and `0008` adds the interpretations of user-topic shifts. Apply them with
`narrative-drift db upgrade`.

| table | one row per | written by |
|---|---|---|
| `articles` | ingested article | ingestion and cleaning |
| `article_embeddings` | article and embedding model | embedding step |
| `topic_checkpoints` | run and period of the streaming topic model | topic model |
| `topic_states` | topic in a checkpoint | topic model |
| `topic_assignments` | article in a checkpoint | topic model |
| `signal_checkpoints` | checkpoint processed by shift detection | shift detection |
| `shift_signals` | detected shift of a topic, from its onset checkpoint | shift detection |
| `shift_signal_articles` | article attributed to a signal | shift detection |
| `shift_signal_keywords` | keyword change attributed to a signal | shift detection |
| `llm_calls` | answered LLM request | LLM layer (cost ledger) |
| `topic_labels` | label of a topic, from the checkpoint it was generated at | topic labelling |
| `shift_interpretations` | interpreted shift signal | shift interpretation |
| `shift_interpretation_articles` | summary of an attributed article in an interpretation | shift interpretation |
| `user_topics` | topic defined by a user | API |
| `user_topic_runs` | user topic computed in a run | user topics |
| `user_topic_articles` | article matched to a user topic, in its checkpoint | user topics |
| `user_topic_states` | user topic in a checkpoint, from its first match on | user topics |
| `user_topic_signals` | detected shift of a user topic | user topics |
| `user_topic_signal_articles` | article attributed to a user topic's signal | user topics |
| `user_topic_signal_keywords` | keyword change attributed to a user topic's signal | user topics |
| `user_topic_shift_interpretations` | interpreted signal of a user topic | shift interpretation |
| `user_topic_shift_interpretation_articles` | summary of an attributed article in a user topic's interpretation | shift interpretation |
| `daily_briefings` | briefing of a day in a run | daily briefing |
| `daily_briefing_items` | topic, user topic, shift or outlier shown in a briefing's prompt | daily briefing |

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
| `keyword_text` | text, nullable | space-separated keyword tokens; null until the keyword step ran |
| `created_at` | timestamptz | insertion time |

## `article_embeddings`

Primary key `(article_id, model_name)`, so several models can be stored side by side.
`embedding` is an untyped `vector` because the dimension depends on the configured model; an
approximate-nearest-neighbour index needs a fixed dimension and is added per model when required.
Rows are deleted with their article.

## `topic_checkpoints`

One row per processed period of a named run (`run_name`), unique on `(run_name, period_end)`.
`params` holds the run configuration as JSON (period, embedding model, model parameters);
`model_state` is the pickled streaming model as of the end of the period (PCA projection,
DenStream micro-clusters and radius, keyword state, topic IDs), so a run can resume from its
last checkpoint: `topics run` and the daily `update` continue from the latest one, and `update`
refuses a run whose `params` differ from the current settings. Periods without articles get no
checkpoint. `created_at` is when the checkpoint was written; the latest one is the run's last
update, shown by the API with the run's last processed day (the day before the latest
`period_end`). User-topic results older than it are recomputed by `update`.

## `topic_states`

Primary key `(checkpoint_id, topic_id)`. Holds the per-topic snapshot at a checkpoint for every
topic the model tracks, including topics without new articles: `article_count` (articles
assigned in this period), `centroid` (`vector`, in the run's PCA space), `keywords` (JSON list of
`{"term", "weight"}`, best first, weighted by c-TF-IDF), `status` (`active`, or `retired` in the
period the topic faded out; a retired topic has no later rows), `macro_id` (macro cluster within
this checkpoint, not stable across checkpoints; null when retired). Rows are deleted with their
checkpoint. Labels are kept in `topic_labels`.

## `topic_assignments`

Primary key `(checkpoint_id, article_id)`: the topic of each article processed in the
checkpoint's period. `topic_id` is null for an outlier; `distance` is the distance to the nearest
topic centre in the run's PCA space (null while no topic exists). Rows are deleted with their
checkpoint or article.

## `signal_checkpoints`

One row per checkpoint that shift detection has processed, whether or not it produced a signal.
`params` holds the detection parameters as JSON; all checkpoints of a run share them. Rows are
deleted with their checkpoint.

## `shift_signals`

A shift of one topic (`topic_id`), unique on `(checkpoint_id, topic_id, signal_type)`.
`signal_type` is one of:

| type | fires when | `score` | `details` |
|---|---|---|---|
| `birth` | the topic's first checkpoint | articles in that period | `articles` |
| `death` | the period the topic was retired | articles over its life | `articles`, `periods` |
| `volume` | article count against the trailing window | z-score | `articles`, `mean`, `stddev`, `direction` |
| `drift` | centroid distance at the lag against the topic's earlier distances | z-score | `distance`, `mean`, `stddev`, `articles` |

`checkpoint_id` is the onset. A drift episode that stays above the threshold in consecutive
periods is one row, and `last_checkpoint_id` is its latest period so far; for every other type it
equals `checkpoint_id`. `reference_checkpoint_id` is the checkpoint the keywords and centroid are
compared with: the lag period for a drift, the previous period for a volume signal, the last
period with articles for a death, and null for a birth. Rows are deleted with their checkpoints.

## `shift_signal_articles`

Primary key `(signal_id, article_id)`: the articles that explain a signal, best first by `rank`.
Candidates are the articles assigned to the topic in the onset period (birth, volume), in the
periods after the reference up to the onset (drift), or in the reference period (death).
`distance` is the distance to the topic's centroid at the onset, in the run's PCA space; a drift
ranks its articles by `displacement`, their distance along the centroid's movement measured from
the reference centroid, and every other type by `distance`. Rows are deleted with their signal
or article.

## `shift_signal_keywords`

Primary key `(signal_id, term)`: the keywords whose c-TF-IDF weight changed most between the
reference and the onset. `change` is `entered` or `left` (on one side of the topic's keyword
list only), `rose` or `fell` (on both); `weight_before`/`rank_before` and
`weight_after`/`rank_after` are null on the side where the term is missing. A birth lists its
keywords as `entered`, a death its last keywords as `left`. Rows are deleted with their signal.

## `llm_calls`

Ledger of every LLM request that got an answer, including answers that could not be used:
`provider` (`replay`, `ollama` or `openrouter`), `model`, `prompt_version`, `purpose`
(`topic_label`, `interpret_<signal type>`, `interpret_user_<signal type>` or `daily_briefing`), `input_tokens` and `output_tokens` as reported by
the backend (as recorded, for a replayed reply), `cost_usd` (zero for replay and Ollama; null
when a paid backend reported no cost), `latency_ms` and `cache_hit` (true when the reply came
from a replay file rather than a model). Token counts and cost must be non-negative.

## `topic_labels`

Primary key `(checkpoint_id, topic_id)`: a short `label` (at most 60 characters) and a
one-sentence `description` of a topic, generated at that checkpoint from `keywords` (JSON list of
the terms in the prompt) and the titles of its articles nearest the topic's centre. A topic is
labelled at its first checkpoint with articles and again once its keywords have moved away from
those of its label; the label in effect at a checkpoint is the topic's latest at or before it.
`llm_call_id` references the ledger row with the model, prompt version and cost. Rows are
deleted with their checkpoint.

## `shift_interpretations`

Primary key `signal_id`: the interpretation of a shift signal, generated once. Which text columns
are set depends on the signal type:

| type | `summary` | `before_summary` | `after_summary` | `classification` |
|---|---|---|---|---|
| `birth` | what the new topic covers | | | |
| `death` | retrospective, without a cause | | | |
| `volume` | | what the topic usually covers | what this period's articles cover | `volume_change`, `content_shift` or `narrative_shift` |
| `drift` | | before the shift | after the shift | `content_shift` or `narrative_shift` |

`justification` supports the classification. A `content_shift` is a new event or subject, a
`narrative_shift` the same subject framed differently, and a `volume_change` more or less
coverage of the usual subject. The classification is the model's judgement; it is not checked.

The grounding columns are set for birth, volume and drift, whose prompts list keywords and
articles and ask which articles discuss each keyword. `term_coverage` is the share of keywords
the model cites for at least one article that occur among the keyword tokens
(`articles.keyword_text`) of at least one attributed article; it is null when the model cites
none. `coverage_disagreements` counts the (keyword, article) pairs, out of every keyword crossed
with every article in the prompt, on which the model and the keyword tokens disagree.
`low_grounding` is true when `term_coverage` is below 0.8. `grounding` holds the detail as JSON,
per keyword: `term`, `cited_in` and `found_in` (article IDs). `llm_call_id` references the ledger
row. Rows are deleted with their signal.

## `shift_interpretation_articles`

Primary key `(signal_id, article_id)`: the model's short `summary` of an attributed article,
for interpretations whose prompt showed articles. Rows are deleted with their interpretation or
article.

## `user_topics`

A topic defined by a user: a unique `name`, a `description` (empty by default) and at least one
entry in `keywords`, words or phrases matched as whole words, ignoring case. It belongs to no
run; `updated_at` changes with every edit. Deleting a user topic deletes all its results below.

## `user_topic_runs`

Primary key `(user_topic_id, run_name)`: a user topic's results in a run exist once this row
does. `keyword_articles` counts the run's articles containing a keyword and `matched_articles`
those that match; `threshold` is the cosine distance to the seed (the keyword articles' mean
embedding) up to which other articles match, null when there are too few keyword articles for a
seed. `params` holds the matching and detection parameters as JSON. A recomputation replaces the
row and every result of the topic in the run.

## `user_topic_articles`

Primary key `(user_topic_id, checkpoint_id, article_id)`: an article matched to a user topic, in
the checkpoint of its period. `distance` is its cosine distance to the seed and `keyword_hit`
whether it contains a keyword. Rows are deleted with their topic, checkpoint or article.

## `user_topic_states`

Primary key `(user_topic_id, checkpoint_id)`: one row per checkpoint from the topic's first match
on, including periods without matches. `article_count` counts the period's matched articles and
`window_articles` those of the trailing window of `window_periods` periods; `mean_distance` is
their mean distance to the seed, null while the window is empty, and `keywords` their c-TF-IDF
keywords as JSON (`term`, `weight`), carried forward while the window is empty.

## `user_topic_signals`, `user_topic_signal_articles`, `user_topic_signal_keywords`

The shifts of user topics, shaped like `shift_signals`, `shift_signal_articles` and
`shift_signal_keywords` with `user_topic_id` in place of `topic_id`. Only `volume` and `drift`
occur, unique on `(user_topic_id, checkpoint_id, signal_type)`; their candidates are the topic's
matched articles, and `distance` is measured to the user topic's centroid in the run's PCA space.

## `user_topic_shift_interpretations`, `user_topic_shift_interpretation_articles`

The interpretations of user-topic signals, shaped like `shift_interpretations` and
`shift_interpretation_articles` with `signal_id` referencing `user_topic_signals`. There is no
`summary` column, since only volume and drift occur: `before_summary`, `after_summary`,
`classification`, `justification` and the grounding columns are always set, except
`term_coverage`, which is null when the model cites no keyword. Rows are deleted with their
signal, so recomputing a user topic deletes them, and changing a user topic's definition deletes
them as well.

## `daily_briefings`

One row per day of a run, unique on `(checkpoint_id, day)`, where `checkpoint_id` is the
checkpoint whose period contains `day`. `headline`, `news_overview`, `shifts_summary` and
`outliers_summary` are the model's text. `article_count` and `outlier_count` are the day's
articles and the outliers among them. The prompt gives every input a reference, and the reply
names those it mentions; `unknown_references` counts the names that were not in the prompt, and
`low_grounding` is true when there is one or when the reply names none. `llm_call_id` references
the ledger row. Rows are deleted with their checkpoint, and `signals run --recompute` deletes
those of its run.

## `daily_briefing_items`

Primary key `(briefing_id, kind, rank)`: an input of a briefing's prompt, where `rank` is the
number of its reference (`T3` is rank 3 of a `topic` or a `user_topic`, `S2` rank 2 of a `shift`
or a `user_shift`). `kind` is `topic` (with `topic_id` and its `article_count` that day),
`user_topic` (with `user_topic_id` and its matched `article_count` that day), `shift` (with
`signal_id`, an interpreted signal whose onset period overlaps the 7 days up to the briefing's
day), `user_shift` (a user topic's signal in that window, kept by its natural key
`user_topic_id`, `shift_checkpoint_id` and `signal_type`, since recomputing a user topic replaces
its signals) or `outlier` (with `article_id`); the other reference columns are null. `cited` is
true when the reply names the item. Rows are deleted with their briefing, signal, user topic,
checkpoint or article.
