# narrative-drift

narrative-drift watches a stream of tech-news articles and tells you when the story changes. It
clusters articles into topics as they arrive (DenStream on sentence embeddings, c-TF-IDF
keywords), tracks each topic's volume, vocabulary and semantic centroid, and flags births,
deaths, volume spikes and centroid drift. Each flag is traced back to the articles and keywords
that caused it. An optional LLM layer turns each flagged shift into a short before/after
explanation, checks that the terms it cites really appear in the attributed articles, writes a
daily briefing of each day's news, shifts and outliers, and records the token cost of every
call. Users can also define topics of their own by a name and keywords; each run matches
articles to them and flags their volume spikes and drift the same way, the LLM layer explains
those shifts too, and the daily briefing covers them. A run can be continued every day: `update`
reads the new days' articles and continues the saved model state, with the same result as
computing the whole range at once. It runs on a public TechCrunch dataset that each user
downloads, and `make demo` runs the whole pipeline offline on a small synthetic corpus, with no
download and no API key.

## Results

The demo corpus is synthetic: 4,025 invented articles about invented companies, in ten themes
over 65 weeks, with six shifts injected at known dates (see [Demo](#demo)). The full report is
[eval/demo/report.md](eval/demo/report.md).

| | demo corpus |
|---|---:|
| injected events detected within 0 to +7 days | **5 of 6**, all in the week of the event |
| signals per topic-month (births, deaths, volume, drift) | 0.124, 0.055, 0.015, 0.007 |
| silhouette / Davies-Bouldin, mean per checkpoint | 0.29 / 0.45 |
| ARI against the previous checkpoint, mean | 0.90 |
| outlier share | 28% |
| keyword coherence (NPMI of the top 10 keywords), mean | 0.76 |
| term coverage of the interpretations, mean | 1.00 (57 interpretations) |

![Known-event recall by lag on the demo corpus](eval/demo/figures/recall_by_lag.png)

Every abrupt change was detected, but as the *birth* of a new topic in the week it happened,
not as drift of the topic that covered the company before: articles about a recall or a
bankruptcy are far enough from the earlier coverage to start their own cluster. Drift and volume
signals fire on slower changes elsewhere in the stream. The one miss is a company whose
coverage simply stops: its topics are retired only once their weight has faded, four weeks and
more later, which the recall curve shows. Because the corpus was built to contain these shifts,
the numbers are a check that the pipeline works end to end, not a benchmark.

![Timeline of the demo corpus: the newest day's articles by topic and the year's shifts in order](docs/screenshots/timeline.png)

| Shift detail | Topics |
|---|---|
| ![A drift signal with the narrative before and after, the model's assessment and its key figures](docs/screenshots/shift.png) | ![The topics of the demo run as cards with status, keywords and figures](docs/screenshots/topics.png) |

![The daily briefing of the day the demo's invented exchange collapses: the headline, the day's news with its most active topics, among them a user topic, and the history of earlier briefings](docs/screenshots/briefing.png)

![Topic management: the demo's two user topics with their matched articles and shifts, and the detected topics as suggestions](docs/screenshots/user-topics.png)

### TechCrunch slice

The same pipeline was run on the default slice of the TechCrunch dataset against the 17 public
events (and two negative controls) in [eval/events.yaml](eval/events.yaml). The full report is
[eval/report/report.md](eval/report/report.md).

| | TechCrunch, 2022-01-01 to 2026-02-15 |
|---|---:|
| articles after cleaning and de-duplication | 38,548 (216 weekly periods) |
| public events detected within 0 to +7 days | **11 of 17 (65%)**: volume 11, drift 4, birth 0, death 0 |
| negative controls matched by a signal | 0 of 2 |
| signals per topic-month (births, deaths, volume, drift) | 0.041, 0.021, 0.206, 0.049 |
| silhouette / Davies-Bouldin, mean per checkpoint | 0.08 / 1.32 |
| ARI against the previous checkpoint, mean | 0.85 |
| outlier share | 19% |
| keyword coherence (NPMI of the top 10 keywords), mean | 0.04 |
| term coverage of the interpretations | not measured (no LLM run) |

![Known-event recall by lag on the TechCrunch slice](eval/report/figures/recall_by_lag.png)

Configuration of this run, from commit `8fa704f` (the signal and topic thresholds are the code
defaults listed in [Configuration](#configuration)):

- dataset `EhsanShahbazi/techcrunch-articles` at revision `f1f4ced345899b75fa9b7dd4ba3b5a351ec6d993`,
  published 2022-01-01 to 2026-02-15 (UTC), 38,562 articles selected and 38,548 kept after
  de-duplication;
- embeddings `BAAI/bge-small-en-v1.5` at its pinned revision, on a CPU, title and body cut to 512
  tokens;
- `topics run --period week` (default topic-model parameters, seed 42), `signals run`, then
  `eval report` with the default lag window of 0 to +7 days;
- no LLM step was run, so there are no interpretations or topic labels in this run.

What the numbers mean. *Recall* is the share of the 17 listed events for which some signal's
onset falls in the lag window and carries one of the event's keyword terms, so it measures
whether a known story shows up as a flagged change within a week, not whether the flag
explains it. Seven of the eleven detected events are matched by a volume spike only, and the
event list holds mostly OpenAI news (11 of 17 events). The 0.318 signals per topic-month in
total are an upper bound of the false-alarm rate: the event list is far from every change in
the news, so signals it does not match are not necessarily false, and none was judged by a
person. Cluster quality is low in absolute terms (silhouette 0.08, keyword coherence 0.04): the
topics are fine-grained micro-clusters of one publisher's technology news, whose articles
overlap heavily, not well-separated themes. The numbers describe a single run with one
embedding model and one parameter set.

## How it works

```mermaid
flowchart LR
    hf[(TechCrunch dataset<br/>downloaded by each user)] --> ingest
    demo[(synthetic demo corpus<br/>with embeddings)] --> ingest
    ingest[ingest and clean] --> kw[keywords<br/>spaCy]
    ingest --> emb[embeddings<br/>sentence-transformers]
    kw --> topics
    emb --> topics[streaming topic model<br/>DenStream + c-TF-IDF,<br/>one checkpoint per period]
    topics --> signals[shift signals<br/>birth, death, volume, drift<br/>+ article and keyword attribution]
    topics --> user[user topics<br/>keyword and embedding match,<br/>volume and drift]
    signals --> llm[LLM layer, optional<br/>labels, interpretations, daily briefings,<br/>grounding check, cost ledger]
    topics --> db[(PostgreSQL<br/>+ pgvector)]
    signals --> db
    user --> db
    llm --> db
    db --> api[API<br/>FastAPI]
    api --> ui[web UI<br/>React]
    db --> eval[evaluation<br/>event recall, cluster quality,<br/>labelled sample]
```

Each step reads its input from the database and writes its output back, processes only what is
missing, and can be interrupted and re-run. The topic model processes the stream one period at
a time and stores a checkpoint per period, so the signals of a period depend only on the
articles up to its end.

## Demo

`make demo` needs Docker and nothing else:

```sh
make demo          # builds the image, runs the pipeline, serves http://127.0.0.1:8000/ui/
make demo-down     # removes the demo's containers and database
```

It starts a throwaway database next to the app image ([demo/compose.yaml](demo/compose.yaml)),
then `narrative-drift demo` loads the corpus and runs every step: keywords, the weekly topic
model, signals, the example user topics in [demo/user_topics.yaml](demo/user_topics.yaml), topic
labels, the interpretations of the detected and the user topics' shifts and the daily briefings of two weeks (the week the invented exchange
collapses and the last week of the corpus). It takes about a minute after the image is
built; the API and the UI are then served on port 8000 (`DEMO_PORT` changes it). The same
command runs against any database without Docker: `uv run narrative-drift demo`.

The corpus in [demo/](demo/) is generated by [demo/build_fixture.py](demo/build_fixture.py):
template sentences about invented companies, products and places, ten themes with a weekly
article rate each, and a few one-off articles. Six shifts are injected after the topic model's
warm-up and listed in [demo/events.yaml](demo/events.yaml): a one-week burst of recall coverage,
a company's coverage turning from launches to lawsuits, a new company appearing, a company's
coverage stopping, an exchange collapsing into bankruptcy, and a one-week outage. The articles
were embedded once with `BAAI/bge-small-en-v1.5` at its pinned revision, and the embeddings are
stored with the text, so the demo loads no model.

The demo's labels, interpretations and briefings are replayed from
[demo/llm-replay](demo/llm-replay) through the `replay` provider: replies written once by hand
for the prompts this corpus produces, under the model name `demo-fixture`. No model runs during the demo and nothing is billed; the ledger
records every call at zero tokens and zero cost. The topic model and the prompts are
deterministic, so the same prompts, and with them the recorded replies, come out on every
machine; a prompt without a reply would be logged and skipped.

The demo's evaluation report is regenerated with:

```sh
uv run narrative-drift eval report --run demo --events demo/events.yaml \
  --labels eval/demo/labels --out eval/demo
```

## Running on the TechCrunch dataset

Requirements: [uv](https://docs.astral.sh/uv/) and Docker with Compose.

```sh
uv sync
cp .env.example .env        # then replace the placeholder password in both places
docker compose up -d db
uv run narrative-drift db upgrade
```

`docker compose` starts PostgreSQL with pgvector on `127.0.0.1:5432`. The package reads its
settings from environment variables prefixed `NARRATIVE_DRIFT_` or from `.env`; see
[Configuration](#configuration). The schema is described in [docs/schema.md](docs/schema.md).

The whole run on the default slice (2022-01-01 to 2026-02-15), with the small embedding model on
a CPU:

```sh
uv run hf auth login                        # once, after requesting access to the dataset
uv sync --extra embeddings
export NARRATIVE_DRIFT_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
uv run narrative-drift ingest techcrunch
uv run narrative-drift keywords
uv run narrative-drift embed
uv run narrative-drift topics run --period week
uv run narrative-drift signals run
uv run narrative-drift eval report          # eval/report/report.md and figures
uv run narrative-drift serve                # API, and the UI once it is built (see Web UI)
```

The sections below describe each step.

### Data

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

### Pipeline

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
uv run narrative-drift user-topics run      # match and detect the shifts of user topics
uv run narrative-drift label                # optional: LLM topic labels
uv run narrative-drift interpret            # optional: LLM explanation of each signal
uv run narrative-drift interpret --user-topics  # optional: the same for the shifts of user topics
uv run narrative-drift briefing             # optional: LLM daily briefing of each day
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
`update` continues a run this way with every step after it; see [Daily update](#daily-update).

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

**User topics.** A user topic is a name, an optional description and up to 20 keywords, created
through the API or the web UI and shared by all runs. `user-topics run --run NAME` matches each
one against the run's articles, without a model or an LLM. The articles whose title or cleaned
body contains a keyword as a whole word or phrase, ignoring case, define a *seed*: the mean of
their embeddings. Every keyword article matches, and so does any other article whose cosine
distance to the seed is within the 0.9 quantile of the keyword articles' distances, which picks
up coverage that uses other words. A topic needs at least 3 keyword articles for a seed;
otherwise nothing matches. Per checkpoint from its first match on, the matched articles of the
trailing 7 periods give the topic a centroid in the run's PCA space and c-TF-IDF keywords, and
the same volume and drift detection as for detected topics flags its shifts, with their
keyword changes and attributed articles. The results are recomputed from scratch each time, and
creating or changing a topic through the API recomputes it in every run; `user-topics list`
prints the topics with their keyword and matched articles and shifts.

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
is a drift without attributed articles; `--type` restricts the run to some signal types, and
`--regenerate` requests the signals already interpreted again and replaces their interpretations.

`interpret --user-topics` explains the volume and drift signals of user topics the same way, with
their own prompts (`user-volume-v1`, `user-drift-v1`) and ledger purposes
(`interpret_user_volume`, `interpret_user_drift`). A user topic has no label, so the prompt shows
its name, description and keywords instead, and the top keywords of its matched articles in the
compared periods, before and after the shift. Recomputing a user topic replaces its signals and
with them their interpretations, and changing its definition deletes them, since their prompts
showed the old definition; `interpret --user-topics` then requests them again. Creating or
changing a user topic through the API never calls an LLM.

Every interpretation is checked against its evidence. The prompt lists the keywords and asks,
for each, which articles discuss it. *Term coverage* is the share of keywords the model cites
that really occur among the attributed articles' keyword tokens; below 0.8 the interpretation is
flagged as low grounding. The number of (keyword, article) pairs where the model's claim and the
keyword tokens disagree is stored as well. Prompts show no scores, and articles are referred to
by rank, so a rank the model makes up is dropped.

**Daily briefings.** `briefing --run NAME` writes one briefing per day of the run: a headline and
three short sections on the day's news, the shifts of the past 7 days and the articles that fitted
no topic. The prompt shows the day's 6 most active topics with the titles of up to 3 of their
articles, the interpreted shifts whose onset period overlaps the past 7 days with their
interpretation, and the titles of the day's outliers (at most 40). User topics computed in the
run take part: they compete with the detected topics for the most active places by their matched
articles of the day, marked as followed by the user, and their shifts in the window are listed
with their interpretation, or with their gained and lost keywords while they are not
interpreted. From 3 shifts on, the model
is asked to synthesise them rather than list them. Every input carries a reference such as `[T1]`,
`[S2]` or `[O3]`, and the reply names the references it mentions. A reference that was not in the
prompt is dropped and counted, and a briefing that names an unknown input, or none at all, is
flagged as low grounding; the text itself is not checked. The topics, shifts and outliers shown
to the model are stored with the briefing, marked by whether it mentions them. `--since` and
`--until` choose the days (default: the days of the latest checkpoint), and `--regenerate`
replaces briefings already written. `signals run --recompute` deletes the briefings of the run,
since they describe its signals. A briefing keeps a user topic's shift by its topic, onset and
type, so it survives the user topic being recomputed; deleting a user topic removes it from the
briefings, and a briefing written before a user topic existed or changed is not rewritten until
it is regenerated.

All three commands store each result once and request only what is missing, so they can be
interrupted and re-run; `--limit N` stops after N requests. Every answered request, even one
whose reply cannot be used, is a row in the cost ledger with its provider, model, prompt version,
tokens, cost, latency and whether it was replayed. `llm costs` sums the ledger per provider,
model and purpose.

### LLM providers

`--provider` and `--model` (or `NARRATIVE_DRIFT_LLM_PROVIDER` and `NARRATIVE_DRIFT_LLM_MODEL`)
choose the backend of `label`, `interpret` and `briefing`. No step calls a paid service by
default:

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
uv run narrative-drift briefing --provider ollama --model llama3.2:3b
```

OpenRouter is opt-in: it is never the default, has no default model and is refused without a
key. Each call is billed to that key, and the ledger records the cost OpenRouter reports. A
briefing is one call per day, so a long `--since`/`--until` range means as many paid calls;
`--limit` caps them.

```sh
export OPENROUTER_API_KEY=...
uv run narrative-drift interpret --provider openrouter --model openai/gpt-4o-mini --limit 20
```

`--record` with `ollama` or `openrouter` also writes every reply to the replay directory, so the
same prompts can later be replayed at no cost. Recorded replies contain the prompts, and with them
article text, so the default directory `llm-replay/` is excluded from Git; keep recordings of
copyrighted articles out of the repository.

### Daily update

`update --run NAME` continues an existing run from its saved state with the days added since.
The run's latest checkpoint holds the whole topic model (the PCA projection, DenStream's
micro-clusters and radius, the keyword state and the topic IDs), so the update loads it and
processes each complete period after the run's end exactly as `topics run` would. It then
detects the signals of the new checkpoints and recomputes the user topics whose results are
older than the run, since a user topic's seed depends on every article of the run. Periods are
processed up to the last day with prepared articles but not after yesterday (UTC), so a day
still in progress is never processed with part of its articles; `--until` sets another last
day. A weekly or monthly run moves on once its period is over.

A run continued this way holds the same checkpoints, topics, assignments, signals and
user-topic results as one computed over the whole range at once, provided its first part
covered the warm-up. The tests check this on a synthetic stream, with equal model states and
no float tolerance. An update without new days changes nothing. It refuses a run without
checkpoints, a saved state that cannot be loaded, and a run whose stored parameters differ
from the current settings (the embedding model in `NARRATIVE_DRIFT_EMBEDDING_MODEL`, the
period or a topic-model default), and names each difference: such a run is continued with the
settings it was started with, or replaced by a new run.

`--label`, `--interpret` and `--briefing` then run the LLM steps with `--provider` and
`--model`, as the commands of the same names do. Labels and interpretations are requested for
what the run is still missing, which after an earlier update are the new topics and shifts;
`--interpret` covers the shifts of user topics too, which a recomputed user topic needs again.
Briefings are written for the days after the run's last briefing, or for the new days when the
run has none, so days an interrupted update missed are caught up. `--limit N` caps each step
at N requests.

New articles come through the usual ingestion path: ingest, `keywords` and `embed`, then
`update`. Ingesting an overlapping range again is safe, since articles already stored count
as duplicates. Ingest a day only once it is complete: articles added to a period that has
already been processed are not picked up. For the TechCrunch dataset, new days are a later
date slice of it; articles published after the pinned revision need a newer
`NARRATIVE_DRIFT_TECHCRUNCH_REVISION`.

```sh
# Once: a weekly run up to the end of 2025.
uv run narrative-drift ingest techcrunch --since 2025-01-01 --until 2025-12-31
uv run narrative-drift keywords
uv run narrative-drift embed
uv run narrative-drift topics run --period week
uv run narrative-drift signals run

# Later: the next slice, then continue the run with it.
uv run narrative-drift ingest techcrunch --since 2026-01-01 --until 2026-02-15
uv run narrative-drift keywords
uv run narrative-drift embed
uv run narrative-drift update --briefing --provider ollama --model llama3.2:3b --limit 7
```

For a daily update, a script such as this `daily-update.sh` ingests the past week (so a missed
day is caught up) and continues the run; `set -e` stops it before the update if a step fails:

```sh
#!/bin/sh
set -e
since=$(date -u -d '7 days ago' +%F)   # GNU date; on macOS: date -u -v-7d +%F
until=$(date -u -d yesterday +%F)      # on macOS: date -u -v-1d +%F
uv run narrative-drift ingest techcrunch --since "$since" --until "$until"
uv run narrative-drift keywords
uv run narrative-drift embed
uv run narrative-drift update --interpret --briefing --provider ollama --model llama3.2:3b --limit 20
```

Run it every morning from cron (`crontab -e`, in the server's time zone):

```cron
15 6 * * * cd /srv/narrative-drift && ./daily-update.sh >> daily-update.log 2>&1
```

or from a systemd timer, as a user service in `~/.config/systemd/user/` (`uv` has to be on the
service's `PATH`):

```ini
# narrative-drift-update.service
[Unit]
Description=Continue the narrative-drift run with the new days

[Service]
Type=oneshot
WorkingDirectory=/srv/narrative-drift
ExecStart=/srv/narrative-drift/daily-update.sh
```

```ini
# narrative-drift-update.timer
[Unit]
Description=Daily narrative-drift update

[Timer]
OnCalendar=*-*-* 06:15:00 UTC
Persistent=true

[Install]
WantedBy=timers.target
```

```sh
systemctl --user daemon-reload
systemctl --user enable --now narrative-drift-update.timer
```

The Analyst dashboard and `GET /runs` show the last day a run has processed and when it was
last updated.

## Configuration

Settings are environment variables, read from `.env` too ([.env.example](.env.example) lists
them); the model parameters of a run are stored with its checkpoints.

| variable | default | used by |
|---|---|---|
| `NARRATIVE_DRIFT_DATABASE_URL` | (required) | every command; a SQLAlchemy URL with the `psycopg` driver |
| `NARRATIVE_DRIFT_TECHCRUNCH_REVISION` | a pinned commit | `ingest techcrunch` |
| `NARRATIVE_DRIFT_EMBEDDING_MODEL` | `BAAI/bge-m3` | `embed`, `topics run`, `update`; `BAAI/bge-small-en-v1.5` is the fast choice on a CPU |
| `NARRATIVE_DRIFT_EMBEDDING_REVISION` | the pinned commit of a known model | `embed` |
| `NARRATIVE_DRIFT_EMBEDDING_MAX_TOKENS` | `512` | `embed` |
| `NARRATIVE_DRIFT_LLM_PROVIDER`, `NARRATIVE_DRIFT_LLM_MODEL` | `replay`, the provider's default | `label`, `interpret`, `briefing`, `update` |
| `NARRATIVE_DRIFT_LLM_REPLAY_DIR` | `llm-replay` | the `replay` provider and `--record` |
| `NARRATIVE_DRIFT_OLLAMA_URL` | `http://localhost:11434` | the `ollama` provider |
| `OPENROUTER_API_KEY` | (unset) | the paid `openrouter` provider |
| `NARRATIVE_DRIFT_API_CORS_ORIGINS` | (none) | `serve` |
| `NARRATIVE_DRIFT_UI_DIR` | `web/dist` | `serve` |
| `HF_TOKEN` | (unset) | `ingest techcrunch`, instead of `hf auth login` |

The thresholds of the topic model (`TopicModelConfig` in
[topics/model.py](src/narrative_drift/topics/model.py)) and of shift detection (`SignalConfig` in
[signals/detect.py](src/narrative_drift/signals/detect.py)) are code defaults, stored with each
run so its results stay traceable.

## API

`serve` starts an HTTP API over the database, with the pipeline's results as JSON:

```sh
uv run narrative-drift serve                       # http://127.0.0.1:8000
uv run narrative-drift serve --host 0.0.0.0 --port 9000
```

Interactive documentation is served at `/docs` and the OpenAPI schema at `/openapi.json`. The
API's only writes are the definitions of user topics: creating or replacing one recomputes its
results in every run (a few seconds on the demo), and deleting one removes them. No endpoint
runs another pipeline step or calls an LLM, and every `GET` runs in a read-only transaction. It
has no authentication; keep it on a trusted network.

| endpoint | returns |
|---|---|
| `GET /system` | version, row counts, the latest checkpoint and the LLM cost summary from the ledger |
| `GET /system/llm-usage` | the ledger's calls, tokens and cost per day, provider, model and purpose |
| `GET /runs`, `GET /runs/{run}` | topic runs with their period, checkpoints, last processed day, time of the last update and signal counts |
| `GET /runs/{run}/topics` | topic states at a checkpoint (default the latest): label, description, article count, top keywords; `checkpoint_id`, `status`, `keywords`, `limit`, `offset` |
| `GET /runs/{run}/topic-index` | every topic of the run, largest first, with its latest label and keywords, first and last period with articles, article and shift counts; `q`, `status`, `keywords`, `limit`, `offset` |
| `GET /runs/{run}/topics/{topic_id}` | a topic's labels and its volume and keywords at every checkpoint |
| `GET /runs/{run}/topics/{topic_id}/diagnostics` | per checkpoint the topic's mean distance to its centre, keyword stability and overlap with its label's keywords, its relabellings, and the articles nearest its centre |
| `GET /runs/{run}/timeline` | article counts per topic for each checkpoint, plus shift markers; `since`, `until`, `topic_id` |
| `GET /runs/{run}/summary` | articles, outliers, articles per topic and matched articles per user topic published in a date range; `since`, `until` |
| `GET /runs/{run}/diagnostics` | per checkpoint the articles, outliers, topics, labelled share, keyword stability and shifts by type |
| `GET /runs/{run}/articles` | the run's articles with the topic each was assigned to, or none for an outlier; `q`, `topic_id`, `outliers`, `since`, `until`, `order`, `limit`, `offset` |
| `GET /runs/{run}/articles/{article_id}` | an article's topic assignment in the run |
| `GET /runs/{run}/briefings` | the run's daily briefings, newest first: day, headline, article and outlier counts, grounding flag; `since`, `until`, `limit`, `offset` |
| `GET /runs/{run}/briefings/{day}` | a day's briefing with its three sections, the topics, shifts and outliers it was written from (each marked whether it is mentioned) and its LLM call |
| `GET /shifts` | signals; `run`, `type`, `classification`, `topic_id`, `article_id`, `q` (topic label, type or interpretation text), `since`, `until` (onset period), `order`, `limit`, `offset` |
| `GET /shifts/{signal_id}` | a signal with its keyword changes, attributed articles, interpretation, grounding score and LLM call (provider, model, tokens, cost) |
| `GET /articles/{article_id}`, `GET /articles/by-url?url=` | one article |
| `GET /user-topics` | user topics by name, with their results in `run` if given: keyword and matched articles, threshold, shifts, first and last matched period, latest keywords; `run`, `keywords`, `limit`, `offset` |
| `POST /user-topics`, `PUT /user-topics/{topic_id}` | create or replace a user topic from `name`, `description` and `keywords`, and recompute it in every run; `409` for a name in use |
| `GET /user-topics/{topic_id}`, `DELETE /user-topics/{topic_id}` | a user topic's definition, or delete it with its results |
| `GET /runs/{run}/user-topics/{topic_id}` | a user topic's results in the run, with its matched articles, mean distance to the seed and keywords at every checkpoint; `keywords` |
| `GET /runs/{run}/user-topics/{topic_id}/articles` | its matched articles with their distance to the seed and whether they contain a keyword; `order`, `limit`, `offset` |
| `GET /user-topic-shifts` | volume and drift signals of user topics with their classification and interpretation summary; `run`, `user_topic_id`, `type`, `since`, `until`, `order`, `limit`, `offset` |
| `GET /user-topic-shifts/{signal_id}` | a user topic's signal with its figures, keyword changes, attributed articles, interpretation, grounding score and LLM call |

Lists are paged with `limit` (default 50, at most 200) and `offset` and answer with `items`,
`total`, `limit` and `offset`. Dates are `YYYY-MM-DD`, inclusive and in UTC. An unknown run,
checkpoint, topic, signal, article or briefing is a `404`; an invalid parameter is a `422`.

A browser app on another origin can call the API once its origin is listed, comma-separated, in
`NARRATIVE_DRIFT_API_CORS_ORIGINS` (for example `http://localhost:5173`; `*` allows any). By
default no CORS headers are sent.

## Web UI

The web UI in `web/` (React, Vite and TypeScript) shows what the pipeline found and manages the
user topics. Its main navigation has seven sections for the chosen run, and every filter is part
of the address, so a filtered view can be bookmarked or shared. User topics carry a "Your topic"
badge wherever they appear next to detected topics:

- **Timeline**: a summary of one day or calendar week (articles, topics, outliers and the
  articles per topic, each leading to the matching articles), and the shifts of the chosen period
  (a week, month, quarter, year or custom range) on a strip in time order and as cards. The
  shifts of user topics are merged in, the topic chips narrow the timeline to one user topic,
  and the summary lists the matched articles per user topic.
- **Briefing**: the newest daily briefing, or any earlier one from its history: the headline, the
  day's news with its most active topics, user topics among them (each leading to the topic and,
  for a detected topic, to its articles of the day), the shifts of the past 7 days as cards, the
  outliers it mentions, and how it was written (model, tokens, cost and whether every input it
  names was in the prompt).
- **Shifts**: every shift as a card, searchable and filtered by type, interpretation and topic.
  A shift's page shows the narrative before and after, the model's assessment with its term
  coverage, the figures the detection is based on and the attributed articles; its **analytics**
  view breaks the articles down by day and category and shows the keyword attribution, the
  grounding of the interpretation, the LLM call and the topic's driver articles.
- **Topics**: every topic of the run as a card with status, label (or top keywords while
  unlabelled), keywords and figures, searchable and filtered by status. A topic's page shows its
  article volume with the shifts marked, its label history and its shifts; its **analytics** view
  shows keyword stability and label overlap over time, the relabellings, the driver articles and
  the keyword history. User topics are listed above the detected topics, and the source filter
  shows one kind only. A user topic's page shows its definition, matched articles per period
  with its shifts marked, its current keywords, its shifts and its matched articles; a shift of a
  user topic shows its interpretation like a detected topic's shift, with its figures, keyword
  changes and articles.
- **Your topics**: the topic management. Create a topic from a name, keywords and a
  description, edit or delete it, and see its matched articles and shifts in the run; the
  largest detected topics are offered as suggestions that prefill the form.
- **Articles**: the run's articles, searchable and filtered by topic, date and outlier status. An
  article's page shows its text, the topic it was assigned to and the shifts it is attributed to.
- **Analyst**: a dashboard of the run's health over a chosen range: the last day the run has
  processed and when it was last updated, outlier rate, keyword stability, label coverage and
  shifts per period, and the LLM ledger by day, purpose and model.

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

## Evaluation

`eval report --run NAME` writes `report.md` and its figures into `--out` (default
`eval/report/`). The same run gives the same files. It measures:

- **Known-event recall.** [eval/events.yaml](eval/events.yaml) lists 11 OpenAI events (from the
  ChatGPT release on 2022-11-30 to the completed recapitalization on 2025-10-28), 6 other
  technology events (the Twitter acquisition, the FTX bankruptcy, the Silicon Valley Bank
  collapse, the CrowdStrike outage, the DeepSeek R1 release, the April 2025 tariffs) and 2
  negative events that should not show as a shift (the EU AI Act entering into force, a major
  news event outside technology). Each has its public date, a public reference URL and the
  keyword tokens of topics covering it. A signal detects an event when its onset period overlaps
  the lag window (`--lag-min`, `--lag-max`, default 0 to +7 days after the event) and one of the
  event's terms is among the signal's keywords (the topic's keywords at the onset and the
  signal's attributed keywords). Recall is reported per signal type and by any type, with a
  figure of recall against the maximum lag. Negative events are listed with any signal that
  matches them and are left out of recall.
- **Signal rate.** Signals per topic-month, per type: one topic tracked for one weekly period
  counts 7 / 30.44 topic-months. The event list is far from every change in the news, so this is
  an upper bound of the false-alarm rate, not the rate itself.
- **Cluster quality** per checkpoint, as `topics quality` prints it: silhouette and
  Davies-Bouldin index in the run's PCA space, the outlier share, and the adjusted Rand index
  between the previous period's assignments and the same articles assigned by the next
  checkpoint (stability). Plus **keyword coherence**: the mean normalised PMI of the pairs among
  each topic's top 10 keywords, from their co-occurrence in the run's articles.
- **Grounding coverage** of the interpretations per signal type: how many were interpreted, the
  mean term coverage and how many were flagged as low grounding.
- **A labelled sample**, judged by a person. `eval sample --run NAME` exports a seeded sample of
  flagged shifts (150 by default, an equal share per signal type, without the births of the
  run's first 60 days) and of topic labels (50) to `eval/labels/shifts.csv` and
  `eval/labels/topic_labels.csv`: IDs, dates, article URLs and an empty `judgement` column, no
  article text. A shift is judged `narrative_shift`, `content_shift` or `noise`, a topic label
  `accurate`, `vague` or `wrong`, by reading it in the web UI. `eval score` summarises a filled
  sample, the report adds the share of real shifts per type and how often the model's
  content/narrative classification agrees with the judgement, and
  [eval/labelled_sample.ipynb](eval/labelled_sample.ipynb) plots it. Until judgements exist,
  the report states the sample as pending; no judgements are included yet.

## Data and licence

- **TechCrunch dataset.** The Hugging Face dataset
  [`EhsanShahbazi/techcrunch-articles`](https://huggingface.co/datasets/EhsanShahbazi/techcrunch-articles)
  is gated: each user requests access with their own account and accepts its terms. The article
  text is copyrighted by its publisher, and the publisher's terms do not allow republishing it.
  This repository contains no article text, no dump, no embeddings and no recorded LLM reply
  derived from it; `ingest` loads the user's own download into the user's own database.
  `llm-replay/` and `data/` are excluded from Git for that reason. The events file holds dates
  and links to public pages only, and an exported labelled sample holds IDs and article URLs.
  The dataset card states an MIT licence, which can cover at most the uploader's compilation; the
  article text remains the publisher's. This project is not affiliated with or endorsed by
  TechCrunch.
- **Demo corpus.** The articles in [demo/](demo/) are invented for this repository: every
  company, product, place and event in them is made up. They are released under the
  repository's licence, with their embeddings and recorded replies.
- **Embedding models.** `BAAI/bge-m3` and `BAAI/bge-small-en-v1.5` are MIT-licensed and loaded
  from Hugging Face at pinned revisions; no model is stored in the repository.
- **Code.** MIT, see [LICENSE](LICENSE).

## Limitations

- **The demo numbers are not a benchmark.** The demo corpus is synthetic and its shifts were
  built to be found. The only measurement on real data is the single TechCrunch run above: one
  slice, one embedding model, default parameters and 17 events chosen in advance, so its 65%
  recall carries wide uncertainty and says little about other sources or periods.
- **Recall means a flagged change, not an explained one.** An event counts as detected when any
  signal with one of its terms falls in the lag window; it is not checked that the signal
  describes the event. Six of the 17 events were missed: five about OpenAI (ChatGPT,
  o1-preview, the restructuring plan, GPT-5 and the recapitalization) and the CrowdStrike outage.
- **Real events show as volume spikes, not births.** On the demo corpus abrupt news starts a
  new topic and is flagged as a birth. On the TechCrunch slice no birth or death signal matched
  any event, and the events were found as volume spikes of existing topics and, for four of
  them, as centroid drift.
- **No false-alarm rate.** The signal rate is an upper bound, and the two negative controls (the
  death of Queen Elizabeth II and the EU AI Act) are too few to estimate one; the labelled sample
  that would measure the share of real shifts has not been judged.
- **Deaths are late by design.** A topic is retired once its faded weight drops below the
  threshold, weeks after its last article, so the end of a story is reported with a lag.
- **Event matching is approximate.** An event counts as detected when any signal with one of its
  terms falls in the lag window. Broad terms such as `gpt` can be matched by an unrelated story
  about the same company, and a story covered under other words is missed.
- **Many small topics.** The cluster radius is a low percentile of the warm-up's pairwise
  distances, which favours many tight micro-clusters over a few broad themes; one story can be
  split over several topics, each with its own birth and death.
- **The LLM layer is only as good as its model.** Term coverage checks that cited keywords occur
  in the attributed articles, not that a summary is right, and the content/narrative
  classification is unchecked until a labelled sample exists. A briefing's grounding check only
  confirms that the inputs it names were in its prompt, not that what it says about them is
  right. The demo's replies were written
  for its corpus and show the format, not the quality of any particular model.
- **English and one source.** Keywords use an English spaCy model, and the system was built for
  one publisher's stream; other sources need their own loader.

## Tests

```sh
uv run ruff check
uv run ruff format --check
uv run pytest
```

Tests need no model download and make no network call: the embedding step is tested with a stub
encoder, the spaCy model is a regular dependency, the LLM layer runs on hand-written replay files
in `tests/fixtures/llm` written for the invented test stream, and the Ollama and OpenRouter
clients are tested against a local stub server. The demo itself runs as a test, on the committed
corpus, and must replay every recorded reply and find the injected events. Database tests run
against the database named by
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
