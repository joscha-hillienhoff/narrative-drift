"""User topics end to end on the test database: the shift stream of `test_signals_pipeline` with
its topic run `whole`, a user topic on its bakery theme, then matching, states and shifts."""

from datetime import timedelta

import pytest
import sqlalchemy as sa
from synthetic import SHIFT_WORDS
from test_signals_pipeline import SHIFT_WEEK, SIGNAL_CONFIG, WEEKS, stream  # noqa: F401

from narrative_drift.cli import main
from narrative_drift.user_topics import store
from narrative_drift.user_topics.run import UserTopicConfig, UserTopicRunError, run_user_topics

pytestmark = pytest.mark.db

RUN = "whole"
CONFIG = UserTopicConfig()
# The bakery theme keeps `bread` and `oven` after its shift; the weather theme has neither.
KEYWORDS = ["bread", "oven"]


def _create(engine: sa.Engine, name: str = "Bakery", keywords: list[str] = KEYWORDS) -> int:
    with engine.begin() as conn:
        return store.create_topic(conn, name, "An invented bakery.", keywords).id


def _results(engine: sa.Engine, topic_id: int) -> dict[str, list[tuple]]:
    """Every stored result of a user topic, independent of row IDs."""
    params = {"id": topic_id}
    queries = {
        "run": "SELECT run_name, keyword_articles, matched_articles, threshold, params "
        "FROM user_topic_runs WHERE user_topic_id = :id",
        "articles": "SELECT a.url, m.distance, m.keyword_hit FROM user_topic_articles m "
        "JOIN articles a ON a.id = m.article_id WHERE m.user_topic_id = :id ORDER BY a.url",
        "states": "SELECT c.period_start, s.article_count, s.window_articles, s.mean_distance, "
        "s.keywords FROM user_topic_states s JOIN topic_checkpoints c ON c.id = s.checkpoint_id "
        "WHERE s.user_topic_id = :id ORDER BY c.period_start",
        "signals": "SELECT o.period_start, l.period_start AS last, r.period_start AS reference, "
        "s.signal_type, s.score, s.details, "
        "(SELECT array_agg(a.url ORDER BY x.rank) FROM user_topic_signal_articles x "
        " JOIN articles a ON a.id = x.article_id WHERE x.signal_id = s.id) AS articles, "
        "(SELECT array_agg(k.change || ':' || k.term ORDER BY k.change, k.term) "
        " FROM user_topic_signal_keywords k WHERE k.signal_id = s.id) AS keywords "
        "FROM user_topic_signals s JOIN topic_checkpoints o ON o.id = s.checkpoint_id "
        "JOIN topic_checkpoints l ON l.id = s.last_checkpoint_id "
        "LEFT JOIN topic_checkpoints r ON r.id = s.reference_checkpoint_id "
        "WHERE s.user_topic_id = :id ORDER BY o.period_start, s.signal_type",
    }
    with engine.connect() as conn:
        return {name: conn.execute(sa.text(q), params).all() for name, q in queries.items()}


def _texts(engine: sa.Engine, urls: list[str]) -> list[str]:
    with engine.connect() as conn:
        return list(
            conn.execute(
                sa.text("SELECT clean_text FROM articles WHERE url = ANY(:urls)"), {"urls": urls}
            ).scalars()
        )


def test_a_user_topic_follows_its_theme_and_drifts_with_it(stream: sa.Engine) -> None:  # noqa: F811
    topic_id = _create(stream)
    report = run_user_topics(stream, RUN, CONFIG, SIGNAL_CONFIG)
    assert report.topics == 1

    results = _results(stream, topic_id)
    ((run_name, keyword_articles, matched, threshold, params),) = results["run"]
    assert run_name == RUN
    assert params == {"user_topics": CONFIG.to_dict(), "signals": SIGNAL_CONFIG.to_dict()}
    # Every keyword article matches; the weather theme does not.
    texts = _texts(stream, [url for url, _, _ in results["articles"]])
    assert matched == len(results["articles"]) == len(texts) >= keyword_articles > 0
    assert not any(word in t for t in texts for word in ("umbrella", "rain", "cloud"))
    assert sum(hit for _, _, hit in results["articles"]) == keyword_articles
    assert all(d <= threshold for _, d, hit in results["articles"] if not hit)

    # One state per checkpoint from the first; the theme runs through every week.
    states = results["states"]
    assert len(states) == WEEKS
    assert all(s.article_count > 0 for s in states)
    window = SIGNAL_CONFIG.window_periods
    assert states[window].window_articles == sum(s.article_count for s in states[1 : window + 1])

    # Its shift is a drift episode at the injected shift, explained by the shifted articles.
    (drift,) = [s for s in results["signals"] if s.signal_type == "drift"]
    assert SHIFT_WEEK <= drift.period_start.date() <= SHIFT_WEEK + timedelta(weeks=3)
    assert drift.last >= drift.period_start
    assert (drift.period_start - drift.reference).days == 7 * window
    assert drift.articles
    assert all(any(word in text for word in SHIFT_WORDS) for text in _texts(stream, drift.articles))
    assert any(k.split(":")[1] in SHIFT_WORDS for k in drift.keywords if k.startswith("entered"))
    # A user topic is neither born nor retired.
    assert {s.signal_type for s in results["signals"]} <= {"volume", "drift"}


def test_results_are_replaced_and_reproducible(stream: sa.Engine) -> None:  # noqa: F811
    topic_id = _create(stream)
    run_user_topics(stream, RUN, CONFIG, SIGNAL_CONFIG)
    first = _results(stream, topic_id)
    run_user_topics(stream, RUN, CONFIG, SIGNAL_CONFIG)
    again = _results(stream, topic_id)
    assert {k: v for k, v in again.items() if k != "run"} == {
        k: v for k, v in first.items() if k != "run"
    }
    assert again["run"][0][:4] == first["run"][0][:4]


def test_a_changed_definition_gives_new_results(stream: sa.Engine) -> None:  # noqa: F811
    topic_id = _create(stream)
    run_user_topics(stream, RUN, CONFIG, SIGNAL_CONFIG)
    with stream.begin() as conn:
        store.update_topic(conn, topic_id, "Weather", "", ["umbrella"])
    run_user_topics(stream, RUN, CONFIG, SIGNAL_CONFIG, [topic_id])
    texts = _texts(stream, [url for url, _, _ in _results(stream, topic_id)["articles"]])
    assert texts
    assert all("umbrella" in t or "rain" in t or "cloud" in t for t in texts)


def test_a_definition_changed_while_computing_is_not_overwritten(stream: sa.Engine) -> None:  # noqa: F811
    topic_id = _create(stream)
    with stream.connect() as conn:
        (stale,) = store.list_topics(conn)
    with stream.begin() as conn:
        store.update_topic(conn, topic_id, "Bakery", "", ["crust"])
    with stream.begin() as conn:
        assert not store.lock_topic(conn, topic_id, stale.updated_at)
        assert store.lock_topic(conn, topic_id, store.get_topic(conn, topic_id).updated_at)
        store.delete_topic(conn, topic_id)
        assert not store.lock_topic(conn, topic_id, stale.updated_at)


def test_a_topic_with_too_few_keyword_articles_matches_nothing(stream: sa.Engine) -> None:  # noqa: F811
    topic_id = _create(stream, "Nothing", ["croissant"])
    run_user_topics(stream, RUN, CONFIG, SIGNAL_CONFIG)
    results = _results(stream, topic_id)
    assert [row[1:4] for row in results["run"]] == [(0, 0, None)]
    assert results["articles"] == results["states"] == results["signals"] == []


def test_deleting_a_topic_deletes_its_results(stream: sa.Engine) -> None:  # noqa: F811
    topic_id = _create(stream)
    run_user_topics(stream, RUN, CONFIG, SIGNAL_CONFIG)
    with stream.begin() as conn:
        assert store.delete_topic(conn, topic_id)
        assert not store.delete_topic(conn, topic_id)
    for table in (
        "user_topic_runs",
        "user_topic_articles",
        "user_topic_states",
        "user_topic_signals",
        "user_topic_signal_articles",
        "user_topic_signal_keywords",
    ):
        with stream.connect() as conn:
            assert conn.execute(sa.text(f"SELECT count(*) FROM {table}")).scalar_one() == 0


def test_names_are_unique(stream: sa.Engine) -> None:  # noqa: F811
    _create(stream)
    with pytest.raises(store.DuplicateName), stream.begin() as conn:
        store.create_topic(conn, "Bakery", "", ["flour"])
    other = _create(stream, "Other")
    with pytest.raises(store.DuplicateName), stream.begin() as conn:
        store.update_topic(conn, other, "Bakery", "", ["flour"])


def test_an_unknown_run_is_an_error(stream: sa.Engine) -> None:  # noqa: F811
    with pytest.raises(UserTopicRunError, match="no checkpoints"):
        run_user_topics(stream, "nope", CONFIG, SIGNAL_CONFIG)


def test_cli_runs_and_lists_user_topics(
    stream: sa.Engine,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _create(stream)
    caplog.set_level("INFO")
    assert main(["user-topics", "list", "--run", RUN]) == 0
    assert "Bakery  bread, oven" in capsys.readouterr().out
    assert main(["user-topics", "run", "--run", RUN]) == 0
    assert "computed 1 user topics" in caplog.text
    assert main(["user-topics", "list", "--run", RUN]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == [
        "id",
        "name",
        "keywords",
        "keyword",
        "articles",
        "matched",
        "shifts",
    ]
    assert "Bakery" in lines[1]
    assert "-" not in lines[1].split()
    with pytest.raises(SystemExit) as error:
        main(["user-topics", "run", "--run", "nope"])
    assert error.value.code == 1
