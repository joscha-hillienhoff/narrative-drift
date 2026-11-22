import pytest

from narrative_drift.keywords import keyword_texts


def tokens(title: str, text: str) -> list[str]:
    (result,) = keyword_texts([(title, text)])
    return result.split()


@pytest.fixture(scope="module")
def bakery() -> list[str]:
    return tokens(
        "Orbital Crumbs raises seed round",
        "Orbital Crumbs, a fictional bakery founded by Ada Quill in Lisbon, said it will bake "
        "bread in low orbit. The startup showed its ovens at TechCrunch Disrupt and expects "
        "supply chain disruption. Details at https://news.example/orbital. It raised 5 million "
        "dollars from Nimbus Ventures for its AI and 3D printing work.",
    )


def test_multi_word_entities_become_one_token(bakery: list[str]) -> None:
    assert "orbital_crumbs" in bakery
    assert "ada_quill" in bakery
    assert "nimbus_ventures" in bakery


def test_nouns_are_lemmatised_and_proper_nouns_kept_as_text(bakery: list[str]) -> None:
    assert "oven" in bakery  # "ovens"
    assert "dollar" in bakery  # "dollars"
    assert "lisbon" in bakery
    assert "bake" not in bakery  # a verb


def test_generic_publisher_and_short_terms_are_dropped(bakery: list[str]) -> None:
    for dropped in ("said", "startup", "techcrunch", "disrupt", "techcrunch_disrupt", "it"):
        assert dropped not in bakery
    assert "disruption" in bakery
    assert "ai" in bakery  # a kept short term


def test_urls_and_numbers_are_dropped(bakery: list[str]) -> None:
    assert not [t for t in bakery if "example" in t or "http" in t]
    assert "5" not in bakery


def test_title_comes_first_and_order_is_kept(bakery: list[str]) -> None:
    assert bakery[:2] == ["orbital_crumbs", "seed"]


def test_batch_keeps_input_order_and_handles_empty_text() -> None:
    results = keyword_texts([("Rain forecasts", "Umbrellas sell."), ("", ""), ("Soil", "")])
    assert len(results) == 3
    assert "forecast" in results[0].split()
    assert results[1] == ""
    assert results[2] == "soil"
