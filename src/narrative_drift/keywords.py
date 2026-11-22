"""Keyword text of an article: the input of the topic model's c-TF-IDF keywords.

spaCy tags the title and cleaned body. Multi-word named entities (organisations, products,
people, places) become single underscore-joined tokens such as `elon_musk`; of the other tokens
only nouns and proper nouns are kept, nouns as lemmas and proper nouns as lower-cased text.
Stop words, numbers, generic news vocabulary and short tokens are dropped. The result is a
space-separated token string stored in `articles.keyword_text`.
"""

import re
from collections.abc import Iterable, Sequence
from functools import cache

import spacy
import sqlalchemy as sa
from spacy.language import Language
from spacy.tokens import Doc, Token

SPACY_MODEL = "en_core_web_sm"
BATCH_SIZE = 256

_KEEP_POS = frozenset({"NOUN", "PROPN"})
_ENTITY_LABELS = frozenset({"ORG", "PRODUCT", "PERSON", "GPE"})
# A title-cased headline is often tagged as one long entity; real names are shorter.
_ENTITY_WORDS = range(2, 6)
_MAX_SHORT_TERM_LENGTH = 2
_SPACY_BATCH_SIZE = 64

GENERIC_TERMS = frozenset(
    {
        "said",
        "new",
        "company",
        "companies",
        "startup",
        "startups",
        "tech",
        "technology",
        "business",
        "announced",
        "report",
        "year",
        "week",
        "month",
        "today",
        "use",
        "users",
        "like",
        "based",
        "going",
        "one",
        "user",
        "app",
        "feature",
        "video",
        "model",
        "content",
        "image",
        "people",
        "device",
        "post",
        "tool",
        "platform",
    }
)
"""Common words in tech news that occur across most topics and describe none of them."""

PUBLISHER_TERMS = frozenset({"techcrunch", "disrupt"})
"""The publisher's own name and event brand; a token containing one of them as a part is dropped,
so `techcrunch_disrupt` goes while `disruption` stays."""

SHORT_TERMS = frozenset(
    {"ai", "ml", "vr", "ar", "xr", "ev", "5g", "vc", "eu", "vp", "ip", "3d", "os"}
)
"""Tokens of two characters or fewer that are kept."""

_URL = re.compile(r"https?://\S+|www\.\S+")
_NON_ALNUM = re.compile(r"[^0-9a-z]")

_articles = sa.table(
    "articles",
    sa.column("id", sa.BigInteger),
    sa.column("title", sa.Text),
    sa.column("clean_text", sa.Text),
    sa.column("keyword_text", sa.Text),
)


@cache
def _pipeline() -> Language:
    """The spaCy pipeline, loaded on first use. Named entities are needed, the parser is not."""
    return spacy.load(SPACY_MODEL, disable=["parser"])


def _input_text(title: str, text: str) -> str:
    return " ".join(_URL.sub(" ", f"{title}. {text}").split())


def _entity_token(span_text: str) -> str | None:
    """`OpenAI Labs` -> `openai_labs`; None when fewer than two words remain."""
    words = [_NON_ALNUM.sub("", word.lower()) for word in span_text.split()]
    words = [word for word in words if word]
    return "_".join(words) if len(words) >= 2 else None


def _merge_entities(doc: Doc) -> Doc:
    spans = [ent for ent in doc.ents if ent.label_ in _ENTITY_LABELS and len(ent) in _ENTITY_WORDS]
    if spans:
        with doc.retokenize() as retokenizer:
            for span in spans:
                retokenizer.merge(span)
    return doc


def _is_informative(word: str) -> bool:
    if not word or word in GENERIC_TERMS:
        return False
    if not PUBLISHER_TERMS.isdisjoint(word.split("_")):
        return False
    return len(word) > _MAX_SHORT_TERM_LENGTH or word in SHORT_TERMS


def _word(token: Token) -> str | None:
    if token.is_stop or token.is_punct or token.is_space or token.like_num:
        return None
    if token.pos_ not in _KEEP_POS:
        return None
    return (token.text if token.pos_ == "PROPN" else token.lemma_).strip().lower()


def _tokens(doc: Doc) -> list[str]:
    tokens = []
    for token in _merge_entities(doc):
        # A merged entity keeps its inner spaces and skips the part-of-speech filter.
        word = _entity_token(token.text) if " " in token.text else _word(token)
        if word and _is_informative(word):
            tokens.append(word)
    return tokens


def keyword_texts(articles: Sequence[tuple[str, str]]) -> list[str]:
    """Keyword text for each `(title, clean_text)` pair."""
    docs = _pipeline().pipe(
        (_input_text(title, text) for title, text in articles), batch_size=_SPACY_BATCH_SIZE
    )
    return [" ".join(_tokens(doc)) for doc in docs]


def _pending(conn: sa.Connection, after_id: int, limit: int) -> list[sa.Row]:
    query = (
        sa.select(_articles.c.id, _articles.c.title, _articles.c.clean_text)
        .where(
            _articles.c.keyword_text.is_(None),
            _articles.c.clean_text.is_not(None),
            _articles.c.id > after_id,
        )
        .order_by(_articles.c.id)
        .limit(limit)
    )
    return list(conn.execute(query))


def extract_keywords(
    engine: sa.Engine, batch_size: int = BATCH_SIZE, limit: int | None = None
) -> Iterable[int]:
    """Fill `keyword_text` for cleaned articles without one; yields the count after each batch.

    Each batch is committed on its own, so an interrupted run resumes where it stopped.
    """
    done = 0
    last_id = 0
    while limit is None or done < limit:
        size = batch_size if limit is None else min(batch_size, limit - done)
        with engine.begin() as conn:
            rows = _pending(conn, last_id, size)
            if not rows:
                return
            texts = keyword_texts([(row.title, row.clean_text) for row in rows])
            conn.execute(
                sa.update(_articles)
                .where(_articles.c.id == sa.bindparam("article_id"))
                .values(keyword_text=sa.bindparam("text")),
                [
                    {"article_id": row.id, "text": text}
                    for row, text in zip(rows, texts, strict=True)
                ],
            )
        done += len(rows)
        last_id = rows[-1].id
        yield done
