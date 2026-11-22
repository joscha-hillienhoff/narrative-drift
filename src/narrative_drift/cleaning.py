"""Cleaning of article bodies before they reach embeddings and keyword extraction.

`clean_text` runs every step in order: HTML tags, embed-script debris, event-promo copy, then
whitespace. Tag stripping runs first so that tag-wrapped remnants are gone before the bare-text
patterns run.
"""

import re

# HTML tags are stripped by a whitelist of real tag names, via regex, never by a generic
# `<word ...>` pattern. News text contains bracket prose that is not markup (`<redacted>`,
# `<checks notes>`, `<sarcasm>`) and transcript stage directions (`<laughter>`,
# `<audience laughter>`) that must survive. A regex changes only the substrings it matches, so
# everything else stays byte-identical. An HTML parser re-serialises its whole tree instead and
# rewrites such prose, for example `<audience laughter>` into `<audience laughter="">`.
#
# `link` is deliberately not whitelisted: it occurs both as markup and as a prose placeholder
# ("you need to see this! <link>"), and stripping it would delete real text.
#
# Known, accepted side effect: a regex cannot tell a JavaScript string literal from markup, so
# tag-like syntax inside bare script text, such as `document.write('<iframe ...></iframe>')`, is
# matched as a tag (up to its first literal `>`) and stripped. That only affects script debris,
# never article prose.
DECOMPOSE_TAGS = frozenset({"script", "style"})
UNWRAP_TAGS = frozenset(
    {
        "a",
        "div",
        "img",
        "span",
        "p",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "section",
        "strong",
        "em",
        "br",
        "blockquote",
        "small",
        "svg",
        "meta",
        "title",
        "body",
        "head",
        "html",
        "iframe",
        "video",
        "audio",
        "td",
        "li",
        "ul",
        "object",
        "canvas",
        "hr",
        "b",
        "dialog",
        "center",
        "blink",
    }
)

_DECOMPOSE_ALT = "|".join(sorted(DECOMPOSE_TAGS))
_UNWRAP_ALT = "|".join(sorted(UNWRAP_TAGS))

# script and style: remove the whole element, self-closing or paired with its content.
_DECOMPOSE_PATTERN = re.compile(
    rf"<(?:{_DECOMPOSE_ALT})\b[^>]*?(?:/>|>.*?</(?:{_DECOMPOSE_ALT})\s*>)",
    re.IGNORECASE | re.DOTALL,
)
# Every other whitelisted tag: remove only the delimiters and keep the inner text. What follows
# the tag name must look like markup (a close, a self-close or an attribute assignment), not
# arbitrary `[^>]*`, which would delete a whole bracket phrase whose first word happens to be a
# tag name, such as `<center of attention>`.
_UNWRAP_PATTERN = re.compile(
    rf"</?(?:{_UNWRAP_ALT})\b(?:\s*/?>|\s+[a-zA-Z-]+\s*=[^>]*>)",
    re.IGNORECASE,
)

# WordPress (Jetpack) iframe-resize script left in article bodies as bare text, not wrapped in
# `<script>`. Each occurrence is keyed on a 32-hex embed hash, optionally suffixed with
# `-<digits>-<digits>`. Only the short, stable start and end of the template are matched, with a
# bounded gap: a real occurrence is about 1,500 characters long, and the bound makes it
# impossible for a truncated occurrence (missing its end) to match on into a later, complete one
# and delete the prose in between.
_WP_START = re.escape(
    "( function() { var func = function() { var iframe = document.getElementById('wpcom-iframe-"
)
_WP_HASH = r"[0-9a-f]{32}(?:-\d+-\d+)?"
_WP_AFTER_HASH = re.escape("')")
_WP_END = re.escape("document.attachEvent( 'onreadystatechange', func ); } } )();")
WP_IFRAME_RESIZE_PATTERN = re.compile(
    _WP_START + _WP_HASH + _WP_AFTER_HASH + r".{0,2000}?" + _WP_END,
    re.DOTALL,
)

# Promotional copy for the publisher's own events, embedded in article bodies of the TechCrunch
# dataset. Anchored on an event name, never on a bare "register now", which also occurs in
# unrelated prose. `.{0,600}?` bounds the match so that it cannot run across unrelated content to
# a much later call to action. Two orderings, because the call to action appears on either side
# of the event name. The copy varies a lot, so these patterns catch most but not all variants.
_EVENT = (
    r"(?:(?:TechCrunch|TC)\s+(?:Disrupt|Early Stage|Sessions|Founder Summit)"
    r"|All Stage|Startup Battlefield|Startup Alley)"
)
_CALL_TO_ACTION = r"[Rr]egister\s+(?:now|here)\b"
EVENT_PROMO_PATTERNS = (
    re.compile(r"Techcrunch event.*?REGISTER NOW", re.IGNORECASE),
    re.compile(rf"{_EVENT}.{{0,600}}?{_CALL_TO_ACTION}[^.!?]*[.!?]", re.IGNORECASE | re.DOTALL),
    re.compile(rf"{_CALL_TO_ACTION}[^.!?]*?{_EVENT}[^.!?]*[.!?]", re.IGNORECASE | re.DOTALL),
)

_WHITESPACE = re.compile(r"\s+")


def strip_html_tags(text: str) -> str:
    """Remove script and style elements with their content; unwrap the other whitelisted tags."""
    text = _DECOMPOSE_PATTERN.sub("", text)
    return _UNWRAP_PATTERN.sub("", text)


def strip_script_boilerplate(text: str) -> str:
    """Remove WordPress iframe-resize script left as bare text."""
    return WP_IFRAME_RESIZE_PATTERN.sub("", text)


def strip_event_promos(text: str) -> str:
    """Remove event-promo copy matched by `EVENT_PROMO_PATTERNS`."""
    for pattern in EVENT_PROMO_PATTERNS:
        text = pattern.sub("", text)
    return text


def normalise_whitespace(text: str) -> str:
    """Collapse every run of whitespace into one space and trim both ends."""
    return _WHITESPACE.sub(" ", text).strip()


def clean_text(text: str) -> str:
    """Run every cleaning step on an article body."""
    text = strip_html_tags(text)
    text = strip_script_boilerplate(text)
    text = strip_event_promos(text)
    return normalise_whitespace(text)
