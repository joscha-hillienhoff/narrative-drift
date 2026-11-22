import pytest

from narrative_drift.cleaning import (
    DECOMPOSE_TAGS,
    UNWRAP_TAGS,
    clean_text,
    normalise_whitespace,
    strip_event_promos,
    strip_html_tags,
    strip_script_boilerplate,
)

WP_HASH = "0123456789abcdef0123456789abcdef"


def wp_resize_script(embed_hash: str = WP_HASH, middle: str = " var x = 1; ") -> str:
    """A synthetic occurrence of the WordPress iframe-resize script, start and end verbatim."""
    return (
        "( function() { var func = function() { var iframe = document.getElementById("
        f"'wpcom-iframe-{embed_hash}') if ( iframe ) {{ iframe.onload = function() {{"
        f"{middle}'frame_id': 'wpcom-iframe-{embed_hash}' }} }} }} "
        "document.attachEvent( 'onreadystatechange', func ); } } )();"
    )


class TestStripHtmlTags:
    def test_unwraps_markup_and_keeps_inner_text(self) -> None:
        text = '<div class="body"><p>First <strong>bold</strong> point.</p><br/>Second.</div>'
        assert strip_html_tags(text) == "First bold point.Second."

    def test_unwraps_nested_and_repeated_tags(self) -> None:
        assert strip_html_tags("<div><div><span>inner</span> text</div> more</div> tail") == (
            "inner text more tail"
        )

    def test_removes_script_and_style_with_their_content(self) -> None:
        text = "Before. <script>track('x'); var y = 1;</script> <style>.a{color:red}</style> After."
        assert strip_html_tags(text) == "Before.   After."

    def test_removes_self_closing_script(self) -> None:
        text = 'Before. <script src="widget.js" type="text/javascript" /> After.'
        assert strip_html_tags(text) == "Before.  After."

    def test_tag_names_are_case_insensitive(self) -> None:
        assert strip_html_tags("<P>Loud</P> <SCRIPT>x()</SCRIPT>") == "Loud "

    @pytest.mark.parametrize(
        "text",
        [
            "The panel replied, <audience laughter> and moved on.",
            "The memo said <redacted> and that is <checks notes> still true. <sarcasm> Great.",
            "He paused <a moment of silence> and continued.",
            "The demo was the <center of attention> tonight.",
            "<video game noises> in the background",
            "Plain prose without any markup.",
        ],
    )
    def test_bracket_prose_is_byte_identical(self, text: str) -> None:
        assert strip_html_tags(text) == text

    def test_link_is_left_alone(self) -> None:
        text = 'Read this: <link href="https://example.org/story"/> or this <link>.'
        assert strip_html_tags(text) == text

    def test_tag_syntax_in_bare_script_text_is_stripped(self) -> None:
        text = 'document.write(\'<iframe src="x" height="1"></iframe>\'); done'
        assert strip_html_tags(text) == "document.write(''); done"

    def test_tag_sets_are_disjoint(self) -> None:
        assert not DECOMPOSE_TAGS & UNWRAP_TAGS


class TestStripScriptBoilerplate:
    def test_removes_the_script_and_keeps_the_prose_around_it(self) -> None:
        text = f"Before the embed. {wp_resize_script()} After the embed."
        assert strip_script_boilerplate(text) == "Before the embed.  After the embed."

    def test_removes_every_occurrence_and_the_suffixed_hash_form(self) -> None:
        text = f"A {wp_resize_script()} B {wp_resize_script(WP_HASH + '-12-3')} C"
        assert strip_script_boilerplate(text) == "A  B  C"

    def test_a_truncated_occurrence_never_spans_into_a_later_one(self) -> None:
        truncated = wp_resize_script()[:200]
        prose = "Real article prose that must survive. " * 60
        text = f"{truncated} {prose}{wp_resize_script()}"
        assert strip_script_boilerplate(text) == f"{truncated} {prose}"

    def test_text_without_the_script_is_unchanged(self) -> None:
        text = "An article that mentions document.getElementById in passing."
        assert strip_script_boilerplate(text) == text


class TestStripEventPromos:
    def test_removes_promo_with_call_to_action_after_the_event_name(self) -> None:
        text = (
            "The story ends here. TechCrunch Disrupt returns this fall with invented talks. "
            "Register now to save. Next paragraph."
        )
        assert strip_event_promos(text) == "The story ends here.  Next paragraph."

    def test_removes_promo_with_call_to_action_before_the_event_name(self) -> None:
        text = "Story text. Register here: All Stage kicks off soon in an invented city. More text."
        assert strip_event_promos(text) == "Story text.  More text."

    def test_removes_the_classic_marker_form(self) -> None:
        text = "Story. Techcrunch event invented copy here REGISTER NOW and more story."
        assert strip_event_promos(text) == "Story.  and more story."

    def test_register_now_without_an_event_name_is_kept(self) -> None:
        text = "The invented pottery class is popular, so register now if you want a seat."
        assert strip_event_promos(text) == text

    def test_a_distant_call_to_action_is_not_reached(self) -> None:
        text = "Coverage from TechCrunch Disrupt. " + "Unrelated prose. " * 50 + "Register now."
        assert strip_event_promos(text) == text


def test_normalise_whitespace() -> None:
    assert normalise_whitespace("  one\n\ttwo   three \u00a0 ") == "one two three"


def test_clean_text_runs_every_step() -> None:
    text = (
        "<p>An invented launch.</p>\n"
        f"<script>x()</script>{wp_resize_script()}\n"
        "Startup Battlefield applications are open. Register now for invented tickets.\n"
        "<p>The <em>end</em>.</p>"
    )
    assert clean_text(text) == "An invented launch. The end."
