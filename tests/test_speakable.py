"""`speakable`: the text a tts model is given, without what can't be spoken."""

from __future__ import annotations

import pytest

from modelship.infer.pipelines.realtime.output.speakable import speakable


class TestMarkdown:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("**Sure**, the `kitchen` lights are _on_.", "Sure, the kitchen lights are on."),
            ("## Steps\n- Buy milk\n> quoted", "Steps Buy milk quoted"),
            ("See [the docs](https://example.com) or ![a cat](cat.png).", "See the docs or a cat."),
            ("Read [Paris](https://en.wikipedia.org/wiki/Paris_(city)) now.", "Read Paris now."),
            ("Call snake_case_name now.", "Call snake_case_name now."),
            ("| a | b |", "a b"),
            ("1. First\n2. Second", "1. First 2. Second"),
        ],
    )
    def test_markdown_is_stripped(self, text, expected):
        assert speakable(text) == expected

    @pytest.mark.parametrize("text", ["---", "```python", "**", " . ", "* * *", "___"])
    def test_nothing_to_say_is_empty(self, text):
        assert speakable(text) == ""


class TestDividers:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("First part.\n\n---\n\nSecond part.", "First part. Second part."),
            ("First part. --- Second part.", "First part. Second part."),
            ("First part. * * * Second part.", "First part. Second part."),
            ("Ok. ____ Next.", "Ok. Next."),
        ],
    )
    def test_a_divider_is_removed_where_it_stands(self, text, expected):
        assert speakable(text) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("A well-known snake_case name.", "A well-known snake_case name."),
            ("It is a--b.", "It is a--b."),
            ("Use ***bold italic*** here.", "Use bold italic here."),
            ("5 - 3 = 2", "5 - 3 = 2"),
        ],
    )
    def test_dashes_and_marks_inside_text_stay(self, text, expected):
        assert speakable(text) == expected


class TestSymbols:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Paris! \U0001f1eb\U0001f1f7 Nice \U0001f629", "Paris! Nice"),
            ("Great \U0001f44d\U0001f3fd job", "Great job"),
            ("Family \U0001f468‍\U0001f469‍\U0001f467 time", "Family time"),
            ("Heart ❤️ and star ⭐", "Heart and star"),
            ("Done ✓ and ✔️", "Done and"),
            ("a → b ⇒ c ⟶ d ⭢ e", "a b c d e"),
            ("Press 1⃣ now", "Press 1 now"),
        ],
    )
    def test_emoji_and_arrows_are_removed(self, text, expected):
        assert speakable(text) == expected

    @pytest.mark.parametrize(
        "text",
        ["It costs $5 or €5, 50% off.", "2 + 2 = 4, 3 × 3 ≈ 9", "Café © ™", "こんにちは世界", "Привет, мир"],  # noqa: RUF001
    )
    def test_spoken_symbols_and_other_scripts_stay(self, text):
        assert speakable(text) == text

    def test_only_symbols_leaves_nothing_to_say(self):
        assert speakable("\U0001f600 \U0001f389 →") == ""


class TestLinksTagsAndHashtags:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Read https://example.com/a?b=1 now.", "Read now."),
            ("Visit www.example.com, or don't.", "Visit , or don't."),
            ("(see https://example.com/x)", "(see )"),
            ("Docs: http://a.io/x.", "Docs: ."),
        ],
    )
    def test_bare_links_are_removed_without_the_punctuation_after_them(self, text, expected):
        assert speakable(text) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Line one<br>line two", "Line one line two"),
            ("<b>Bold</b> and <a href='x'>a link</a>", "Bold and a link"),
            ("a < b and c > d", "a < b and c > d"),
            ("1 <3 you", "1 <3 you"),
        ],
    )
    def test_html_tags_are_removed_and_their_text_kept(self, text, expected):
        assert speakable(text) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Nice #tag here", "Nice here"),
            ("#Paris #travel_2024 trip", "trip"),
            ("It is item #1, in C# and F#.", "It is item #1, in C# and F#."),
            ("## Heading", "Heading"),
        ],
    )
    def test_hashtags_are_removed(self, text, expected):
        assert speakable(text) == expected

    def test_the_example_from_the_card(self):
        text = "a → b (see https://example.com/x) #tag <br>"
        assert speakable(text) == "a b (see )"
