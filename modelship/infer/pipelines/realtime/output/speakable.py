"""What of an answer's text a tts model should be given: the LLM's text without what can't be spoken, like Markdown,
links, HTML, hashtags, emoji and arrows. Pure text functions, applied to the text sent to tts only; the transcript
keeps the LLM's text. Used by `chunker.py` (to tell a piece with nothing to say) and `speech.py`."""

import re

# emoji, pictographs, flags and skin tones; arrows; miscellaneous symbols and dingbats; and the joiners and
# selectors that build an emoji from them
_SYMBOLS = "\U0001f000-\U0001fbff←-⇿☀-➿⟰-⟿⤀-⥿⬀-⯿︀-️‍⃣"
# a link or file name ends at a character that isn't sentence punctuation or a closing bracket
_URL = r"(?:https?://|www\.)[^\s<>]*[^\s<>.,;:!?)\]}'\"”’]"  # noqa: RUF001

# Applied in order; each pattern's matches become its replacement.
_RULES = (
    # code fences, with their language
    (re.compile(r"```[^\n]*"), " "),
    # links and images, as their text; the address may hold one level of parentheses
    (re.compile(r"!?\[([^\]]*)\]\((?:[^()]|\([^()]*\))*\)"), r"\1"),
    # bare links
    (re.compile(_URL), " "),
    # HTML tags: a letter follows the `<`, so "a < b" stays
    (re.compile(r"</?[A-Za-z][^<>]*>"), " "),
    # a run of three or more `-`, `*` or `_` between spaces or lines, whether it sits on its own line or ended up
    # beside a sentence
    (re.compile(r"(?<!\S)([-*_])(?:[ \t]*\1){2,}(?!\S)"), " "),
    # headings, quotes and bullets
    (re.compile(r"^\s{0,3}(#{1,6}|>+|[-*+])\s+", re.MULTILINE), ""),
    # hashtags: `#` starts a word and a letter follows, so "#1", "C#" and "##" stay
    (re.compile(r"(?<![\w#])#(?=[^\W\d_])\w+"), ""),
    (re.compile(r"\*+|`+|~~"), ""),
    # underscores around a word, not inside one
    (re.compile(r"(?<!\w)_+(?=\S)|(?<=\S)_+(?!\w)"), ""),
    (re.compile(r"\|"), " "),
    (re.compile(f"[{_SYMBOLS}]+"), " "),
    # the brackets a removed link or tag leaves empty
    (re.compile(r"\(\s*\)|\[\s*\]"), " "),
)


def speakable(text: str) -> str:
    """*text* without what can't be spoken; empty when nothing in it can be spoken."""
    for pattern, replacement in _RULES:
        text = pattern.sub(replacement, text)
    text = " ".join(text.split())
    return text if any(char.isalnum() for char in text) else ""
