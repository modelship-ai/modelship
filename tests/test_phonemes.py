"""Unit tests for the shared phoneme primitives: token table, text shaping, the
CJK lexicon, espeak-ng's clause handling and the helper process's recovery. The
real-library check runs only where `mship bootstrap` provisioned espeak-ng."""

import os

import pytest

from modelship.utils.phonemes import lexicon
from modelship.utils.phonemes.espeak import Espeak, EspeakError
from modelship.utils.phonemes.espeak_ng import Clause, EspeakNg, EspeakNgPaths, paths_from_env, sentences
from modelship.utils.phonemes.japanese import _pieces
from modelship.utils.phonemes.text import normalize_punctuation, split_to_limit
from modelship.utils.phonemes.tokens import TokenTable


def _tokens(tmp_path, symbols):
    path = tmp_path / "tokens.txt"
    path.write_text("".join(f"{s} {i}\n" for i, s in enumerate(symbols)), encoding="utf-8")
    return TokenTable.load(str(path))


class TestTokenTable:
    def test_blank_symbol_is_a_space(self, tmp_path):
        path = tmp_path / "tokens.txt"
        path.write_text(" 0\na 1\n", encoding="utf-8")
        table = TokenTable.load(str(path))
        assert " " in table
        assert table.symbol_to_id[" "] == 0
        assert table.id_to_symbol[1] == "a"

    def test_multi_codepoint_symbol_rejected(self, tmp_path):
        path = tmp_path / "tokens.txt"
        path.write_text("ab 0\n", encoding="utf-8")
        with pytest.raises(ValueError, match="single codepoint"):
            TokenTable.load(str(path))

    def test_membership(self, tmp_path):
        table = _tokens(tmp_path, [" ", "a", "b"])
        assert "a" in table
        assert "z" not in table


class TestNormalizePunctuation:
    def test_fullwidth_and_ascii_mapped(self):
        assert normalize_punctuation("a，b。c") == "a,b.c"
        assert normalize_punctuation("a：b") == "a:b"

    def test_ascii_colon_becomes_comma(self):
        assert normalize_punctuation("a:b") == "a,b"

    def test_whitespace_collapsed(self):
        assert normalize_punctuation("a   b\n\tc") == "a b c"


class TestSplitToLimit:
    def test_short_run_is_one_piece(self):
        assert split_to_limit(list("abc"), 10) == [list("abc")]

    def test_prefers_comma_boundary(self):
        symbols = list("aa,bbbb")
        assert split_to_limit(symbols, 5) == [list("aa,"), list("bbbb")]

    def test_falls_back_to_space_and_drops_it(self):
        symbols = list("aaa bbbb")
        assert split_to_limit(symbols, 5) == [list("aaa"), list("bbbb")]

    def test_hard_cut_without_a_boundary(self):
        symbols = list("aaaaaaaa")
        assert split_to_limit(symbols, 5) == [list("aaaaa"), list("aaa")]

    def test_recurses_past_multiple_limits(self):
        symbols = list("aa bb cc dd")
        assert all(len(p) <= 3 for p in split_to_limit(symbols, 3))


class TestLexicon:
    def _lex(self, tmp_path, lines, symbols):
        table = _tokens(tmp_path, symbols)
        path = tmp_path / "lexicon.txt"
        path.write_text("".join(lines), encoding="utf-8")
        return lexicon.load_lexicon(str(path), table)

    def test_first_entry_wins(self, tmp_path):
        words = self._lex(tmp_path, ["好 a b\n", "好 a\n"], [" ", "a", "b"])
        assert words["好"] == "ab"

    def test_entry_with_unknown_symbol_dropped(self, tmp_path):
        words = self._lex(tmp_path, ["好 a z\n", "行 a\n"], [" ", "a", "b"])
        assert "好" not in words
        assert words["行"] == "a"

    def test_segment_longest_match(self, tmp_path):
        words = self._lex(tmp_path, ["你好 a\n", "你 b\n", "好 b\n"], [" ", "a", "b"])
        assert lexicon.segment("你好", words) == ["你好"]

    def test_segment_per_char_fallback(self, tmp_path):
        words = self._lex(tmp_path, ["你 a\n", "好 b\n"], [" ", "a", "b"])
        assert lexicon.segment("你好吗", words) == ["你", "好", "吗"]

    def test_word_phones_falls_back_per_char(self, tmp_path):
        words = self._lex(tmp_path, ["你 a\n", "好 b\n"], [" ", "a", "b"])
        assert lexicon.word_phones("你好", words) == "ab"
        assert lexicon.word_phones("吗", words) == ""


class TestJapanesePieces:
    def test_short_text_is_one_piece(self):
        assert _pieces("今日は晴れ。") == ["今日は晴れ。"]

    def test_long_digit_runs_are_grouped(self):
        assert _pieces("12345678901234") == ["123456789 01234"]

    def test_splits_at_sentence_boundaries_under_the_limit(self):
        text = "あ" * 60 + "。" + "い" * 60 + "。"
        pieces = _pieces(text)
        assert all(len(p) <= 100 for p in pieces)
        assert "".join(pieces) == text

    def test_hard_splits_an_overlong_sentence(self):
        text = "あ" * 250
        pieces = _pieces(text)
        assert all(len(p) <= 100 for p in pieces)
        assert "".join(pieces) == text


# translate.h's CLAUSE_PERIOD, CLAUSE_COMMA, CLAUSE_QUESTION and a clause espeak-ng ends with no punctuation.
_PERIOD = 40 | 0x00080000
_COMMA = 20 | 0x00001000 | 0x00040000
_QUESTION = 40 | 0x00002000 | 0x00080000
_NONE = 0x00004000 | 0x00040000


class TestSentences:
    def test_punctuation_follows_its_clause(self):
        assert sentences([Clause("ab", _COMMA), Clause("cd", _PERIOD)]) == [list("ab, cd.")]

    def test_a_sentence_terminator_starts_a_new_sentence(self):
        assert sentences([Clause("ab", _QUESTION), Clause("cd", _PERIOD)]) == [list("ab?"), list("cd.")]

    def test_a_clause_without_punctuation_adds_nothing(self):
        assert sentences([Clause("ab", _NONE)]) == [list("ab")]

    def test_language_switch_markers_are_dropped(self):
        assert sentences([Clause("ab(hi)cd(es)ef", _PERIOD)]) == [list("abcdef.")]

    def test_phonemes_are_decomposed(self):
        assert sentences([Clause("ç", _PERIOD)]) == [["c", "\u0327", "."]]

    def test_no_clauses_no_sentences(self):
        assert sentences([]) == []


class TestPathsFromEnv:
    def test_both_variables_are_required(self, monkeypatch):
        monkeypatch.setenv("MSHIP_ESPEAK_NG_LIB", "/builds/libespeak-ng.so")
        monkeypatch.delenv("MSHIP_ESPEAK_NG_DATA", raising=False)
        with pytest.raises(RuntimeError, match="mship bootstrap"):
            paths_from_env()

    def test_reads_both(self, monkeypatch):
        monkeypatch.setenv("MSHIP_ESPEAK_NG_LIB", "/builds/libespeak-ng.so")
        monkeypatch.setenv("MSHIP_ESPEAK_NG_DATA", "/builds/espeak-ng-data")
        assert paths_from_env() == EspeakNgPaths("/builds/libespeak-ng.so", "/builds/espeak-ng-data")


def _crashing_worker(conn, paths) -> None:
    """Answers like the real helper until asked for `crash`, then dies the way a native fault does."""
    while True:
        try:
            text, _voice = conn.recv()
        except EOFError:
            return
        if text == "crash":
            os.abort()
        conn.send([list(text)])


class TestEspeakRecovery:
    def test_crash_raises_then_restarts(self):
        espeak = Espeak(EspeakNgPaths("unused", "unused"), worker=_crashing_worker)
        try:
            assert espeak.phonemize("hello", "en-us") == [list("hello")]
            with pytest.raises(EspeakError):
                espeak.phonemize("crash", "en-us")
            assert espeak.phonemize("hello", "en-us") == [list("hello")]
        finally:
            espeak.close()


@pytest.mark.skipif(
    not (os.environ.get("MSHIP_ESPEAK_NG_LIB") and os.environ.get("MSHIP_ESPEAK_NG_DATA")),
    reason="no espeak-ng build: run under `mship bootstrap`'s environment",
)
class TestEspeakNgLibrary:
    @pytest.fixture(scope="class")
    def espeak(self):
        return EspeakNg(paths_from_env())

    def test_phonemizes_sentence_by_sentence(self, espeak):
        assert ["".join(s) for s in espeak.phonemize("Hello world. How are you?", "en-us")] == [
            "həlˈoʊ wˈɜːld.",  # noqa: RUF001
            "hˈaʊ ɑːɹ juː?",  # noqa: RUF001
        ]

    def test_every_clause_terminator_puts_its_punctuation_back(self, espeak):
        """`_PUNCTUATION` copies translate.h's internal CLAUSE_* values: a bump that renumbers them drops marks."""
        out = ["".join(s) for s in espeak.phonemize("One, two: three; four! Five? Six.", "en-us")]
        assert ["".join(c for c in s if c in ".,?!:;") for s in out] == [",:;!", "?", "."]
        assert all(mark in out[0] for mark in (", ", ": ", "; "))

    def test_survives_the_input_that_crashed_1_52_0(self, espeak):
        assert espeak.phonemize(":-\u0960", "es")

    def test_an_unknown_voice_is_refused(self, espeak):
        with pytest.raises(ValueError, match="no voice"):
            espeak.phonemize("hello", "xx-nope")
