"""libespeak-ng through ctypes: text to IPA phonemes, sentence by sentence, the way Kokoro and Piper voices were
trained on (piper-phonemize's `phonemize_espeak`).

The bootstrapper provisions the library and its data (`MSHIP_ESPEAK_NG_LIB`, `MSHIP_ESPEAK_NG_DATA`). The library
keeps global state and can crash the process, so `Espeak` (`espeak.py`) loads it in a helper process only."""

import ctypes
import os
import unicodedata
from collections.abc import Iterable, Iterator
from typing import NamedTuple

_AUDIO_OUTPUT_SYNCHRONOUS = 0x02
_CHARS_UTF8 = 1
_PHONEMES_IPA = 0x02

# translate.h's clause terminators: the low 20 bits name the punctuation, the sentence bit ends a sentence.
_PUNCTUATION_MASK = 0x000FFFFF
_TYPE_CLAUSE = 0x00040000
_TYPE_SENTENCE = 0x00080000
_INTONATION_COMMA = 0x00001000
_INTONATION_QUESTION = 0x00002000
_INTONATION_EXCLAMATION = 0x00003000
_PUNCTUATION = {
    40 | _TYPE_SENTENCE: ".",
    40 | _INTONATION_QUESTION | _TYPE_SENTENCE: "?",
    45 | _INTONATION_EXCLAMATION | _TYPE_SENTENCE: "!",
    20 | _INTONATION_COMMA | _TYPE_CLAUSE: ", ",
    30 | _TYPE_CLAUSE: ": ",
    30 | _INTONATION_COMMA | _TYPE_CLAUSE: "; ",
}


class Clause(NamedTuple):
    """One clause as espeak-ng returns it: its phonemes and the terminator that ended it."""

    phonemes: str
    terminator: int


class EspeakNgPaths(NamedTuple):
    library: str
    data: str


def paths_from_env() -> EspeakNgPaths:
    library = os.environ.get("MSHIP_ESPEAK_NG_LIB")
    data = os.environ.get("MSHIP_ESPEAK_NG_DATA")
    if not library or not data:
        raise RuntimeError(
            "MSHIP_ESPEAK_NG_LIB and MSHIP_ESPEAK_NG_DATA must point at the espeak-ng build `mship bootstrap` "
            "provisions; run modelship through `mship`."
        )
    return EspeakNgPaths(library, data)


class EspeakNg:
    def __init__(self, paths: EspeakNgPaths):
        lib = ctypes.CDLL(paths.library)
        lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
        lib.espeak_TextToPhonemesWithTerminator.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.espeak_TextToPhonemesWithTerminator.restype = ctypes.c_char_p
        if lib.espeak_Initialize(_AUDIO_OUTPUT_SYNCHRONOUS, 0, paths.data.encode(), 0) < 0:
            raise RuntimeError(f"espeak-ng could not load its data from {paths.data}")
        self._lib = lib

    def phonemize(self, text: str, voice: str) -> list[list[str]]:
        """A list of sentences, each a list of phoneme-symbol strings."""
        return sentences(self._clauses(text, voice))

    def _clauses(self, text: str, voice: str) -> Iterator[Clause]:
        if self._lib.espeak_SetVoiceByName(voice.encode()) != 0:
            raise ValueError(f"espeak-ng has no voice {voice!r}")
        # espeak-ng advances the pointer through the buffer and sets it to NULL after the last clause.
        buffer = ctypes.create_string_buffer(text.encode())
        cursor = ctypes.c_void_p(ctypes.addressof(buffer))
        terminator = ctypes.c_int(0)
        while cursor.value:
            phonemes = self._lib.espeak_TextToPhonemesWithTerminator(
                ctypes.byref(cursor), _CHARS_UTF8, _PHONEMES_IPA, ctypes.byref(terminator)
            )
            yield Clause((phonemes or b"").decode(), terminator.value)


def sentences(clauses: Iterable[Clause]) -> list[list[str]]:
    """Joins clauses into sentences: decomposed (NFD), without espeak-ng's `(lang)` switch markers, each clause
    followed by its punctuation, a new sentence after each sentence terminator."""
    result: list[list[str]] = []
    current: list[str] | None = None
    for clause in clauses:
        if current is None:
            current = []
            result.append(current)
        current.extend(_without_language_flags(unicodedata.normalize("NFD", clause.phonemes)))
        current.extend(_PUNCTUATION.get(clause.terminator & _PUNCTUATION_MASK, ""))
        if clause.terminator & _TYPE_SENTENCE:
            current = None
    return result


def _without_language_flags(phonemes: str) -> list[str]:
    """espeak-ng wraps words it reads in another language in `(lang)` markers."""
    out: list[str] = []
    inside = False
    for symbol in phonemes:
        if inside:
            inside = symbol != ")"
        elif symbol == "(":
            inside = True
        else:
            out.append(symbol)
    return out
