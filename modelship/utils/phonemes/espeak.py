"""espeak-ng phonemization in a restartable helper process.

libespeak-ng is C with global state, so it runs in a spawned subprocess: a crash
raises EspeakError for the one request and the helper is restarted, leaving the
replica alive. One lock serializes the pipe."""

import multiprocessing as mp
import threading
from collections.abc import Callable
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess

from modelship.utils.phonemes.espeak_ng import EspeakNg, EspeakNgPaths, paths_from_env


class EspeakError(RuntimeError):
    pass


def _worker(conn: Connection, paths: EspeakNgPaths) -> None:
    espeak = EspeakNg(paths)
    while True:
        try:
            text, voice = conn.recv()
        except EOFError:
            return
        conn.send(espeak.phonemize(text, voice))


class Espeak:
    def __init__(
        self,
        paths: EspeakNgPaths | None = None,
        worker: Callable[[Connection, EspeakNgPaths], None] = _worker,
    ):
        self._paths = paths or paths_from_env()
        self._worker = worker
        self._ctx = mp.get_context("spawn")
        self._lock = threading.Lock()
        self._proc: BaseProcess
        self._parent: Connection
        self._start()

    def _start(self) -> None:
        self._parent, child = self._ctx.Pipe()
        self._proc = self._ctx.Process(target=self._worker, args=(child, self._paths), daemon=True)
        self._proc.start()
        child.close()

    def phonemize(self, text: str, voice: str) -> list[list[str]]:
        """A list of sentences, each a list of phoneme-symbol strings."""
        with self._lock:
            try:
                self._parent.send((text, voice))
                return self._parent.recv()
            except (EOFError, BrokenPipeError) as err:
                self._proc.join()
                code = self._proc.exitcode
                self._start()
                raise EspeakError(f"espeak phonemizer crashed (exit {code})") from err

    def close(self) -> None:
        with self._lock:
            self._proc.terminate()
            self._proc.join()
            self._parent.close()
