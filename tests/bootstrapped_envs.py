"""The loader environments of the mship that `make bootstrap` installed, for the integration tests that need one."""

import contextlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from modelship.utils.loader_envs import launcher_name

_DETECT_PARSERS = Path(__file__).with_name("detect_parsers.py")


def bootstrapped_variant() -> str:
    """The variant `make bootstrap` installed."""
    stamp = (Path(os.environ["MSHIP_HOME"]) / "env").read_text()
    return dict(line.split("=", 1) for line in stamp.splitlines() if not line.startswith("#"))["MSHIP_VARIANT"]


def loader_launcher(loader: str) -> Path | None:
    """The launcher of *loader*'s environment, or None when `make bootstrap` didn't install it."""
    envs = Path(os.environ.get("MSHIP_EXTRA_LOADERS_DIR") or Path(os.environ["MSHIP_HOME"]) / "envs")
    launcher = envs / bootstrapped_variant() / loader / "bin" / launcher_name(loader)
    return launcher if launcher.exists() else None


def require_loader_env(loader: str) -> Path:
    """The launcher of *loader*'s environment; skips the test when `make bootstrap` didn't install it."""
    launcher = loader_launcher(loader)
    if launcher is None:
        pytest.skip(
            f"the bootstrapped mship has no {loader} environment: run make bootstrap VARIANT=<variant> EXTRA_LOADERS=all"
        )
    return launcher


class ParserDetector:
    """Asks one `detect_parsers.py` process, in the bootstrapped vllm environment, for each model's parsers."""

    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        launcher = require_loader_env("vllm")
        with open(log_path, "w") as log_file:
            self._process = subprocess.Popen(
                # -P: the script's folder, this one, stays off its sys.path
                [str(launcher), "-P", str(_DETECT_PARSERS)],
                cwd=launcher.parent,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log_file,
                text=True,
            )

    def detect(self, model: str) -> tuple[str | None, str | None]:
        """*model*'s tool parser and reasoning parser; skips the test when the model can't be fetched."""
        stdin, stdout = self._process.stdin, self._process.stdout
        assert stdin is not None and stdout is not None
        # a process that died answers nothing, which fails the test below
        with contextlib.suppress(BrokenPipeError):
            stdin.write(f"{model}\n")
            stdin.flush()
        answer = stdout.readline()
        if not answer:
            pytest.fail(f"detect_parsers.py exited.\nLog file: {self._log_path}\n{self._log_path.read_text()[-4000:]}")
        found = json.loads(answer)
        if "unfetched" in found:
            pytest.skip(f"could not fetch {model!r}: {found['unfetched']}")
        if "error" in found:
            pytest.fail(f"detecting the parsers of {model!r} failed:\n{found['error']}")
        return found["tool_parser"], found["reasoning_parser"]

    def close(self) -> None:
        self._process.kill()
        self._process.communicate()
