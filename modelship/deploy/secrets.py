"""The head's secrets file: a YAML mapping of names to strings that configs refer to as `{secret: name}`, so no
secret value travels in a config, a deploy request or Serve's settings. The deploy coordinator holds one
`SecretsFile` and hands one value at a time to the replicas that ask for it; nothing else reads the file. mship never
creates it: a missing file holds no secrets, and the file is read again whenever it changes, so a deploy can name a
secret added after `mship start`. Ray/torch-free."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml

from modelship.logging import get_logger
from modelship.utils.cache import mship_home

logger = get_logger("deploy.secrets")

SECRETS_FILE_ENV = "MSHIP_SECRETS_FILE"


def secrets_path() -> str:
    """`$MSHIP_SECRETS_FILE`, or `secrets.yaml` in the modelship home, as an absolute path."""
    path = os.environ.get(SECRETS_FILE_ENV) or os.path.join(mship_home(), "secrets.yaml")
    return os.path.abspath(os.path.expanduser(path))


class MalformedSecretsError(ValueError):
    """The file isn't a mapping of names to strings. Its message never quotes the file's contents."""


@dataclass
class SecretsFile:
    """The secrets file at *path*, read again when its size, mtime or inode changes. A file that can't be read or
    parsed is logged and its last good contents are kept, so a half-written edit never drops a secret in use."""

    path: str
    _values: dict[str, str] = field(default_factory=dict)
    # (inode, size, mtime_ns) of the file last read; None while it is missing
    _signature: tuple[int, int, int] | None = None
    _found: bool = False

    def names(self) -> set[str]:
        self._refresh()
        return set(self._values)

    def value(self, name: str) -> str | None:
        self._refresh()
        return self._values.get(name)

    def location(self) -> str:
        """The path, and whether it exists, for a message about a name it lacks."""
        self._refresh()
        return self.path if self._found else f"{self.path}, not found"

    def _refresh(self) -> None:
        try:
            stat = os.stat(self.path)
        except FileNotFoundError:
            if self._found:
                logger.info("Secrets file %s is gone; no secrets", self.path)
            self._values, self._signature, self._found = {}, None, False
            return
        except OSError as exc:
            logger.error("Could not read the secrets file %s (%s); keeping its last contents", self.path, exc.strerror)
            return
        signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if signature == self._signature:
            return
        self._signature, self._found = signature, True
        try:
            with open(self.path, encoding="utf-8") as f:
                values = _parse(f.read())
        except OSError as exc:
            logger.error("Could not read the secrets file %s (%s); keeping its last contents", self.path, exc.strerror)
            return
        except MalformedSecretsError as exc:
            logger.error("Secrets file %s: %s; keeping its last contents", self.path, exc)
            return
        self._values = values
        logger.info("Read the secrets file %s: %d secrets", self.path, len(values))


def _parse(text: str) -> dict[str, str]:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}" if mark is not None else ""
        # the parser's own message can quote the line, a secret's value included
        raise MalformedSecretsError(f"not valid YAML{where}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise MalformedSecretsError("not a mapping of names to strings")
    for name, value in data.items():
        if not isinstance(name, str) or not name:
            raise MalformedSecretsError("a secret's name is not a string")
        if not isinstance(value, str):
            raise MalformedSecretsError(f"secret {name!r} is not a string; quote it")
    return dict(data)


__all__ = ["SECRETS_FILE_ENV", "MalformedSecretsError", "SecretsFile", "secrets_path"]
