"""Stdlib port of `modelship.utils.fetch_and_extract_archive`, which imports
`requests`."""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
import uuid

from .errors import BootstrapError

_SOCKET_TIMEOUT_SECONDS = 30
_ATTEMPTS = 3
_FIRST_RETRY_DELAY_SECONDS = 2.0
# A download at least this large reports its progress, every tenth of it.
_PROGRESS_MIN_BYTES = 64 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024

# Extraction filters: 3.12, backported to 3.10.12 / 3.11.4.
_HAS_EXTRACTION_FILTER = hasattr(tarfile, "data_filter")


class FetchError(BootstrapError):
    pass


def download(url: str, file_path: str, *, overwrite: bool = False) -> None:
    """Downloads *url* to *file_path*, trying again after a dropped connection or a server error, never after a
    client error such as a 404."""
    if not overwrite and os.path.isfile(file_path):
        return
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            _download_once(url, file_path)
            return
        except (OSError, http.client.HTTPException) as e:
            if attempt == _ATTEMPTS or not _retryable(e):
                tries = f" after {attempt} attempts" if attempt > 1 else ""
                raise FetchError(f"failed to download {url}{tries}: {e}") from e
            delay = _FIRST_RETRY_DELAY_SECONDS * 2 ** (attempt - 1)
            print(f"mship: downloading {url} failed ({e}); trying again in {delay:.0f}s", file=sys.stderr, flush=True)
            time.sleep(delay)


def _retryable(error: Exception) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code >= 500 or error.code == 429
    return True


def _download_once(url: str, file_path: str) -> None:
    tmp_path = f"{file_path}.{uuid.uuid4().hex}.tmp"
    try:
        with (
            urllib.request.urlopen(url, timeout=_SOCKET_TIMEOUT_SECONDS) as response,  # noqa: S310
            open(tmp_path, "wb") as f,
        ):
            _copy(response, f, url, int(response.headers.get("Content-Length") or 0))
        os.replace(tmp_path, file_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _copy(response, out, url: str, size: int) -> None:
    """Copies *response* to *out*, printing each tenth of a download of at least _PROGRESS_MIN_BYTES."""
    report = size >= _PROGRESS_MIN_BYTES
    if report:
        print(f"mship: downloading {os.path.basename(url)} ({size // (1024 * 1024)} MiB)", flush=True)
    done, reported = 0, 0
    while chunk := response.read(_CHUNK_BYTES):
        out.write(chunk)
        done += len(chunk)
        if report and (tenth := done * 10 // size) > reported:
            reported = tenth
            print(f"mship: {os.path.basename(url)} {min(tenth, 10) * 10}%", flush=True)
    if done < size:
        raise ConnectionError(f"the connection closed after {done} of {size} bytes")


def verify_sha256(path: str, expected: str) -> None:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise FetchError(f"{path} failed sha256 verification: expected {expected}, got {actual}")


def _escapes(path: str) -> bool:
    """True when `path` is absolute or normalizes above its own root."""
    return os.path.isabs(path) or os.path.normpath(path).split(os.sep)[0] == ".."


def _extract(tar: tarfile.TarFile, dest: str, *, flatten: bool) -> None:
    """`filter="data"` where the interpreter has it; the checks it would have applied
    by hand where it doesn't — names and link targets stay under dest, no devices or
    fifos, and modes lose setuid/setgid/sticky and group/other write. Links stay
    allowed: the llama.cpp assets ship SONAME symlinks the binary's rpath needs."""
    members = []
    for member in tar.getmembers():
        if flatten:
            member.name = os.path.basename(member.name)
            if not member.name:
                continue
        elif _escapes(member.name):
            raise FetchError(f"refusing to extract {member.name!r} outside {dest}")

        if member.issym() or member.islnk():
            # A hardlink's target is archive-root-relative; a symlink's is relative to itself.
            base = os.path.dirname(member.name) if member.issym() else ""
            if _escapes(os.path.join(base, member.linkname)):
                raise FetchError(f"refusing to extract {member.name!r} pointing at {member.linkname!r} outside {dest}")
        elif not (member.isfile() or member.isdir()):
            raise FetchError(f"refusing to extract {member.name!r}: not a regular file, directory, or link")

        if not _HAS_EXTRACTION_FILTER:
            member.mode &= 0o755
        members.append(member)

    if _HAS_EXTRACTION_FILTER:
        tar.extractall(dest, members=members, filter="data")
    else:
        tar.extractall(dest, members=members)  # noqa: S202


def fetch_and_extract_archive(
    url: str,
    sha256: str,
    archive_path: str,
    extract_dir: str,
    *,
    flatten: bool = False,
) -> None:
    """Extracts via a private tmp dir and an atomic replace, then deletes the archive."""
    os.makedirs(os.path.dirname(archive_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(extract_dir) or ".", exist_ok=True)

    download(url, archive_path)
    try:
        verify_sha256(archive_path, sha256)
    except FetchError:
        os.remove(archive_path)  # don't let a retry re-verify the same corrupt bytes
        raise

    tmp_dir = f"{extract_dir}.{uuid.uuid4().hex}.tmp"
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        with tarfile.open(archive_path) as tar:
            _extract(tar, tmp_dir, flatten=flatten)

        root = tmp_dir
        if not flatten:
            entries = os.listdir(tmp_dir)
            if len(entries) == 1 and os.path.isdir(os.path.join(tmp_dir, entries[0])):
                root = os.path.join(tmp_dir, entries[0])

        try:
            os.replace(root, extract_dir)
        except OSError as e:
            # A concurrent extractor that already won leaves its tree in place; anything else installed nothing.
            if not os.path.isdir(extract_dir):
                raise FetchError(f"failed to install {extract_dir}: {e}") from e
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # A concurrent extractor may have removed it already.
    with contextlib.suppress(FileNotFoundError):
        os.remove(archive_path)
