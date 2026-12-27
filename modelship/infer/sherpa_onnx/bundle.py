"""Pins sherpa_onnx registry bundles as model sources."""

import os

from modelship.infer.sherpa_onnx.registry import REGISTRY, AsrEntry, SherpaOnnxRegistryEntry, registry_name
from modelship.utils import is_pathy
from modelship.utils.sources import ArchiveSource, LocalSource, check_archive_source, check_required


def bundle_source(model: str) -> LocalSource | ArchiveSource:
    """`model` is a registry name (fetched into the shared cache) or a local
    bundle directory whose basename is one, validated here."""
    entry = REGISTRY[registry_name(model)]
    required = bundle_paths(entry)
    if is_pathy(model):
        path = os.path.abspath(os.path.expanduser(model))
        check_required(path, required)
        return LocalSource(path, required)
    dest = os.path.join("sherpa_onnx", f"{model}-{entry.sha256[:8]}")
    return check_archive_source(entry.tarball_url, entry.sha256, dest, required)


def bundle_paths(entry: SherpaOnnxRegistryEntry | AsrEntry) -> tuple[str, ...]:
    """Every path the loader needs in the bundle, relative to its root."""
    if isinstance(entry, AsrEntry):
        return (*entry.files.values(), *entry.external_data)
    lexicon = (entry.chinese_lexicon,) if entry.chinese_lexicon else ()
    return (*entry.files.values(), *lexicon, *(f"{d}/" for d in entry.dirs.values()))
