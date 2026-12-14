"""The folders engine builds are downloaded into: `builds/<variant>/<component>/<release>`, one per pinned release.
`mship bootstrap` uses it to delete a component's earlier releases once the pinned one is in place."""

from __future__ import annotations

import os
import shutil
import sys


def remove_other_releases(release_dir: str) -> None:
    """Deletes every folder beside *release_dir*: earlier releases of the same component, which nothing runs once
    the pinned one is in place. One that can't be deleted is left behind, with a warning."""
    parent, keep = os.path.split(release_dir)
    try:
        names = os.listdir(parent)
    except OSError:
        return
    for name in sorted(names):
        path = os.path.join(parent, name)
        if name == keep or not os.path.isdir(path) or os.path.islink(path):
            continue
        print(f"mship: removing {path}, an earlier build", flush=True)
        try:
            shutil.rmtree(path)
        except OSError as e:
            print(f"warning: couldn't remove {path}: {e}", file=sys.stderr)
