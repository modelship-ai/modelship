"""What a loader environment installs: its pins less the ones the base environment already has.

A loader environment reads the base environment's packages through a .pth file, so it holds only its own. The pins
stay whole (`make pins` exports each environment's full list, from one lock); the difference is taken here.
"""

from __future__ import annotations

# The .pth file a loader environment reads the base environment's site-packages through.
BASE_PTH = "_mship_base.pth"


def requirement_blocks(text: str) -> list[list[str]]:
    """The requirements in a `uv export` file, each as its lines: the requirement, then its indented hashes and
    `# via` comments. Top-level comments and blank lines belong to none."""
    blocks: list[list[str]] = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if line[0].isspace() and blocks:
            blocks[-1].append(line)
        else:
            blocks.append([line])
    return blocks


def _requirement(block: list[str]) -> str:
    """A block's requirement line without its continuation: name, version and markers."""
    return block[0].rstrip(" \\")


def loader_requirements(base_pins: str, loader_pins: str) -> str:
    """The loader's requirements the base pins don't carry identically. A package both list at the same version and
    markers comes from the base environment; one that differs in either stays, and the loader's own copy wins."""
    base = {_requirement(block) for block in requirement_blocks(base_pins)}
    kept = [block for block in requirement_blocks(loader_pins) if _requirement(block) not in base]
    return "".join("\n".join(block) + "\n" for block in kept)


def base_pth(base_site_packages: str) -> str:
    """The .pth line that adds the base environment's site-packages after the loader's own, processing the .pth files
    found there as for any site directory."""
    return f"import site; site.addsitedir({base_site_packages!r})\n"
