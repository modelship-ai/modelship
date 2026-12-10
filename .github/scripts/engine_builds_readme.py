"""Sets one build's row in modelship-ai/engine-builds' README table, for the build workflows' publish jobs.

Usage: engine_builds_readme.py README KEY ROW

Each row ends in a `<!-- row:KEY -->` marker. The row with KEY's marker is replaced; a new KEY goes after the
table's last row.
"""

import sys


def set_row(text: str, key: str, row: str) -> str:
    marker = f"<!-- row:{key} -->"
    line = f"{row} {marker}"
    lines = text.splitlines()
    for i, existing in enumerate(lines):
        if existing.endswith(marker):
            lines[i] = line
            break
    else:
        rows = [i for i, existing in enumerate(lines) if "<!-- row:" in existing]
        if not rows:
            raise ValueError("the README has no build rows (lines ending in <!-- row:KEY -->)")
        lines.insert(rows[-1] + 1, line)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    path, key, row = sys.argv[1:]
    with open(path, encoding="utf-8") as f:
        text = f.read()
    with open(path, "w", encoding="utf-8") as f:
        f.write(set_row(text, key, row))
