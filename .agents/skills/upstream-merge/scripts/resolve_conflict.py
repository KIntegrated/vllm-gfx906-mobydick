"""Resolve conflict markers in one file while a merge is open.

Usage (from the repo root):

    # map every conflict in the file, ours/theirs first lines
    .venv/bin/python .agents/skills/upstream-merge/scripts/resolve_conflict.py map <path>

    # resolve the FIRST remaining conflict, after asserting its ours-side first
    # line is exactly <expect>
    .venv/bin/python .agents/skills/upstream-merge/scripts/resolve_conflict.py \
        first <path> '<expect>' <replacement-file>

    # resolve by index (1-based, over the conflicts still present)
    .venv/bin/python .agents/skills/upstream-merge/scripts/resolve_conflict.py \
        idx <path> <n> <replacement-file>

    # union a conflict's two sides verbatim (ours-then-theirs, or theirs-first)
    .venv/bin/python .agents/skills/upstream-merge/scripts/resolve_conflict.py \
        union <path> <n> [ot|to]

Importable: `map_hunks`, `first_ours`, `first_theirs`, `resolve_first`, `resolve`,
`union`, `restore` (`git checkout --merge -- <path>`).

The index trap this exists to prevent: `resolve` replaces the *n-th conflict that is
still present*, so after each call the next conflict is index 1 again. Resolving
1, 2, 3 in sequence therefore writes the second and third texts into the wrong
sites - and once the markers are gone the file still parses, so nothing complains.
Use `resolve_first` with the expected first line and it cannot happen.
"""

from __future__ import annotations

import subprocess
import sys

OURS = "<<<<<<<"
SEP = "======="
THEIRS = ">>>>>>>"


def _lines(path: str) -> list[str]:
    return open(path, errors="replace").read().split("\n")


def _hunks(lines: list[str]) -> list[tuple[int, int]]:
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith(OURS):
            j = i
            while not lines[j].startswith(THEIRS):
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def _sides(lines: list[str], i: int, j: int) -> tuple[list[str], list[str], int]:
    sep = next(k for k in range(i, j) if lines[k].startswith(SEP))
    return lines[i + 1 : sep], lines[sep + 1 : j], sep


def map_hunks(path: str) -> list[tuple[int, int, str, str]]:
    lines = _lines(path)
    out = []
    for i, j in _hunks(lines):
        ours, theirs, _ = _sides(lines, i, j)
        out.append((i + 1, j + 1, ours[0] if ours else "", theirs[0] if theirs else ""))
    return out


def _first(path: str, side: str) -> str:
    lines = _lines(path)
    hs = _hunks(lines)
    if not hs:
        return ""
    ours, theirs, _ = _sides(lines, *hs[0])
    part = ours if side == "ours" else theirs
    return part[0] if part else ""


def first_ours(path: str) -> str:
    return _first(path, "ours")


def first_theirs(path: str) -> str:
    return _first(path, "theirs")


def resolve(path: str, idx: int, text: str) -> None:
    lines = _lines(path)
    hs = _hunks(lines)
    assert 1 <= idx <= len(hs), f"{path}: hunk {idx} of {len(hs)}"
    i, j = hs[idx - 1]
    open(path, "w").write("\n".join(lines[:i] + text.split("\n") + lines[j + 1 :]))
    print(f"  resolved {path} hunk {idx}/{len(hs)}  ({len(hs) - 1} left)")


def resolve_first(path: str, expect: str | None, text: str) -> None:
    """Resolve conflict 1 after asserting its ours-side first line is `expect`."""
    got = first_ours(path)
    if expect is not None:
        assert got == expect, f"\n  {path}: expected {expect!r}\n  got      {got!r}"
    resolve(path, 1, text)


def union(path: str, idx: int, order: str = "ot") -> None:
    lines = _lines(path)
    hs = _hunks(lines)
    i, j = hs[idx - 1]
    ours, theirs, _ = _sides(lines, i, j)
    body = ours + theirs if order == "ot" else theirs + ours
    open(path, "w").write("\n".join(lines[:i] + body + lines[j + 1 :]))
    print(f"  unioned {path} hunk {idx}/{len(hs)}  ({len(hs) - 1} left)")


def restore(path: str) -> None:
    """Rebuild the conflicted file from the index stages (undoes a bad batch)."""
    subprocess.run(["git", "checkout", "--merge", "--", path], check=True)
    print(f"  restored {path} ({len(_hunks(_lines(path)))} conflicts)")


def take(path: str, side: str, expect: str | None = None) -> None:
    """Take one whole side of the FIRST conflict, after asserting its first line."""
    got = _first(path, side)
    if expect is not None:
        assert got == expect, f"\n  {path}: expected {expect!r}\n  got      {got!r}"
    lines = _lines(path)
    i, j = _hunks(lines)[0]
    ours, theirs, _ = _sides(lines, i, j)
    body = ours if side == "ours" else theirs
    open(path, "w").write("\n".join(lines[:i] + body + lines[j + 1 :]))
    print(f"  took {side} for {path} hunk 1")


def _main(argv: list[str]) -> int:
    cmd, path = argv[1], argv[2]
    if cmd == "map":
        for n, (i, j, o, t) in enumerate(map_hunks(path), 1):
            print(f"  h{n} @ {i}-{j}\n     O: {o[:72]}\n     T: {t[:72]}")
        return 0
    if cmd == "first":
        resolve_first(path, argv[3], open(argv[4]).read())
    elif cmd == "idx":
        resolve(path, int(argv[3]), open(argv[4]).read())
    elif cmd == "union":
        union(path, int(argv[3]), argv[4] if len(argv) > 4 else "ot")
    elif cmd in ("ours", "theirs"):
        take(path, cmd, argv[3] if len(argv) > 3 else None)
    elif cmd == "restore":
        restore(path)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
