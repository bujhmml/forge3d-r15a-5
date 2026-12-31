from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field

from . import patch
from .codefix import _partners
from .powfix import _tokens

_NEAR = 6
_AGREE = 3
_ENDPOINT = r"(\d{1,6})[ \t]*([a-z]{2})?"
_HEAD = re.compile(r"^[ \t]*#(EDIT|ADD)\b[ \t]*(?:LINES?[ \t]+|AFTER[ \t]+)*" + _ENDPOINT
                   + r"(?:[ \t]*(?:-|–|—|\.\.+|to)[ \t]*" + _ENDPOINT + r")?[ \t]*[:|]?[ \t]*$", re.I)
_END = re.compile(r"^[ \t]*#END\b[ \t]*(?:EDIT|ADD)?[ \t]*$", re.I)
_FENCE = re.compile(r"^[ \t]*```\w*[ \t]*$")
_LABEL = re.compile(r"^[ \t]*(\d{1,6})([a-z]{2})\|")
_AT_LINE = re.compile(r"\bline (\d+)|\((\d+)(?=:\d+\))")
_PLAIN = re.compile(r"^[ \t]*(\d{1,6})\|(?!\|)")


@dataclass
class Edit:
    first: int
    first_code: str
    last: int
    last_code: str
    add: bool
    lines: list[str]


def codes(lines: list[str]) -> list[str]:
    out, before = [], ""
    for line in lines:
        text = line.strip()
        number = zlib.crc32(f"{before}\n{text}".encode("utf-8", "replace")) % 676
        out.append(chr(97 + number // 26) + chr(97 + number % 26))
        before = text
    return out


def numbered(source: str) -> str:
    lines = source.split("\n")
    return "\n".join(f"{i}{code}|{line}" for i, (code, line) in enumerate(zip(codes(lines), lines, strict=True), 1))


def unlabelled(lines: list[str]) -> list[str]:
    out = [_LABEL.sub("", line, count=1) for line in lines]
    filled = [line for line in out if line.strip()]
    if filled and sum(bool(_PLAIN.match(line)) for line in filled) * 3 >= len(filled) * 2:
        out = [_PLAIN.sub("", line, count=1) for line in out]
    return out


def edits(reply: str) -> tuple[list[Edit], int]:
    found: list[Edit] = []
    current: Edit | None = None
    for line in (reply or "").replace("\r\n", "\n").split("\n"):
        head = _HEAD.match(line)
        if head or _END.match(line):
            if current is not None:
                found.append(current)
                current = None
            if head:
                kind, first, first_code, last, last_code = head.groups()
                code = (first_code or "").lower()
                current = Edit(int(first), code, int(last or first), (last_code or "").lower() if last else code,
                               kind.upper() == "ADD", [])
        elif current is not None:
            current.lines.append(line)
    for edit in found:
        body = edit.lines
        while body and _FENCE.match(body[0]):
            body = body[1:]
        while body and _FENCE.match(body[-1]):
            body = body[:-1]
        edit.lines = unlabelled(body)
    return found, int(current is not None)


@dataclass
class LineResult(patch.PatchResult):
    blocks: int = 0
    moved: list[tuple[int, int, int]] = field(default_factory=list)


def _ends(edit: Edit, shift: int = 0) -> set[tuple[int, str]]:
    return {(number + shift, code) for number, code in ((edit.first, edit.first_code), (edit.last, edit.last_code)) if code}


def _fits(edit: Edit, shift: int, known: list[str]) -> int:
    if not 1 <= edit.first + shift <= edit.last + shift <= len(known):
        return 0
    ends = _ends(edit, shift)
    return len(ends) if all(known[number - 1] == code for number, code in ends) else 0


def _shifts(found: list[Edit], known: list[str]) -> list[int | None]:
    exact = [bool(_fits(edit, 0, known)) for edit in found]
    bare = [not edit.first_code and not edit.last_code for edit in found]
    off = [k for k in range(len(found)) if not exact[k] and not bare[k]]
    base: list[int | None] = [0 if stays else None for stays in exact]
    if not off:
        return base
    ways: list[tuple[int, list[int | None]]] = []
    for shift in (d for d in range(-_NEAR, _NEAR + 1) if d):
        agreed = {k: _fits(found[k], shift, known) for k in off}
        ways.append((sum(agreed.values()), [shift if agreed.get(k) else base[k] for k in range(len(found))]))
    agreed_codes, way, done = 0, list(base), []
    for k, edit in enumerate(found):
        if k in off:
            for shift in {-sum(grown for _, grown in done[:n]) for n in range(1, len(done) + 1)}:
                fits = _fits(edit, shift, known) if shift else 0
                if fits and shift == -sum(grown for stop, grown in done if stop < edit.first + shift):
                    agreed_codes, way[k] = agreed_codes + fits, shift
                    break
        if way[k] is not None:
            replaced = 0 if edit.add else edit.last - edit.first + 1
            done.append((edit.last + way[k], len(edit.lines) - replaced))
            done.sort()
    ways.append((agreed_codes, way))
    most = max(count for count, _ in ways)
    best = [way for count, way in ways if count == most]
    enough = most >= _AGREE and 2 * most >= sum(len(_ends(found[k])) for k in off)
    return best[0] if enough and all(way == best[0] for way in best) else base


def _balanced(source: str) -> bool:
    tokens = _tokens(source)
    return tokens is not None and _partners(source, tokens) is not None


def _build(lines: list[str], placed: list[tuple[int, int, list[str]]]) -> str:
    out, position = [], 0
    for start, stop, new in sorted(placed, key=lambda change: (change[0], change[1])):
        out += lines[position:start] + new
        position = stop
    return "\n".join(out + lines[position:])


def _echoes(lines: list[str], change: tuple[int, int, list[str]]) -> list[list[str]]:
    start, stop, new = change
    out = []
    if new and stop < len(lines) and new[-1].strip() and new[-1].strip() == lines[stop].strip():
        out.append(new[:-1])
    if new and start > 0 and new[0].strip() and new[0].strip() == lines[start - 1].strip():
        out.append(new[1:])
    return out


def _without_echoes(lines: list[str], placed: list[tuple[int, int, list[str]]]) -> str:
    code = _build(lines, placed)
    if _balanced(code) or not _balanced("\n".join(lines)):
        return code
    for k, change in enumerate(placed):
        for shorter in _echoes(lines, change):
            trial = _build(lines, [*placed[:k], (change[0], change[1], shorter), *placed[k + 1:]])
            if _balanced(trial):
                return trial
    return code


def placed(source: str, reply: str) -> list[tuple[int, int, list[str]]]:
    lines, out = source.split("\n"), []
    found, _ = edits(reply)
    for edit, shift in zip(found, _shifts(found, codes(lines)), strict=True):
        if shift is None or (edit.add and not edit.lines):
            continue
        first, last = edit.first + shift, edit.last + shift
        start, stop = (last, last) if edit.add else (first - 1, last)
        if not any(start < b and a < stop for a, b, _ in out):
            out.append((start, stop, edit.lines))
    return sorted(out, key=lambda change: (change[0], change[1]))


def without_one(changes: list[tuple[int, int, list[str]]], errors: str) -> list[list[tuple[int, int, list[str]]]]:
    lines, grown, blamed, others = {int(one or other) for one, other in _AT_LINE.findall(errors)}, 0, [], []
    for change in changes:
        start, stop, new = change
        rest = [one for one in changes if one is not change]
        (blamed if any(start + grown < line <= start + grown + len(new) for line in lines) else others).append(rest)
        grown += len(new) - (stop - start)
    return [*blamed, *sorted(others, key=lambda rest: -sum(len(one[2]) for one in changes) + sum(len(one[2]) for one in rest))]


def built(source: str, changes: list[tuple[int, int, list[str]]]) -> str:
    return _without_echoes(source.split("\n"), changes)


def apply(source: str, reply: str, extract_full) -> patch.PatchResult:
    found, left_open = edits(reply)
    if not found:
        text = "\n".join(unlabelled((reply or "").split("\n")))
        result = patch.apply(source, text, extract_full)
        if left_open and result.code is None:
            result.skipped.append("unfinished block")
        return result
    lines = source.split("\n")
    known = codes(lines)
    result = LineResult(code=None, skipped=["unfinished block"] * left_open, blocks=len(found) + left_open)
    placed: list[tuple[int, int, list[str]]] = []
    for edit, shift in zip(found, _shifts(found, known), strict=True):
        if shift is None:
            result.skipped.append(f"lines {edit.first}-{edit.last} not found")
            continue
        first, last = edit.first + shift, edit.last + shift
        start, stop = (last, last) if edit.add else (first - 1, last)
        if edit.add and not edit.lines:
            result.skipped.append("nothing to add")
            continue
        if any(start < b and a < stop for a, b, _ in placed):
            result.skipped.append(f"lines {edit.first}-{edit.last} already changed")
            continue
        if shift:
            result.moved.append((edit.first, edit.last, shift))
        placed.append((start, stop, edit.lines))
        result.applied += 1
    if result.applied:
        result.code = _without_echoes(lines, placed)
    return result
