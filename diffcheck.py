"""
Deterministic diff helpers for the validator. No model calls, no third-party imports,
so this file can be tested on its own (see test_diffcheck.py).
"""
import re
from dataclasses import dataclass
from typing import Optional

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
MIN_SUBSTRING = 8  # partial matches shorter than this are too likely to hit the wrong line


@dataclass
class DiffLine:
    file: str
    kind: str  # "+" added, "-" removed, " " context
    text: str  # content with the marker removed and whitespace stripped
    old_line: Optional[int]  # line number in the old file (None for added lines)
    new_line: Optional[int]  # line number in the new file (None for removed lines)


def parse_diff(diff: str) -> list[DiffLine]:
    """Walk a unified diff and number every content line from the @@ hunk headers."""
    out: list[DiffLine] = []
    cur_file = None
    old = new = 0
    in_hunk = False
    for raw in diff.splitlines():
        if raw.startswith("diff "):
            in_hunk = False
            continue
        if not in_hunk and raw.startswith(("--- ", "index ")):
            continue
        if not in_hunk and raw.startswith("+++ "):
            path = raw[4:].strip()
            cur_file = path[2:] if path.startswith("b/") else path
            continue
        m = HUNK_RE.match(raw)
        if m:
            old, new = int(m.group(1)), int(m.group(2))
            in_hunk = True
            continue
        if not in_hunk or cur_file is None or raw.startswith("\\"):  # "\ No newline at end of file"
            continue
        tag = raw[:1]
        text = raw[1:].strip()
        if tag == "+":
            out.append(DiffLine(cur_file, "+", text, None, new))
            new += 1
        elif tag == "-":
            out.append(DiffLine(cur_file, "-", text, old, None))
            old += 1
        elif tag == " " or raw == "":
            out.append(DiffLine(cur_file, " ", text, old, new))
            old += 1
            new += 1
        else:
            # Anything else ends the hunk (e.g. a new "--- a/..." header in a multi-file diff).
            in_hunk = False
            if raw.startswith("+++ "):
                path = raw[4:].strip()
                cur_file = path[2:] if path.startswith("b/") else path
    return out


def _normalize_evidence_line(line: str) -> str:
    s = line.strip()
    if s[:1] in ("+", "-") and len(s) > 1:
        s = s[1:].strip()
    return s


def locate_evidence(lines: list[DiffLine], file: str, evidence: str):
    """
    Match each non-blank line of the evidence against the diff lines of that file.
    Exact match first, then substring (for quotes trimmed by the model).
    Returns (matches, missing): matched DiffLines in order, and evidence lines not found.
    """
    in_file = [d for d in lines if d.file == file]
    matches, missing = [], []
    for raw in evidence.splitlines():
        ev = _normalize_evidence_line(raw)
        if not ev:
            continue
        hit = next((d for d in in_file if d.text == ev), None)
        if hit is None and len(ev) >= MIN_SUBSTRING:
            hit = next((d for d in in_file if ev in d.text), None)
        if hit is None:
            missing.append(ev)
        else:
            matches.append(hit)
    return matches, missing


def line_for(matches: list[DiffLine]):
    """
    Pick the line a finding should point at: the first added or context line (new-file
    numbering). If the evidence is only removed lines, use the old-file number.
    Returns (line, side) with side "new" or "old", or (None, None) if nothing matched.
    """
    for d in matches:
        if d.kind in ("+", " "):
            return d.new_line, "new"
    if matches:
        return matches[0].old_line, "old"
    return None, None
