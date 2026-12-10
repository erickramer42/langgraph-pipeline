"""Run with: python test_diffcheck.py  (no pytest needed)"""
from pathlib import Path

from diffcheck import line_for, locate_evidence, parse_diff

DIFF = Path("samples/off_by_one.diff").read_text(encoding="utf-8")
F = "src/ring_buffer.cpp"
lines = parse_diff(DIFF)


def check(evidence, want_line, want_side, want_missing=0):
    m, missing = locate_evidence(lines, F, evidence)
    got = line_for(m)
    assert got == (want_line, want_side) and len(missing) == want_missing, (evidence, got, missing)
    print(f"ok  {evidence!r:60} -> {got}")


# Evidence from the two real critique attempts (Dec 10 run)
check("    m_head = m_head + 1;", 18, "new")
check("if (m_head == m_capacity + 1)", 19, "new")
check("    if (m_count > m_capacity)", 15, "new")
check("// caller is expected to check empty() first", 27, "new")
check("m_data[m_head] = sample;", 17, "new")
check("-    if (m_count == m_capacity)\n+    if (m_count > m_capacity)", 15, "new")  # multi-line
check("-    if (m_count == m_capacity)", 15, "old")  # removed line only -> old-file number
check("-    m_head = (m_head + 1) % m_capacity;", 18, "old")
check("this line is not in the diff", None, None, want_missing=1)
check("m_head = m_head + 1;\nnot in diff at all", 18, "new", want_missing=1)
print("all passed")
