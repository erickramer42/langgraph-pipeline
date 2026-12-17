"""
Validator (deterministic, no model). Returns a list of errors; empty means the model output passed.

1. Every evidence item names a real stat and its value matches within TOLERANCE.
2. Every number written in the finding text is a computed stat value (or a number that appears
   in a stat name, like a temperature or wafer number).
3. next_action is consistent with the stats:
   - flagged shifts exist -> the finding may not say "no issue", and evidence must cite every flagged lot;
   - nothing flagged -> need_more_data has nothing to drill into;
   - need_more_data -> requested_query must be a registered template, a known lot, and not already fetched.
"""
import re

from registry import Group

TOLERANCE = 0.5
NUM_RE = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
NO_ISSUE_RE = re.compile(
    r"\b(no (significant |notable |real )?(issue|issues|shift|shifts|concern|concerns|difference|differences))\b"
    r"|\ball lots (are |look |appear )?(normal|consistent|clean|within)", re.IGNORECASE)


def _numbers(text: str) -> list[float]:
    # Drop lot/die ids like LOT_D-W03-D0012 and stat names before pulling numbers out of prose.
    text = re.sub(r"\b[A-Z_]+(?:[-.@][A-Za-z0-9_\-]+)+", " ", text)
    return [float(x) for x in NUM_RE.findall(text)]


def _close(x: float, allowed: list[float]) -> bool:
    return any(abs(x - a) <= TOLERANCE for a in allowed)


def validate(interp: dict, analysis: dict, group: Group, done: list[dict]) -> list[str]:
    stats = analysis["stats"]
    errors = []

    # 1. Evidence: name exists, value matches.
    if not interp.get("evidence"):
        errors.append("evidence is empty; cite the stats that support the finding")
    for i, ev in enumerate(interp.get("evidence", []), 1):
        name, val = ev["stat"], ev["value"]
        if name not in stats:
            errors.append(f"evidence {i}: stat '{name}' does not exist")
        elif abs(val - stats[name]) > TOLERANCE:
            errors.append(f"evidence {i}: {name} = {val}, but the computed value is {stats[name]}")

    # 2. No invented numbers in the prose.
    allowed = list(stats.values()) + [float(x) for name in stats for x in re.findall(r"-?\d+", name)]
    for x in _numbers(interp.get("finding", "")):
        if not _close(x, allowed):
            errors.append(f"finding mentions {x:g}, which is not a computed stat")

    # 3. next_action consistency.
    flagged = analysis["flagged_shifts"]
    action = interp.get("next_action")
    if flagged:
        if NO_ISSUE_RE.search(interp.get("finding", "")):
            errors.append("finding says there is no issue, but code flagged significant shifts: "
                          + ", ".join(f"{f['lot']}@{f['temp_c']}C" for f in flagged))
        cited = {ev["stat"].split("@")[0] for ev in interp.get("evidence", [])}
        for lot in sorted({f["lot"] for f in flagged} - cited):
            errors.append(f"flagged lot {lot} is not cited in evidence")
    elif action == "need_more_data" and not analysis["outliers_flagged"]:
        errors.append("need_more_data, but nothing was flagged, so there is nothing to drill into")

    if action == "need_more_data":
        q = interp.get("requested_query")
        if not q:
            errors.append("need_more_data requires requested_query")
        else:
            if q["template"] not in group.drilldown:
                errors.append(f"requested template '{q['template']}' is not registered "
                              f"(valid: {sorted(group.drilldown)})")
            if q["lot"] not in analysis["lots"]:
                errors.append(f"requested lot '{q['lot']}' does not exist (valid: {analysis['lots']})")
            if any(d["template"] == q["template"] and d["lot"] == q["lot"] for d in done):
                errors.append(f"{q['template']}({q['lot']}) was already fetched; its stats are in STATS")
    return errors
