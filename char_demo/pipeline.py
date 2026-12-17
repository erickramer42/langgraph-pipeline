"""
The shared core graph. Same for every group; only the Group config passed in at run time differs.

data_input -> analysis -> interpretation -> validate -> human_review -> distribute
                 ^                              |
                 +----- need_more_data ---------+   (at most MAX_LOOPS drill-downs)
validate failing -> one retry of interpretation -> then human_review with the errors shown.
"""
from datetime import datetime
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, interrupt

import analysis as analysis_mod
import interpret as interpret_mod
import validator
from registry import HERE, load_group
from warehouse import Warehouse

MAX_LOOPS = 2      # need_more_data drill-downs per run
MAX_ATTEMPTS = 2   # interpretation attempts per pass: first try + one bounded retry


class CharState(TypedDict, total=False):
    group: str
    use_cache: bool
    extracts: dict             # base query name -> Parquet path (data itself stays out of state)
    drilldowns: list           # [{"template", "lot", "path"}] fetched on loops
    loops: int
    query_timings: list
    analysis: dict             # stats + flags from analysis.py
    interpretation: dict       # Interpretation.model_dump()
    attempts: int
    validation_errors: list
    validation_log: list       # every attempt's errors, for the 10-run count
    approved: bool
    reviewer_note: str
    report_path: str


# ---------- data_input (deterministic) ----------
def data_input(state: CharState) -> dict:
    group = load_group(state["group"])
    wh = Warehouse(group)
    use_cache = state.get("use_cache", True)
    update = {"attempts": 0, "validation_errors": []}
    if "extracts" not in state:
        update["extracts"] = wh.run_base(use_cache)
        update["loops"] = 0
    else:  # loop: fetch what the model asked for
        q = state["interpretation"]["requested_query"]
        path = wh.run_drilldown(q["template"], q["lot"], use_cache)
        update["drilldowns"] = state.get("drilldowns", []) + [{**q, "path": path}]
        update["loops"] = state.get("loops", 0) + 1
    update["query_timings"] = state.get("query_timings", []) + wh.last_timings
    return update


# ---------- analysis (deterministic) ----------
def analysis(state: CharState) -> dict:
    group = load_group(state["group"])
    return {"analysis": analysis_mod.analyze(group, state["extracts"], state.get("drilldowns", []))}


# ---------- interpretation (model) ----------
def interpretation(state: CharState) -> dict:
    group = load_group(state["group"])
    prompt = interpret_mod.build_prompt(
        group, state["analysis"], state.get("drilldowns", []),
        loops_left=MAX_LOOPS - state.get("loops", 0), feedback=state.get("validation_errors", []))
    result = interpret_mod.interpret(prompt)
    return {"interpretation": result.model_dump(), "attempts": state.get("attempts", 0) + 1}


# ---------- validate (deterministic) ----------
def validate(state: CharState) -> dict:
    group = load_group(state["group"])
    errors = validator.validate(state["interpretation"], state["analysis"], group, state.get("drilldowns", []))
    entry = {"loop": state.get("loops", 0), "attempt": state["attempts"], "errors": errors}
    return {"validation_errors": errors, "validation_log": state.get("validation_log", []) + [entry]}


def after_validate(state: CharState) -> str:
    if state["validation_errors"]:
        return "retry" if state["attempts"] < MAX_ATTEMPTS else "human"
    if state["interpretation"]["next_action"] == "need_more_data" and state.get("loops", 0) < MAX_LOOPS:
        return "more_data"
    return "human"  # distribute, or out of loops: a person decides either way. Never auto-approve.


# ---------- human_review (interrupt) ----------
def human_review(state: CharState) -> dict:
    interp = state["interpretation"]
    status = "validation_failed" if state.get("validation_errors") else "validated"
    if not state.get("validation_errors") and interp["next_action"] == "need_more_data":
        status = "validated_but_out_of_drilldowns"
    decision = interrupt({
        "question": "Distribute this finding? Reply 'approve' or 'reject' (optionally 'reject: reason').",
        "group": state["group"],
        "status": status,
        "unresolved_validation_errors": state.get("validation_errors", []),
        "flagged_shifts": state["analysis"]["flagged_shifts"],
        "drilldowns": [f"{d['template']}({d['lot']})" for d in state.get("drilldowns", [])],
        "interpretation": interp,
    })
    text = str(decision).strip()
    note = text.split(":", 1)[1].strip() if ":" in text else ""
    return {"approved": text.lower().startswith("approve"), "reviewer_note": note}


def after_human(state: CharState) -> str:
    return "distribute" if state.get("approved") else "stop"


# ---------- distribute (side effect, only after approval) ----------
def distribute(state: CharState) -> dict:
    a, interp = state["analysis"], state["interpretation"]
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    path = out / f"SYNTHETIC_{state['group']}_{datetime.now():%Y%m%d_%H%M%S}.md"
    lines = [f"# Characterization summary: {state['group']} (SYNTHETIC DATA)", "",
             interp["finding"], "", "## Evidence (computed stats)"]
    lines += [f"- `{e['stat']}` = {a['stats'][e['stat']] if e['stat'] in a['stats'] else e['value']}"
              for e in interp["evidence"]]
    lines += ["", "## Flagged by code"] + ([f"- {f['lot']} at {f['temp_c']}C: median Vmin shift {f['median_shift_mv']:+.1f} mV, "
                                                   f"Holm p = {f['p_holm']:.3g}" for f in a["flagged_shifts"]] or ["- none"])
    if state.get("validation_errors"):
        lines += ["", "> Distributed on human override. Model output failed validation:",
                  *[f"> - {e}" for e in state["validation_errors"]]]
    if state.get("reviewer_note"):
        lines += ["", f"Reviewer note: {state['reviewer_note']}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report_path": str(path)}


def build_graph(checkpointer=None):
    b = StateGraph(CharState)
    b.add_node("data_input", data_input)
    b.add_node("analysis", analysis)
    b.add_node("interpretation", interpretation, retry_policy=RetryPolicy(max_attempts=2))  # Ollama/JSON hiccups
    b.add_node("validate", validate)
    b.add_node("human_review", human_review)
    b.add_node("distribute", distribute)

    b.add_edge(START, "data_input")
    b.add_edge("data_input", "analysis")
    b.add_edge("analysis", "interpretation")
    b.add_edge("interpretation", "validate")
    b.add_conditional_edges("validate", after_validate,
                            {"retry": "interpretation", "more_data": "data_input", "human": "human_review"})
    b.add_conditional_edges("human_review", after_human, {"distribute": "distribute", "stop": END})
    b.add_edge("distribute", END)
    return b.compile(checkpointer=checkpointer)
