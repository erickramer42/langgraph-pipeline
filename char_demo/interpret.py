"""
Interpretation step: the only model call. Local Ollama gemma4:12b, thinking off.
The model gets the computed stats (never raw rows) and returns a structured Interpretation.
"""
import json
import os
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field

from registry import Group

MODEL = os.getenv("CHAR_MODEL", "gemma4:12b")


class Evidence(BaseModel):
    stat: str = Field(description="A stat name copied exactly from the STATS table, e.g. 'LOT_X@25C.median_shift_mv'")
    value: float = Field(description="That stat's value, copied from the STATS table")


class RequestedQuery(BaseModel):
    template: str = Field(description="One of the drill-down template names listed in the prompt")
    lot: str = Field(description="The lot id to drill into")


class Interpretation(BaseModel):
    finding: str = Field(description="Two or three sentences for an engineer. Only use numbers that are in STATS.")
    evidence: list[Evidence] = Field(description="The stats that support the finding")
    next_action: Literal["need_more_data", "distribute"]
    requested_query: Optional[RequestedQuery] = Field(
        default=None, description="Required when next_action is need_more_data, otherwise null")


def build_prompt(group: Group, analysis: dict, done: list[dict], loops_left: int, feedback: list[str]) -> str:
    drill = "\n".join(f"- {n}: {d['description']}" for n, d in group.drilldown.items())
    done_s = ", ".join(f"{d['template']}({d['lot']})" for d in done) or "none"
    fb = ""
    if feedback:
        fb = "\n\nYour previous answer failed automated validation. Fix these problems:\n- " + "\n- ".join(feedback)
    return f"""You are a silicon characterization engineer reviewing new-product test data for {group.product} (synthetic).
All statistics were computed in code. Interpret them; do not compute new numbers.

Rules:
- Every number you write (in finding or evidence) must be copied from STATS. Do not round, average or derive numbers.
- Cite stats by their exact name. Cite at least one stat for every flagged lot.
- Reference lots: {', '.join(group.reference_lots)}. A shift is significant when mwu_p_holm < {group.alpha}
  and |median_shift_mv| >= {group.shift_threshold_mv}. More than {group.max_outlier_dies} outlier dies is a finding.
- next_action "need_more_data" if a drill-down would change what engineers do next (for example: is a shift
  lot-wide or one wafer? did Fmax move too?). Otherwise "distribute". Drill-downs left: {loops_left}.
- Drill-down templates (requested_query.template), each takes one lot:
{drill}
- Drill-downs already fetched (their stats are in STATS, do not request them again): {done_s}
- evidence[].stat must be a key from the STATS table below. The CONTEXT lines are not stats; never cite them.
  If nothing is flagged, cite the median_shift_mv and mwu_p_holm stats that show the lots are within limits.

CONTEXT (not stats):
- significant shifts flagged by code: {json.dumps(analysis['flagged_shifts'])}
- outlier dies over limit: {analysis['outliers_flagged']}

STATS:
{json.dumps(analysis['stats'], indent=0)}{fb}"""


def _extract_json(text: str) -> str:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"no JSON object in model reply: {text[:300]!r}")
    return m.group(0)


def interpret(prompt: str) -> Interpretation:
    from langchain_ollama import ChatOllama

    llm = ChatOllama(model=MODEL, temperature=float(os.getenv("CHAR_TEMPERATURE", "0")),
                     num_ctx=int(os.getenv("NUM_CTX", "16384")), reasoning=False)
    out = llm.with_structured_output(Interpretation, include_raw=True).invoke(prompt)
    if out.get("parsed") is not None:
        return out["parsed"]
    # Same fallback as the review pipeline: ask for plain JSON if schema-constrained output came back empty.
    schema = json.dumps(Interpretation.model_json_schema())
    msg = llm.invoke(prompt + f"\n\nRespond with ONLY a JSON object matching this schema:\n{schema}")
    return Interpretation.model_validate_json(_extract_json(msg.content))
