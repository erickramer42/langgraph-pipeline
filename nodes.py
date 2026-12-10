import json
import os
import re
from datetime import datetime
from pathlib import Path

from langchain_ollama import ChatOllama
from langgraph.types import interrupt

from diffcheck import line_for, locate_evidence, parse_diff
from state import PipelineState, Review

MAX_DIFF_CHARS = 30_000


NUM_CTX = int(os.getenv("NUM_CTX", "8192"))  # Ollama's default window is small; prompts here include the whole diff


# Thinking off by default: with it on, gemma4 returned empty replies on the critique prompt
# (see diag.py), and it is about 2x slower. Set THINK=true in .env to compare.
THINK = os.getenv("THINK", "false").lower() == "true"


def _llm(model_env: str):
    return ChatOllama(
        model=os.getenv(model_env, "gemma4:12b"), temperature=0, num_ctx=NUM_CTX, reasoning=THINK
    )


def _draft_llm():
    return _llm("DRAFT_MODEL")


def _critic_llm():
    return _llm("CRITIC_MODEL")


def _extract_json(text: str) -> str:
    """Pull the first {...} block out of a reply, tolerating ```json fences and chatter."""
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"no JSON object in model reply ({len(text)} chars): {text[:300]!r}")
    return m.group(0)


# ---------- Node 1: deterministic precheck (no model) ----------
def precheck(state: PipelineState) -> dict:
    diff = state.get("diff", "")
    errors = []
    if not diff.strip():
        errors.append("diff is empty")
    if len(diff) > MAX_DIFF_CHARS:
        errors.append(f"diff is {len(diff)} chars, limit is {MAX_DIFF_CHARS}")
    if "@@" not in diff:
        errors.append("input does not look like a unified diff (no @@ hunks)")
    files = re.findall(r"^\+\+\+ b/(.+)$", diff, flags=re.MULTILINE)
    if diff.strip() and not files:
        errors.append("no '+++ b/<file>' headers found")
    return {"files": files, "precheck_errors": errors, "attempts": 0}


# ---------- Node 2: model A drafts the review ----------
def draft(state: PipelineState) -> dict:
    feedback = ""
    if state.get("validation_errors"):
        feedback = (
            "\n\nYour previous review failed automated validation. Fix these problems:\n- "
            + "\n- ".join(state["validation_errors"])
        )
    prompt = (
        "You are reviewing a code change. List real bugs, risky changes and missing checks. "
        "For each one, name the file, quote the exact diff line that shows it, and explain why it matters. "
        "Do not invent code that is not in the diff."
        f"{feedback}\n\nDIFF:\n{state['diff']}"
    )
    msg = _draft_llm().invoke(prompt)
    return {"draft": msg.content, "attempts": state.get("attempts", 0) + 1}


# ---------- Node 3: model B critiques and returns structured output ----------
def critique(state: PipelineState) -> dict:
    prompt = (
        "You are a strict senior reviewer checking another reviewer's notes against the diff. "
        "Keep only findings the diff actually supports, drop anything speculative, "
        "add anything serious that was missed, and return structured findings. "
        "The evidence field must be copied exactly from the diff: one line, or a few lines separated by newlines. "
        "Do not worry about line numbers; they are computed automatically. "
        f"Valid file names: {state.get('files', [])}\n\n"
        f"REVIEWER NOTES:\n{state['draft']}\n\nDIFF:\n{state['diff']}"
    )
    out = _critic_llm().with_structured_output(Review, include_raw=True).invoke(prompt)
    review = out.get("parsed")
    if review is None:
        # Schema-constrained output failed (often an empty reply). Fall back to asking for plain JSON.
        raw = out.get("raw")
        print(f"[critique] structured output failed ({out.get('parsing_error')!r}); "
              f"raw reply was {len(getattr(raw, 'content', '') or '')} chars. Trying plain JSON.")
        schema = json.dumps(Review.model_json_schema())
        msg = _critic_llm().invoke(
            prompt + f"\n\nRespond with ONLY a JSON object matching this JSON schema, no other text:\n{schema}"
        )
        reply = msg.content
        if not reply:
            md = msg.response_metadata
            print(f"[critique] fallback also empty: done_reason={md.get('done_reason')} "
                  f"prompt_tokens={md.get('prompt_eval_count')} out_tokens={md.get('eval_count')}")
        review = Review.model_validate_json(_extract_json(reply))  # raises -> RetryPolicy retries the node
    return {"review": review.model_dump()}


# ---------- Node 4: deterministic validator (no model) ----------
def validate(state: PipelineState) -> dict:
    review = Review.model_validate(state["review"])
    diff_lines = parse_diff(state["diff"])
    files = set(state.get("files", []))
    errors, fixes = [], []
    for i, f in enumerate(review.findings, 1):
        if f.file not in files:
            errors.append(f"finding {i}: file '{f.file}' is not in the diff (valid: {sorted(files)})")
            continue
        matches, missing = locate_evidence(diff_lines, f.file, f.evidence)
        if missing or not matches:
            shown = missing[0] if missing else f.evidence
            errors.append(f"finding {i}: evidence line '{shown[:80]}' does not appear in {f.file}")
            continue
        # Line numbers come from the diff, not the model.
        line, side = line_for(matches)
        if f.line != line:
            fixes.append(f"finding {i}: model said line {f.line}, diff says {line} ({side} file)")
        f.line, f.line_side = line, side
    return {"review": review.model_dump(), "validation_errors": errors, "line_fixes": fixes}


# ---------- Node 5: human approval gate ----------
def human_review(state: PipelineState) -> dict:
    decision = interrupt(
        {
            "question": "Approve this review? Reply 'approve' or 'reject' (optionally 'reject: reason').",
            "attempts": state.get("attempts"),
            "unresolved_validation_errors": state.get("validation_errors", []),
            "line_numbers_corrected": state.get("line_fixes", []),
            "review": state["review"],
        }
    )
    text = str(decision).strip()
    approved = text.lower().startswith("approve")
    note = text.split(":", 1)[1].strip() if ":" in text else ""
    return {"approved": approved, "reviewer_note": note}


# ---------- Node 6: side effect, only reached after approval ----------
def finalize(state: PipelineState) -> dict:
    review = Review.model_validate(state["review"])
    Path("out").mkdir(exist_ok=True)
    path = Path("out") / f"review_{datetime.now():%Y%m%d_%H%M%S}.md"
    parts = [f"# Code review\n\n{review.summary}\n"]
    for f in review.findings:
        loc = f"{f.file}:{f.line}" if f.line else f.file
        if f.line_side == "old":
            loc += " (old file, removed line)"
        parts.append(f"- **{f.severity}** `{loc}`: {f.issue}\n  - evidence: `{f.evidence}`")
    if state.get("validation_errors"):
        parts.append("\n> Approved with unresolved validation errors:\n> " + "\n> ".join(state["validation_errors"]))
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return {"report_path": str(path)}
