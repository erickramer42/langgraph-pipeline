from typing import Literal, Optional, TypedDict

from pydantic import BaseModel, Field


class Finding(BaseModel):
    file: str = Field(description="Path of the changed file, exactly as it appears after '+++ b/' in the diff")
    line: Optional[int] = Field(default=None, description="Optional. The pipeline recomputes it from the diff.")
    line_side: Optional[Literal["new", "old"]] = Field(
        default=None, description="Leave empty. Set by the validator: 'old' when the evidence is only removed lines."
    )
    severity: Literal["high", "medium", "low"]
    issue: str = Field(description="One or two sentences describing the problem")
    evidence: str = Field(
        description="One or more lines copied exactly from the diff that show the problem, newline-separated"
    )


class Review(BaseModel):
    findings: list[Finding]
    summary: str


class PipelineState(TypedDict, total=False):
    # input
    diff: str
    # filled by precheck
    files: list[str]
    precheck_errors: list[str]
    # model outputs
    draft: str
    review: dict  # Review.model_dump(), kept as a dict so the checkpointer can store it
    # deterministic validation
    validation_errors: list[str]
    line_fixes: list[str]  # model line numbers the validator corrected, kept for tracing
    attempts: int
    # human gate
    approved: bool
    reviewer_note: str
    # output
    report_path: str
