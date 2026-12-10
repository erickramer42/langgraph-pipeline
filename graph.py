import os

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from nodes import critique, draft, finalize, human_review, precheck, validate
from state import PipelineState


def after_precheck(state: PipelineState) -> str:
    return "stop" if state.get("precheck_errors") else "draft"


def after_validate(state: PipelineState) -> str:
    max_attempts = int(os.getenv("MAX_ATTEMPTS", "3"))
    if state.get("validation_errors") and state.get("attempts", 0) < max_attempts:
        return "retry"
    # Clean, or out of retries: either way a human decides. Unresolved errors are shown to them.
    return "human"


def after_human(state: PipelineState) -> str:
    return "finalize" if state.get("approved") else "stop"


def build_graph(checkpointer=None):
    b = StateGraph(PipelineState)
    model_retry = RetryPolicy(max_attempts=2)  # transient failures, e.g. bad JSON or Ollama hiccup

    b.add_node("precheck", precheck)
    b.add_node("draft", draft, retry_policy=model_retry)
    b.add_node("critique", critique, retry_policy=model_retry)
    b.add_node("validate", validate)
    b.add_node("human_review", human_review)
    b.add_node("finalize", finalize)

    b.add_edge(START, "precheck")
    b.add_conditional_edges("precheck", after_precheck, {"draft": "draft", "stop": END})
    b.add_edge("draft", "critique")
    b.add_edge("critique", "validate")
    b.add_conditional_edges("validate", after_validate, {"retry": "draft", "human": "human_review"})
    b.add_conditional_edges("human_review", after_human, {"finalize": "finalize", "stop": END})
    b.add_edge("finalize", END)

    return b.compile(checkpointer=checkpointer)
