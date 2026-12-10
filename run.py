"""
Usage:
  python run.py samples/off_by_one.diff              # new run; pauses at the human gate
  python run.py --resume <thread_id> approve         # resume a paused run (even from a new process)
  python run.py --resume <thread_id> "reject: too noisy"
  python run.py --graph                              # print the graph as Mermaid
"""
import argparse
import contextlib
import json
import os
import sqlite3
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from graph import build_graph

load_dotenv()


def tracing_enabled() -> bool:
    pk = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    sk = os.getenv("LANGFUSE_SECRET_KEY", "")
    return bool(pk and sk and not pk.endswith("...") and not sk.endswith("..."))


@contextlib.contextmanager
def trace_scope(name: str, thread_id: str, input_summary: dict):
    """
    One Langfuse trace per invocation. session_id = LangGraph thread_id, so the first run
    and its resume show up together under Sessions. Yields the callbacks list for the graph.
    """
    if not tracing_enabled():
        print("(Langfuse keys not set, tracing off)")
        yield [], None
        return

    from langfuse import get_client, propagate_attributes
    from langfuse.langchain import CallbackHandler

    langfuse = get_client()
    with langfuse.start_as_current_observation(as_type="span", name=name, input=input_summary) as root:
        with propagate_attributes(
            trace_name=name,
            session_id=thread_id,
            tags=["langgraph", "code-review", "local-ollama"],
            metadata={
                "draft_model": os.getenv("DRAFT_MODEL", "gemma4:12b"),
                "critic_model": os.getenv("CRITIC_MODEL", "gemma4:12b"),
                "think": os.getenv("THINK", "false"),
                "max_attempts": os.getenv("MAX_ATTEMPTS", "3"),
            },
            environment="local",
        ):
            # Handler created inside the scope so it attaches to the root span above.
            yield [CallbackHandler()], root


def flush_langfuse():
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception:
        pass


def show(result, thread_id):
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print("\n=== PAUSED FOR HUMAN REVIEW ===")
        print(json.dumps(payload, indent=2))
        print(f"\nResume with:  python run.py --resume {thread_id} approve")
        return True
    if result.get("precheck_errors"):
        print("Stopped at precheck:", result["precheck_errors"])
    elif result.get("report_path"):
        print("Report written:", result["report_path"])
    else:
        print("Run ended without a report (rejected).", result.get("reviewer_note", ""))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("diff_file", nargs="?")
    ap.add_argument("--resume", nargs=2, metavar=("THREAD_ID", "DECISION"))
    ap.add_argument("--graph", action="store_true")
    args = ap.parse_args()

    conn = sqlite3.connect("checkpoints.sqlite", check_same_thread=False)
    graph = build_graph(SqliteSaver(conn))

    if args.graph:
        print(graph.get_graph().draw_mermaid())
        return

    try:
        if args.resume:
            thread_id, decision = args.resume
            with trace_scope("review-resume", thread_id, {"decision": decision}) as (callbacks, root):
                config = {"configurable": {"thread_id": thread_id}, "callbacks": callbacks}
                result = graph.invoke(Command(resume=decision), config)
                if root:
                    root.update(output=_trace_output(result))
        else:
            if not args.diff_file:
                ap.error("give a diff file or --resume")
            thread_id = uuid.uuid4().hex[:8]
            diff = Path(args.diff_file).read_text(encoding="utf-8")
            print(f"thread_id = {thread_id}")
            with trace_scope("review-run", thread_id, {"diff_file": args.diff_file, "diff_chars": len(diff)}) as (callbacks, root):
                config = {"configurable": {"thread_id": thread_id}, "callbacks": callbacks}
                result = graph.invoke({"diff": diff}, config)
                if root:
                    root.update(output=_trace_output(result))
        show(result, thread_id)
    finally:
        flush_langfuse()


def _trace_output(result: dict) -> dict:
    """Small summary for the root span, not the whole state."""
    if "__interrupt__" in result:
        return {"status": "paused_for_human", "attempts": result.get("attempts"),
                "findings": len((result.get("review") or {}).get("findings", []))}
    if result.get("precheck_errors"):
        return {"status": "stopped_at_precheck", "errors": result["precheck_errors"]}
    return {"status": "approved" if result.get("report_path") else "rejected",
            "report_path": result.get("report_path"), "note": result.get("reviewer_note")}

if __name__ == "__main__":
    main()
