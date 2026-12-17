"""
Usage (from the char_demo folder):
  python make_synthetic_data.py                    # once: build the SYNTHETIC warehouse
  python run.py --group cpu_npi                    # new run; pauses at the human gate
  python run.py --resume <thread_id> approve       # resume from a new process
  python run.py --resume <thread_id> "reject: need more lots"
  python run.py --graph                            # print the graph as Mermaid
  python run.py --group gpu --no-cache             # bypass the extract cache
"""
import argparse
import contextlib
import json
import logging
import os
import sqlite3
import uuid

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from pipeline import build_graph
from registry import HERE, group_names

load_dotenv(HERE.parent / ".env")  # Langfuse keys live in the repo's .env, same as the review pipeline
logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")


def tracing_enabled() -> bool:
    pk, sk = os.getenv("LANGFUSE_PUBLIC_KEY", ""), os.getenv("LANGFUSE_SECRET_KEY", "")
    return bool(pk and sk and not pk.endswith("...") and not sk.endswith("..."))


@contextlib.contextmanager
def trace_scope(name: str, thread_id: str, group: str, input_summary: dict):
    """One Langfuse trace per invocation; session_id = thread_id so a run and its resume group together."""
    if not tracing_enabled():
        print("(Langfuse keys not set, tracing off)")
        yield [], None
        return
    from langfuse import get_client, propagate_attributes
    from langfuse.langchain import CallbackHandler

    with get_client().start_as_current_observation(as_type="span", name=name, input=input_summary) as root:
        with propagate_attributes(trace_name=name, session_id=thread_id, environment="local",
                                  tags=["langgraph", "char-demo", f"group:{group}", "local-ollama"],
                                  metadata={"model": os.getenv("CHAR_MODEL", "gemma4:12b"), "think": "false"}):
            yield [CallbackHandler()], root


def flush_langfuse():
    try:
        from langfuse import get_client
        get_client().flush()
    except Exception:
        pass


def summary(result: dict) -> dict:
    """Small dict for the console and the root span, not the whole state."""
    if "__interrupt__" in result:
        return {"status": "paused_for_human", **result["__interrupt__"][0].value}
    return {"status": "distributed" if result.get("report_path") else "rejected",
            "report_path": result.get("report_path"), "note": result.get("reviewer_note")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=group_names(), default="cpu_npi")
    ap.add_argument("--resume", nargs=2, metavar=("THREAD_ID", "DECISION"))
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--graph", action="store_true")
    args = ap.parse_args()

    conn = sqlite3.connect(str(HERE / "checkpoints.sqlite"), check_same_thread=False)
    graph = build_graph(SqliteSaver(conn))
    if args.graph:
        print(graph.get_graph().draw_mermaid())
        return

    try:
        if args.resume:
            thread_id, decision = args.resume
            group = graph.get_state({"configurable": {"thread_id": thread_id}}).values.get("group", "?")
            run_input, name, info = Command(resume=decision), "char-resume", {"decision": decision}
        else:
            thread_id, group = uuid.uuid4().hex[:8], args.group
            run_input = {"group": group, "use_cache": not args.no_cache}
            name, info = "char-run", run_input
            print(f"thread_id = {thread_id}  group = {group}")
        with trace_scope(name, thread_id, group, info) as (callbacks, root):
            config = {"configurable": {"thread_id": thread_id}, "callbacks": callbacks}
            result = graph.invoke(run_input, config)
            out = summary(result)
            if root:
                root.update(output=out)
        print(json.dumps(out, indent=2))
        if out["status"] == "paused_for_human":
            print(f"\nResume with:  python run.py --resume {thread_id} approve")
    finally:
        flush_langfuse()


if __name__ == "__main__":
    main()
