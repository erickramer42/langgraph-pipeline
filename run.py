"""
Usage:
  python run.py samples/off_by_one.diff              # new run; pauses at the human gate
  python run.py --resume <thread_id> approve         # resume a paused run (even from a new process)
  python run.py --resume <thread_id> "reject: too noisy"
  python run.py --graph                              # print the graph as Mermaid
"""
import argparse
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


def langfuse_callbacks():
    pk = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    sk = os.getenv("LANGFUSE_SECRET_KEY", "")
    if not pk or not sk or pk.endswith("...") or sk.endswith("..."):
        print("(Langfuse keys not set, tracing off)")
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]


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

    callbacks = langfuse_callbacks()
    try:
        if args.resume:
            thread_id, decision = args.resume
            config = {"configurable": {"thread_id": thread_id}, "callbacks": callbacks}
            result = graph.invoke(Command(resume=decision), config)
        else:
            if not args.diff_file:
                ap.error("give a diff file or --resume")
            thread_id = uuid.uuid4().hex[:8]
            config = {"configurable": {"thread_id": thread_id}, "callbacks": callbacks}
            diff = Path(args.diff_file).read_text(encoding="utf-8")
            print(f"thread_id = {thread_id}")
            result = graph.invoke({"diff": diff}, config)
        show(result, thread_id)
    finally:
        flush_langfuse()


if __name__ == "__main__":
    main()
