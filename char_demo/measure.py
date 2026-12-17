"""
Records the two numbers for the README, into RESULTS.md:
  1. query time, uncached vs cached (median of TRIALS each, after one warm-up)
  2. how many model interpretations failed validation across 10 runs

Runs stop at the human gate (nothing is distributed). Usage: python measure.py
"""
import statistics
import time
import uuid
from datetime import datetime

from langgraph.checkpoint.memory import InMemorySaver

from pipeline import build_graph
from registry import HERE, load_group
from run import flush_langfuse, trace_scope
from warehouse import SIM_LATENCY_S, Warehouse

TRIALS = 5
RUN_PLAN = ["cpu_npi"] * 4 + ["gpu"] * 3 + ["server"] * 3  # 10 runs


def cache_timing(group_name: str) -> list[str]:
    group = load_group(group_name)
    wh = Warehouse(group)
    wh.run_base(use_cache=False)  # warm-up: first DuckDB open on Windows is slow and not representative
    times: dict[tuple, list] = {}
    for use_cache in (False, True):
        for _ in range(TRIALS):
            wh.last_timings = []
            wh.run_base(use_cache=use_cache)
            for t in wh.last_timings:
                times.setdefault((t["query"], t["cache"], t["rows"]), []).append(t["ms"])
    lines = [f"Group `{group_name}`, median of {TRIALS} runs each, simulated warehouse latency = {SIM_LATENCY_S}s.", "",
             "| query | rows returned | uncached ms | cached ms |", "|---|---|---|---|"]
    for q in group.base:
        miss = next(v for (n, c, _), v in times.items() if n == q and c == "miss")
        hit, rows = next((v, r) for (n, c, r), v in times.items() if n == q and c == "hit")
        lines.append(f"| {q} | {rows:,} | {statistics.median(miss):.1f} | {statistics.median(hit):.1f} |")
    return lines


def model_runs() -> list[str]:
    graph = build_graph(InMemorySaver())
    rows, total_attempts, total_failed, runs_failed = [], 0, 0, 0
    for i, g in enumerate(RUN_PLAN, 1):
        tid = f"measure-{uuid.uuid4().hex[:6]}"
        t0 = time.perf_counter()
        with trace_scope("char-measure", tid, g, {"group": g}) as (callbacks, _):
            graph.invoke({"group": g}, {"configurable": {"thread_id": tid}, "callbacks": callbacks})
        s = graph.get_state({"configurable": {"thread_id": tid}}).values
        log = s.get("validation_log", [])
        failed = [e for e in log if e["errors"]]
        total_attempts += len(log)
        total_failed += len(failed)
        runs_failed += bool(s.get("validation_errors"))
        first_err = failed[0]["errors"][0][:70] if failed else ""
        drills = ", ".join(f"{d['template']}({d['lot']})" for d in s.get("drilldowns", [])) or "-"
        rows.append(f"| {i} | {g} | {len(log)} | {len(failed)} | {'yes' if s.get('validation_errors') else 'no'} "
                    f"| {s['interpretation']['next_action']} | {drills} | {time.perf_counter() - t0:.0f} | {first_err} |")
        print(rows[-1], flush=True)
    return [f"{total_failed} of {total_attempts} model interpretations failed validation; "
            f"{runs_failed} of {len(RUN_PLAN)} runs reached the human gate with errors still unresolved "
            f"(after the one retry).", "",
            "| run | group | model calls | failed validation | unresolved at gate | final next_action | drill-downs | seconds | first error |",
            "|---|---|---|---|---|---|---|---|---|", *rows]


def main():
    out = [f"# Measured results (SYNTHETIC data), {datetime.now():%Y-%m-%d %H:%M}", "",
           "## 1. Extract cache: uncached vs cached", "", *cache_timing("cpu_npi"), "",
           "## 2. Model interpretations vs validator, 10 runs", "", *model_runs()]
    (HERE / "RESULTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    flush_langfuse()
    print("\n".join(out))


if __name__ == "__main__":
    main()
