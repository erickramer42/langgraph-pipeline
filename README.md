# langgraph-pipeline

Two small LangGraph pipelines that share one design: **a local model does the judgment, plain code does everything
that can be checked, and a person approves before anything is written out.** Everything runs locally against Ollama;
Langfuse tracing is optional.

| folder | what it is |
|---|---|
| repo root | **Code-review pipeline.** Takes a unified diff, has a model draft and critique a review, checks it against the diff, pauses for approval, writes a Markdown report. |
| [`char_demo/`](char_demo/README.md) | **NPI characterization demo (SYNTHETIC data).** Queries a DuckDB stand-in for a test-data warehouse, computes stats in scipy, has the model interpret them, validates the interpretation, pauses for approval, writes a summary. Has its own README, tests and recorded results. |

## Shared ideas

- **Deterministic checks around one model step.** Input checks before the model runs, a validator after it. Neither uses a model.
- **The model's claims are verified, not trusted.** In the review pipeline, every quoted evidence line must exist in the diff,
  and line numbers are recomputed from hunk headers. In char_demo, every number must match a stat computed in code.
- **Bounded self-correction.** Validation errors go back into the prompt for a retry, up to a fixed limit. After that the
  errors are shown to the human, not hidden.
- **Human gate.** The side-effect node (`finalize` / `distribute`) sits behind `interrupt()`. Nothing is auto-approved.
- **Resumable.** State is checkpointed to `checkpoints.sqlite` with `SqliteSaver`, so the approval can come from a new process.
- **Tracing.** One Langfuse trace per invocation, `session_id = thread_id`, so a run and its resume group together.
- **Transient model failures** (bad JSON, Ollama hiccups) are handled by LangGraph `RetryPolicy`, separate from validation retries.

## Setup

Windows / PowerShell, from the repo root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r char_demo\requirements.txt   # only for char_demo
ollama pull gemma4:12b
copy .env.example .env                      # Langfuse keys optional
```

Keep `THINK=false`: with thinking on, gemma4:12b sometimes returns empty structured replies (`diag.py` reproduces this)
and is about twice as slow. The first call to the model after a cold start is slow; do a warm-up run before demoing.

## Code-review pipeline (repo root)

```
START → precheck ──(bad input)──────────────────────────────→ END
           │
           v
         draft → critique → validate ──(errors, attempts < MAX_ATTEMPTS)──→ draft
         (model)  (model)    (code)
                               │ clean, or out of attempts
                               v
                         human_review (interrupt) ──reject──→ END
                               │ approve
                               v
                           finalize → out/review_<timestamp>.md
```

```powershell
python run.py samples/off_by_one.diff          # runs until the human gate, prints thread_id
python run.py --resume <thread_id> approve     # or "reject: reason"
python run.py samples/bad_input.txt            # stops at precheck, no model call
python run.py --graph                          # Mermaid of the graph
python test_diffcheck.py                       # diff parsing, no model (plain script, not pytest)
```

| file | role |
|---|---|
| `state.py` | `PipelineState` (graph state) and the Pydantic `Review` / `Finding` schema the critic must return |
| `nodes.py` | the six nodes. `precheck`, `validate`, `finalize` are plain code; `draft` and `critique` call Ollama |
| `diffcheck.py` | parses a unified diff and numbers every line from the `@@` headers; finds evidence lines (exact, then substring ≥ 8 chars) |
| `graph.py` | nodes, edges, retry policies |
| `run.py` | CLI, SqliteSaver, resume, Langfuse root span |
| `diag.py` | one-off probe of what the model returns with thinking on/off |
| `samples/` | a diff with an off-by-one bug, and a non-diff input for the precheck |

Config (`.env`): `DRAFT_MODEL`, `CRITIC_MODEL` (both default `gemma4:12b`), `MAX_ATTEMPTS` (3), `NUM_CTX` (8192), `THINK`.

Notes:
- `draft` writes free text; `critique` turns it into structured findings. If schema-constrained output comes back empty,
  `critique` falls back to asking for plain JSON and parses that.
- The validator rejects findings whose file isn't in the diff or whose evidence doesn't appear in that file. It never
  rejects for a wrong line number; it corrects it and records the correction for the reviewer.
- Diffs over 30,000 characters are refused at precheck.

## char_demo

See [`char_demo/README.md`](char_demo/README.md) for the graph, file guide, talking points and known limits, and
[`char_demo/RESULTS.md`](char_demo/RESULTS.md) for measured cache timings and validator pass rates. Short version:

```powershell
cd char_demo
python make_synthetic_data.py                # build the SYNTHETIC warehouse
pytest                                       # 33 tests, no model
python run.py --group cpu_npi                # pauses at the human gate
python run.py --resume <thread_id> approve
```

It adds two things the review pipeline doesn't have: a **loop back for more data** (the model may request one of a
group's registered drill-down queries, at most twice per run; it never writes SQL), and a **group registry**
(`groups.yaml`) so one unchanged graph serves several teams, each locked to its own table.

## Generated files (gitignored)

`checkpoints.sqlite` (both pipelines keep their own), `out/` (reports), `char_demo/data/` and `char_demo/cache/`
(regenerable with `make_synthetic_data.py`), `.env`.
