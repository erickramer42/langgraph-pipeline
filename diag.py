"""Quick check of what an Ollama model actually returns. Usage: python diag.py [model]"""
import os
import sys
import time

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()
model = sys.argv[1] if len(sys.argv) > 1 else os.getenv("CRITIC_MODEL", "gemma4:12b")
diff = open("samples/off_by_one.diff", encoding="utf-8").read()
plain = "Review this diff and list any bugs.\n\n" + diff
as_json = plain + '\n\nRespond with ONLY a JSON object like {"findings": [{"file": "...", "issue": "..."}], "summary": "..."}'

tests = [
    ("plain, default", plain, {}),
    ("plain, reasoning=False", plain, {"reasoning": False}),
    ("plain, reasoning=True", plain, {"reasoning": True}),
    ("json ask, reasoning=False", as_json, {"reasoning": False}),
]
print(f"model = {model}\n")
for label, prompt, kw in tests:
    t0 = time.time()
    try:
        m = ChatOllama(model=model, temperature=0, num_ctx=8192, **kw).invoke(prompt)
        rc = m.additional_kwargs.get("reasoning_content") or ""
        md = m.response_metadata
        print(f"[{label}] {time.time() - t0:.0f}s  content={len(m.content)} chars  "
              f"reasoning={len(rc)} chars  done_reason={md.get('done_reason')}  "
              f"prompt_tokens={md.get('prompt_eval_count')}  out_tokens={md.get('eval_count')}")
        print(f"    content head: {m.content[:120]!r}")
        if rc:
            print(f"    reasoning head: {rc[:120]!r}")
    except Exception as e:
        print(f"[{label}] ERROR: {type(e).__name__}: {e}")
    print()
