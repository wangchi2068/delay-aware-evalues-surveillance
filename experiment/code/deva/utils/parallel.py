"""Resumable process-pool map with line-by-line JSONL persistence.

Each task is a dict with a unique ``key``.  Finished rows are appended to ``jsonl_path`` as soon as they
return; on restart, keys already present are skipped.  Workers run with one BLAS thread.
"""

from __future__ import annotations

import json
import os
from multiprocessing import get_context
from pathlib import Path

from .jsonio import clean


def _init_worker():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"


def read_jsonl(path) -> list:
    path = Path(path)
    rows = []
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # a torn last line from an interrupted run is ignored
    return rows


def run_tasks(fn, tasks: list, jsonl_path, workers: int = 8, log=print) -> list:
    path = Path(jsonl_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read_jsonl(path) if "key" in r}
    todo = [t for t in tasks if t["key"] not in done]
    log(f"[run_tasks] {len(tasks)} tasks, {len(done)} already done, {len(todo)} to run, workers={workers}")
    if todo:
        workers = max(1, min(workers, os.cpu_count() or 1, len(todo)))
        with open(path, "a", encoding="utf-8") as fh:
            if workers == 1:
                for k, t in enumerate(todo):
                    row = fn(t)
                    fh.write(json.dumps(clean(row)) + "\n")
                    fh.flush()
                    log(f"[run_tasks] {k + 1}/{len(todo)} {t['key']}")
            else:
                ctx = get_context("fork")
                with ctx.Pool(workers, initializer=_init_worker) as pool:
                    for k, row in enumerate(pool.imap_unordered(fn, todo)):
                        fh.write(json.dumps(clean(row)) + "\n")
                        fh.flush()
                        if (k + 1) % max(1, len(todo) // 20) == 0 or k + 1 == len(todo):
                            log(f"[run_tasks] {k + 1}/{len(todo)} done")
    keys = {t["key"] for t in tasks}
    return [r for r in read_jsonl(path) if r.get("key") in keys]
