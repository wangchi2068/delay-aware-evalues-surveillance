"""Provenance block written into every result JSON (no absolute paths).

Revision r3 (review item P2-5 / S-05): besides the short commit, every block records the full commit SHA,
``git describe --always --dirty``, whether the code tree was dirty when the result was produced (and which
tracked or untracked code files differed), a SHA-256 manifest of every script/config that can influence a
result, the full command line, and any seed-block description passed by the caller.  ``require_clean_tree``
lets a driver refuse to produce publishable results from an uncommitted tree.  The code identity (commit, dirty
state, script hashes) is snapshotted when the module is first imported, i.e. at process start.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from ..paths import REPO_ROOT

# Paths whose state determines a result.  Results, paper sources and logs are deliberately excluded:
# a run writes into experiment/results/ while it is running, which must not make the tree "dirty".
CODE_SCOPE = ("experiment/code", "experiment/config", "requirements.txt", "requirements-dev.txt", "pyproject.toml")


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=str(REPO_ROOT), capture_output=True, text=True,
                              check=False).stdout.strip()
    except Exception:
        return ""


def git_commit(full: bool = False) -> str:
    out = _git("rev-parse", "HEAD") if full else _git("rev-parse", "--short", "HEAD")
    return out or "unknown"


def git_dirty_paths(scope=CODE_SCOPE) -> list[str]:
    """Tracked-modified and untracked (non-ignored) files inside ``scope``; empty list = clean."""
    out = _git("status", "--porcelain", "--untracked-files=all", "--", *scope)
    paths = []
    for line in out.splitlines():
        p = line[3:].strip()
        if "__pycache__" in p or p.endswith(".pyc"):
            continue
        paths.append(p)
    return sorted(paths)


def git_dirty(scope=CODE_SCOPE) -> bool | None:
    if git_commit() == "unknown":
        return None
    return bool(git_dirty_paths(scope))


def script_manifest(scope=("experiment/code", "experiment/config")) -> dict:
    """SHA-256 of every .py/.json/.R file under ``scope`` (repository-relative keys, sorted)."""
    rec = {}
    for s in scope:
        base = REPO_ROOT / s
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix not in (".py", ".json", ".R"):
                continue
            rec[p.relative_to(REPO_ROOT).as_posix()] = sha256_file(p)
    return rec


def manifest_digest(man: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(man):
        h.update(f"{k}\t{man[k]}\n".encode())
    return h.hexdigest()


def full_command() -> str:
    """The command line actually executed, with the script path made repository-relative."""
    argv = list(sys.argv)
    if argv:
        try:
            argv[0] = Path(argv[0]).resolve().relative_to(REPO_ROOT).as_posix()
        except Exception:
            argv[0] = Path(argv[0]).name
    return " ".join(["python"] + argv)


def _snapshot() -> dict:
    man = script_manifest()
    return {"git_commit": git_commit(), "git_commit_full": git_commit(full=True),
            "git_describe": _git("describe", "--always", "--dirty") or "unknown",
            "git_dirty_paths": git_dirty_paths(), "script_sha256": man,
            "script_manifest_digest": manifest_digest(man),
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}


# Code identity is captured when the process starts (this module is imported by every driver before any
# work is done), not when the result is written: a long run must not pick up commits or edits made while
# it was running.  provenance() reports the start snapshot and flags any change by the time of writing.
START_SNAPSHOT = _snapshot()


def require_clean_tree(allow_dirty: bool = False) -> None:
    """Abort (SystemExit 2) when the code tree is dirty, unless ``allow_dirty``."""
    dirty = git_dirty_paths()
    if dirty and not allow_dirty:
        msg = "refusing to produce results from a dirty code tree (commit first or pass --allow-dirty):\n  " + \
              "\n  ".join(dirty)
        raise SystemExit(msg)


def provenance(command: str, inputs: list | None = None, extra: dict | None = None,
               scripts: bool = True) -> dict:
    import numpy, scipy, pandas
    st = START_SNAPSHOT
    rec = {
        "command": command,
        "argv_command": full_command(),
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "utc_process_start": st["utc"],
        "git_commit": st["git_commit"],
        "git_commit_full": st["git_commit_full"],
        "git_describe": st["git_describe"],
        "git_dirty": bool(st["git_dirty_paths"]) if st["git_commit"] != "unknown" else None,
        "git_dirty_paths": st["git_dirty_paths"],
        "git_dirty_scope": list(CODE_SCOPE),
        "python": sys.version.split()[0],
        "platform": platform.system(),
        "numpy": numpy.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__,
    }
    if scripts:
        rec["script_sha256"] = st["script_sha256"]
        rec["script_manifest_digest"] = st["script_manifest_digest"]
        now = manifest_digest(script_manifest())
        rec["code_changed_during_run"] = bool(now != st["script_manifest_digest"])
        rec["git_commit_at_write"] = git_commit()
    if inputs:
        rec["inputs"] = {str(Path(p).resolve().relative_to(REPO_ROOT)): sha256_file(p) for p in inputs}
    if extra:
        rec.update(extra)
    return rec
