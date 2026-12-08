#!/usr/bin/env python
"""Manuscript cross-reference QA (revision r3; review items P3-8, S-01, S-02).

Checks, from the repository root:
  1. every table listed in paper/tables/manifest.json is \\input somewhere in paper/main.tex or paper/sections/;
  2. every \\label{tab:...} / \\label{fig:...} defined in the manuscript or in an \\input table is \\ref'd;
  3. no unescaped percent sign directly after a digit in paper/sections/*.tex (a bare % starts a LaTeX comment and
     silently drops the rest of the line from the PDF);
  4. no Markdown back-ticks in paper/sections/*.tex.

  python experiment/code/check_paper_refs.py            # report, exit 0
  python experiment/code/check_paper_refs.py --strict   # exit 1 if any check fails
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"


def _strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())


def run() -> dict:
    srcs = [PAPER / "main.tex"] + sorted((PAPER / "sections").glob("*.tex"))
    raw = {p: p.read_text(encoding="utf-8") for p in srcs if p.exists()}
    body = {p: _strip_comments(t) for p, t in raw.items()}
    inputs = set()
    for t in body.values():
        for m in re.finditer(r"\\input\{([^}]+)\}", t):
            inputs.add(Path(m.group(1)).name.replace(".tex", ""))
    man = json.loads((PAPER / "tables" / "manifest.json").read_text(encoding="utf-8"))
    orphan_tables = [e["path"] for e in man["tables"] if Path(e["path"]).stem not in inputs]

    texts = dict(body)
    for stem in inputs:
        p = PAPER / "tables" / f"{stem}.tex"
        if p.exists():
            texts[p] = _strip_comments(p.read_text(encoding="utf-8"))
    labels, refs = {}, set()
    for p, t in texts.items():
        for m in re.finditer(r"\\label\{((?:tab|fig):[^}]+)\}", t):
            labels[m.group(1)] = p.relative_to(ROOT).as_posix()
        for m in re.finditer(r"\\(?:ref|autoref|cref|Cref|pageref)\{([^}]+)\}", t):
            refs.update(x.strip() for x in m.group(1).split(","))
    unref = sorted(k for k in labels if k not in refs)

    bad_pct, ticks = [], []
    for p, t in raw.items():
        if p.parent.name != "sections":
            continue
        for i, ln in enumerate(t.splitlines(), 1):
            if re.search(r"(?<!\\)(?<=[0-9])%", ln):
                bad_pct.append(f"{p.relative_to(ROOT).as_posix()}:{i}")
            if "`" in ln:
                ticks.append(f"{p.relative_to(ROOT).as_posix()}:{i}")
    return {"orphan_tables": orphan_tables, "unreferenced_labels": {k: labels[k] for k in unref},
            "unescaped_percent_after_digit": bad_pct, "markdown_backticks": ticks}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res = run()
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        for k, v in res.items():
            print(f"{k}: {len(v)}")
            for x in (v.items() if isinstance(v, dict) else v):
                print("   ", x if not isinstance(x, tuple) else f"{x[0]}  ({x[1]})")
    failed = any(len(v) for v in res.values())
    return 1 if (failed and a.strict) else 0


if __name__ == "__main__":
    sys.exit(main())
