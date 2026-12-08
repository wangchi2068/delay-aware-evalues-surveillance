"""LaTeX table writer (LF line endings, deterministic bytes) and the table/figure manifests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def _rel(path, root) -> str:
    """Repository-relative POSIX path (also for result directories outside the repository, e.g. smoke runs)."""
    return Path(os.path.relpath(Path(path).resolve(), Path(root).resolve())).as_posix()


GENERATOR = "experiment/code/make_figures_tables.py"


def esc(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
            .replace("_", r"\_").replace("#", r"\#").replace("<=", r"$\le$").replace(">=", r"$\ge$").replace("\u2264", r"$\le$")
            .replace("\u00d7", r"$\times$").replace("\u2212", r"$-$").replace("~", r"$\approx$"))


def pct(x, d: int = 2, dash: str = "--") -> str:
    return dash if x is None else f"{100.0 * x:.{d}f}"


def num(x, d: int = 3, dash: str = "--") -> str:
    return dash if x is None else f"{x:.{d}f}"


def pct_se(x, se, d: int = 2) -> str:
    if x is None:
        return "--"
    return f"{100 * x:.{d}f} ({100 * se:.{d}f})" if se is not None else f"{100 * x:.{d}f}"


def pval(p) -> str:
    if p is None:
        return "--"
    if p < 1e-4:
        return r"$<10^{-4}$"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


class TableSet:
    """Collects the generated tables; ``write`` emits LF-only files and ``manifest`` their hashes and sources."""

    def __init__(self, out_dir: Path, repo_root: Path, generator: str = GENERATOR):
        self.out_dir = Path(out_dir)
        self.root = Path(repo_root)
        self.generator = generator
        self.entries: dict[str, dict] = {}

    def write(self, name: str, *, label: str, caption: str, colspec: str, header: list[str], rows: list,
              sources: list[Path], notes: str | None = None, size: str = r"\small", star: bool = False,
              placement: str = "!tbp", display: str = "mean over replicates (Monte Carlo SE)",
              seeds: str | None = None, tabcolsep: str | None = None, n_seeds: int = 1,
              longtable: bool = False) -> Path:
        # Single-column manuscript: one float type, [!tbp] placement and at most two font sizes
        # (\small, \footnotesize); ``star`` is kept for call compatibility and ignored.
        # ``longtable=True`` is for tables that genuinely exceed one page: a float body that
        # overflows is silently truncated at the page boundary, leaving rows off-canvas.
        if size not in (r"\small", r"\footnotesize"):
            size = r"\footnotesize"
        ncol = len(colspec)
        if longtable:
            # longtable: \caption must be followed by \endfirsthead, not by a rule, and with the
            # caption package loaded a size command between \caption and \toprule raises
            # "Misplaced \noalign". The size is therefore applied around the whole environment.
            head = [h if h.endswith(r"\\") or h.startswith(r"\cmidrule") else h + r" \\" for h in header]
            lines = ["{" + size,
                     rf"\begin{{longtable}}{{{colspec}}}",
                     rf"\caption{{{caption}}}\label{{{label}}}\\",
                     r"\toprule"] + head + [r"\midrule", r"\endfirsthead",
                     rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{\tablename\ \thetable\ (continued)}}}} \\",
                     r"\toprule"] + head + [r"\midrule", r"\endhead", r"\midrule",
                     rf"\multicolumn{{{ncol}}}{{r}}{{\emph{{continued on next page}}}} \\",
                     r"\endfoot", r"\bottomrule", r"\endlastfoot"]
            for r in rows:
                if r == "MID":
                    lines.append(r"\midrule")
                elif isinstance(r, str):
                    lines.append(r)
                else:
                    lines.append(" & ".join(r) + r" \\")
            lines.append(r"\end{longtable}")
            lines.append("}")
            if notes:
                lines += [r"\par\smallskip", rf"\begin{{minipage}}{{0.95\linewidth}}\footnotesize {notes}\end{{minipage}}"]
            text = "\n".join(lines) + "\n"
            self.out_dir.mkdir(parents=True, exist_ok=True)
            path = self.out_dir / name
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            self.entries[name] = {"label": label, "sources": [_rel(s, self.root) for s in sources],
                                  "display_note": display, "seeds": seeds, "n_seeds": int(n_seeds)}
            return path
        env = "table"
        lines = [rf"\begin{{{env}}}[{placement}]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                 size] + ([rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}"] if tabcolsep else []) + [
                 rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"]
        lines += [h if h.endswith(r"\\") or h.startswith(r"\cmidrule") else h + r" \\" for h in header]
        lines.append(r"\midrule")
        for r in rows:
            if r == "MID":
                lines.append(r"\midrule")
            elif isinstance(r, str):
                lines.append(r)
            else:
                lines.append(" & ".join(r) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        if notes:
            lines += [r"\par\smallskip", rf"\begin{{minipage}}{{0.95\linewidth}}\footnotesize {notes}\end{{minipage}}"]
        lines.append(rf"\end{{{env}}}")
        text = "\n".join(lines) + "\n"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / name
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        self.entries[name] = {"label": label, "sources": [_rel(s, self.root) for s in sources],
                              "display_note": display, "seeds": seeds, "n_seeds": int(n_seeds)}
        return path

    def manifest(self) -> Path:
        """Schema-version-1 manifest: one entry per table with id (LaTeX label), path, SHA-256, generator,
        data sources, display mode, replicate count and a free-text description of the displayed statistics."""
        tabs = []
        for p in sorted(self.out_dir.glob("*.tex")):
            b = p.read_bytes()
            assert b"\r" not in b, f"CR byte in {p.name}"
            e = self.entries.get(p.name)
            if e is None:
                raise RuntimeError(f"{p.name} was not regenerated in this run; delete it or regenerate it")
            tabs.append({"id": e["label"], "path": p.name, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b),
                         "generator": self.generator, "data_sources": e["sources"], "display": "raw",
                         "display_note": e["display_note"], "n_seeds": e["n_seeds"], "seeds": e["seeds"]})
        tabs += submanifest_entries(self.out_dir)
        out = {"schema_version": 1, "generator": self.generator, "line_endings": "LF", "tables": tabs}
        path = self.out_dir / "manifest.json"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
        return path


def submanifest_entries(tab_dir: Path) -> list[dict]:
    """Entries of tables written by other generators into sub-directories of ``tab_dir`` (e.g.
    ``paper/tables/innovation/`` by ``experiment/code/analyze_innovation_rc.py``), with paths made relative to
    ``tab_dir`` so that the top-level manifest lists every table the manuscript can \\input.  The SHA-256 of each
    file is re-checked here; a stale sub-manifest raises instead of being copied (r3, P3-8)."""
    out = []
    for sub in sorted(Path(tab_dir).glob("*/manifest.json")):
        man = json.loads(sub.read_text(encoding="utf-8"))
        for e in man.get("tables", []):
            p = sub.parent / e["path"]
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            if digest != e["sha256"]:
                raise RuntimeError(f"{p} does not match {sub}; re-run its generator ({man.get('generator')})")
            e = dict(e)
            e["path"] = f"{sub.parent.name}/{e['path']}"
            e.setdefault("generator", man.get("generator"))
            out.append(e)
    return out


def refresh_top_manifest(tab_dir: Path) -> Path:
    """Replace the sub-directory entries of ``tab_dir/manifest.json`` by the current sub-manifests (used by
    generators that write into a sub-directory after make_figures_tables.py has run)."""
    path = Path(tab_dir) / "manifest.json"
    man = json.loads(path.read_text(encoding="utf-8"))
    man["tables"] = [e for e in man["tables"] if "/" not in e["path"]] + submanifest_entries(tab_dir)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(man, indent=2, sort_keys=True) + "\n")
    return path


def embedded_fonts(pdf_bytes: bytes) -> list[str]:
    """Base-font names embedded in a PDF (subset prefixes such as ``ABCDEF+`` removed).  Recorded in the figure
    manifest because figure bytes (and hashes) depend on the fonts installed where they were rendered (r3, S-06)."""
    import re
    names = {m.decode("latin-1").split("+", 1)[-1] for m in re.findall(rb"/BaseFont\s*/([A-Za-z0-9+\-_,]+)", pdf_bytes)}
    return sorted(names)


def figure_manifest(fig_dir: Path, entries: dict, repo_root: Path) -> Path:
    figs = {}
    for p in sorted(Path(fig_dir).glob("*.pdf")):
        b = p.read_bytes()
        e = {"sha256": hashlib.sha256(b).hexdigest(), "fonts": embedded_fonts(b)}
        e.update(entries.get(p.name, {"note": "not regenerated in this run"}))
        figs[p.name] = e
    out = {"generator": GENERATOR, "figures": figs}
    path = Path(fig_dir) / "manifest.json"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return path
