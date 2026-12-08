"""Revision r3, P3-8 / S-01 / S-02 / S-06: manuscript cross-reference QA and figure font bookkeeping."""

import importlib.util
from pathlib import Path

from deva.reporting.latex import embedded_fonts

ROOT = Path(__file__).resolve().parents[2]


def _checker():
    spec = importlib.util.spec_from_file_location("check_paper_refs", ROOT / "experiment" / "code" / "check_paper_refs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_paper_refs_reports_all_categories():
    res = _checker().run()
    assert set(res) == {"orphan_tables", "unreferenced_labels", "unescaped_percent_after_digit", "markdown_backticks"}


def test_strip_comments_keeps_escaped_percent():
    mod = _checker()
    assert mod._strip_comments(r"1.40\% then % comment") == r"1.40\% then "


def test_embedded_fonts_strips_subset_prefix():
    pdf = b"<< /Type /Font /BaseFont /ABCDEF+LiberationSerif >> << /BaseFont /STIXGeneral-Regular >>"
    assert embedded_fonts(pdf) == ["LiberationSerif", "STIXGeneral-Regular"]
