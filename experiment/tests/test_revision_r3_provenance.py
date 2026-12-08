"""Revision r3, P2-5 / S-05: provenance block records commit, dirty state, script hashes and the command."""

from deva.utils import provenance as pv


def test_provenance_fields_present():
    rec = pv.provenance("python x.py --reps 1", extra={"seed_formula": "62000 + 1000*ci + rep"})
    for k in ("git_commit", "git_commit_full", "git_describe", "git_dirty", "git_dirty_paths",
              "script_sha256", "script_manifest_digest", "argv_command", "seed_formula"):
        assert k in rec, k
    man = rec["script_sha256"]
    assert "experiment/code/deva/utils/provenance.py" in man
    assert all(len(v) == 64 for v in man.values())
    assert not any(k.startswith("/") for k in man)          # repository-relative only
    assert rec["script_manifest_digest"] == pv.manifest_digest(man)


def test_manifest_digest_order_invariant():
    a = {"b": "1" * 64, "a": "2" * 64}
    assert pv.manifest_digest(a) == pv.manifest_digest(dict(sorted(a.items())))


def test_dirty_scope_excludes_results(tmp_path, monkeypatch):
    # results/paper are outside the dirty scope by construction
    assert all(not s.startswith("experiment/results") for s in pv.CODE_SCOPE)
    assert all(not s.startswith("paper") for s in pv.CODE_SCOPE)


def test_require_clean_tree_raises_when_dirty(monkeypatch):
    monkeypatch.setattr(pv, "git_dirty_paths", lambda scope=pv.CODE_SCOPE: ["experiment/code/x.py"])
    import pytest
    with pytest.raises(SystemExit):
        pv.require_clean_tree(allow_dirty=False)
    pv.require_clean_tree(allow_dirty=True)   # no raise


def test_identity_is_snapshotted_at_start(monkeypatch):
    rec0 = pv.provenance("x")
    monkeypatch.setattr(pv, "git_commit", lambda full=False: "deadbee")
    rec = pv.provenance("x")
    assert rec["git_commit"] == rec0["git_commit"]          # start snapshot, not the commit at write time
    assert rec["git_commit_at_write"] == "deadbee"
    assert "code_changed_during_run" in rec
