"""The archived input CSVs match the recorded vintage, and a different vintage is refused (review M12)."""

import pytest

import data_prep


@pytest.mark.parametrize("url_name", ["RKI_URL", "INFLUENZA_URL"])
def test_archived_inputs_match_recorded_checksums(url_name):
    url = getattr(data_prep, url_name)
    dest = data_prep.DATA_DIR / url.rsplit("/", 1)[-1]
    assert data_prep._sha256(dest) == data_prep.EXPECTED_SHA256[dest.name]
    assert data_prep._download_if_missing(url, dest) == dest


def test_other_vintage_is_refused(monkeypatch):
    dest = data_prep.DATA_DIR / "reporting_triangle-survstat-influenza.csv"
    monkeypatch.setitem(data_prep.EXPECTED_SHA256, dest.name, "0" * 64)
    with pytest.raises(ValueError, match="archived vintage"):
        data_prep._download_if_missing(data_prep.INFLUENZA_URL, dest)
    assert data_prep._download_if_missing(data_prep.INFLUENZA_URL, dest, allow_new_vintage=True) == dest
