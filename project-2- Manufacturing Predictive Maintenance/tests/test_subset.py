import json

import pandas as pd
import pytest

from src.subset import (DEV_SUBSET_IDS, DEV_SUBSET_SHA256, dev_subset_ids, filter_to_machines, generate_subset_ids,
                        ids_sha256, write_subset_manifest)
from conftest import make_telemetry


def test_committed_subset_is_100_sorted_unique_ids_with_the_documented_checksum():
    ids = dev_subset_ids()
    assert len(ids) == 100 and ids == sorted(set(ids))
    assert ids_sha256(ids) == DEV_SUBSET_SHA256 == "0e9f2c7c83b2f90e75840b1e944a50588b87fc86989f8ac08173c93c39a3f167"
    assert ids[0] == 42 and ids[-1] == 980
    assert 1 <= min(ids) and max(ids) <= 1000


def test_regenerating_with_seed_42_reproduces_the_committed_list():
    assert generate_subset_ids(range(1, 1001)) == list(DEV_SUBSET_IDS)
    assert generate_subset_ids(range(1000, 0, -1)) == list(DEV_SUBSET_IDS)       # input order is irrelevant
    assert generate_subset_ids(range(1, 1001), seed=0) != list(DEV_SUBSET_IDS)


def test_tampering_with_the_list_is_detected(monkeypatch):
    import src.subset as s
    monkeypatch.setattr(s, "DEV_SUBSET_IDS", tuple(list(DEV_SUBSET_IDS[:-1]) + [999]))
    with pytest.raises(ValueError, match="no longer matches"):
        s.dev_subset_ids()


def test_filter_keeps_every_row_of_chosen_machines_in_original_order():
    tel = make_telemetry(ids=(1, 2, 3, 4), hours=30)
    out = filter_to_machines(tel, [2, 4])
    assert set(out["machineID"]) == {2, 4}
    assert len(out) == 60 and (out.groupby("machineID").size() == 30).all()
    assert out.index.is_monotonic_increasing
    pd.testing.assert_frame_equal(out, tel[tel["machineID"].isin([2, 4])])


def test_manifest_records_method_ids_and_hash(tmp_path):
    m = write_subset_manifest(tmp_path / "sub" / "ids.json")
    saved = json.loads((tmp_path / "sub" / "ids.json").read_text())
    assert saved == m and saved["machine_ids"] == list(DEV_SUBSET_IDS) and saved["seed"] == 42
    assert saved["machine_ids_sha256"] == DEV_SUBSET_SHA256
