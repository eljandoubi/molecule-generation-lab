import json

import numpy as np
import pytest

from molecule_generation.files import atomic, readable, write_json, write_npy


def test_a_write_that_fails_leaves_the_folder_as_it_was(tmp_path):
    out = tmp_path / "record.json"
    with pytest.raises(RuntimeError), atomic(out) as partial:
        partial.write_text('{"valid": 2')
        raise RuntimeError("stopped in the middle")
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_a_written_file_holds_what_it_was_given(tmp_path):
    record = tmp_path / "record.json"
    write_json(record, {"valid": 2})
    assert json.loads(record.read_text()) == {"valid": 2}
    array = tmp_path / "bound.npy"
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    write_npy(array, values)
    assert np.array_equal(np.load(array), values)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bound.npy", "record.json"]


def test_a_truncated_file_is_not_readable_so_a_rerun_does_not_skip_it(tmp_path):
    record = tmp_path / "record.json"
    write_json(record, {"valid": 2, "seed": 1})
    assert readable(record)
    record.write_text(record.read_text()[:7])
    assert record.exists() and not readable(record)
    array = tmp_path / "bound.npy"
    write_npy(array, np.arange(6, dtype=np.float32))
    assert readable(array)
    array.write_bytes(array.read_bytes()[:20])
    assert array.exists() and not readable(array)
    assert not readable(tmp_path / "absent.json")
    # A checkpoint is not loaded back, so its presence is all that is asked.
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"")
    assert readable(weights)
