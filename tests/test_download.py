import hashlib

import pytest

from molecule_generation.download import fetch, sha256_of

PAYLOAD = b"smiles\nCCO\n"


def test_sha256_of_matches_hashlib(tmp_path):
    path = tmp_path / "a.csv"
    path.write_bytes(PAYLOAD)
    assert sha256_of(path) == hashlib.sha256(PAYLOAD).hexdigest()


def test_fetch_keeps_a_file_with_the_right_hash(tmp_path):
    source = tmp_path / "source.csv"
    source.write_bytes(PAYLOAD)
    dest = tmp_path / "data" / "copy.csv"
    result = fetch(source.as_uri(), dest, hashlib.sha256(PAYLOAD).hexdigest())
    assert result == dest
    assert dest.read_bytes() == PAYLOAD
    assert not (tmp_path / "data" / "copy.csv.part").exists()


def test_fetch_rejects_a_wrong_hash_and_leaves_nothing(tmp_path):
    source = tmp_path / "source.csv"
    source.write_bytes(PAYLOAD)
    dest = tmp_path / "copy.csv"
    with pytest.raises(ValueError, match="sha256 mismatch"):
        fetch(source.as_uri(), dest, "0" * 64)
    assert not dest.exists()
    assert not (tmp_path / "copy.csv.part").exists()


def test_fetch_skips_the_download_when_the_file_is_already_right(tmp_path):
    dest = tmp_path / "copy.csv"
    dest.write_bytes(PAYLOAD)
    missing_source = (tmp_path / "absent.csv").as_uri()
    assert fetch(missing_source, dest, hashlib.sha256(PAYLOAD).hexdigest()) == dest
