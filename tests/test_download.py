import hashlib
import io

import pytest

from molecule_generation import download
from molecule_generation.download import fetch, sha256_of

PAYLOAD = b"smiles\nCCO\n"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()
URL = "https://example.invalid/zinc.csv"


class Broken(io.BytesIO):
    """A response that fails in the middle of the transfer."""

    def read(self, *args):
        raise OSError("connection lost")


def serve(monkeypatch, response):
    monkeypatch.setattr(
        download.urllib.request, "urlopen", lambda url, timeout=None: response
    )


def test_sha256_of_matches_hashlib(tmp_path):
    path = tmp_path / "a.csv"
    path.write_bytes(PAYLOAD)
    assert sha256_of(path) == hashlib.sha256(PAYLOAD).hexdigest()


def test_fetch_keeps_a_file_with_the_right_hash(tmp_path, monkeypatch):
    serve(monkeypatch, io.BytesIO(PAYLOAD))
    dest = tmp_path / "data" / "copy.csv"
    assert fetch(URL, dest, DIGEST) == dest
    assert dest.read_bytes() == PAYLOAD
    assert not (tmp_path / "data" / "copy.csv.part").exists()


def test_fetch_rejects_a_wrong_hash_and_leaves_nothing(tmp_path, monkeypatch):
    serve(monkeypatch, io.BytesIO(PAYLOAD))
    dest = tmp_path / "copy.csv"
    with pytest.raises(ValueError, match="sha256 mismatch"):
        fetch(URL, dest, "0" * 64)
    assert not dest.exists()
    assert not (tmp_path / "copy.csv.part").exists()


def test_fetch_leaves_nothing_when_the_transfer_fails(tmp_path, monkeypatch):
    serve(monkeypatch, Broken(PAYLOAD))
    dest = tmp_path / "copy.csv"
    with pytest.raises(OSError, match="connection lost"):
        fetch(URL, dest, DIGEST)
    assert not dest.exists()
    assert not (tmp_path / "copy.csv.part").exists()


def test_fetch_refuses_a_url_that_is_not_https(tmp_path):
    source = tmp_path / "source.csv"
    source.write_bytes(PAYLOAD)
    dest = tmp_path / "copy.csv"
    for url in (source.as_uri(), "http://example.invalid/zinc.csv"):
        with pytest.raises(ValueError, match="only https"):
            fetch(url, dest, DIGEST)
    assert not dest.exists()


def test_fetch_skips_the_download_when_the_file_is_already_right(tmp_path):
    dest = tmp_path / "copy.csv"
    dest.write_bytes(PAYLOAD)
    assert fetch(URL, dest, DIGEST) == dest
