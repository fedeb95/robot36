import pytest


@pytest.fixture(autouse=True)
def private_cache(tmp_path_factory, monkeypatch):
    """Tests never touch the user's cache of decodings."""
    monkeypatch.setenv("SPOLETTA_CACHE", str(tmp_path_factory.mktemp("cache")))
