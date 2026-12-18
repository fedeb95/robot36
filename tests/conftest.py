import pytest


@pytest.fixture(autouse=True)
def private_cache(tmp_path_factory, monkeypatch):
    """Tests never touch the user's cache of decodings."""
    monkeypatch.setenv("SPOLETTA_CACHE", str(tmp_path_factory.mktemp("cache")))


@pytest.fixture(autouse=True)
def private_state(tmp_path_factory, monkeypatch):
    """Tests never touch the user's recorder status."""
    monkeypatch.setenv("SPOLETTA_STATE", str(tmp_path_factory.mktemp("state")))
