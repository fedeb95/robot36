import filecmp
import os

import numpy as np

from spoletta import cache, core
from spoletta.result import PassResult
from test_decode import make_signal, write_wav

CLEAN = frozenset({"clicks", "noise", "image"})


def same(a, b):
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(
            a, b, equal_nan=a.dtype.kind == "f")
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a if k != "rec")
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b or (a != a and b != b)


def test_kept_decoding_is_the_same(tmp_path):
    x, _ = make_signal(noise=0.3)
    path = write_wav(tmp_path / "rec.wav", x)
    core.reset_report()
    res = PassResult(path, CLEAN)
    key = cache.fingerprint(path, CLEAN)
    assert cache.save(res, key)
    back = cache.load(path, key)
    assert back is not None and back.cached
    # everything the images are made of is kept exactly
    for k in ("lt", "lg", "ly", "ln", "lr", "ls"):
        assert same(getattr(res, k), getattr(back, k))
    assert same(res.images, back.images) and res.report == back.report
    assert res.tx == back.tx and res.duration == back.duration
    for r, b in zip(res.recs, back.recs):
        assert same(r.segs, b.segs)
        assert {k: v for k, v in r.__dict__.items() if k not in ("segs", "f")} == \
            {k: v for k, v in b.__dict__.items() if k not in ("segs", "f")}
        assert b.f.dtype == r.f.dtype and np.allclose(b.f, r.f, atol=2)  # drawn only
        assert all(s["rec"] is b for s in b.segs)
    assert [[id(s) for s in g] for g in back.groups] == \
        [[id(back.recs[0].segs[res.recs[0].segs.index(s)]) for s in g] for g in res.groups]
    # saving from the kept decoding writes the same files
    a, b = tmp_path / "a", tmp_path / "b"
    res.save(str(a))
    back.save(str(b))
    names = sorted(os.listdir(a))
    assert names == sorted(os.listdir(b))
    _, bad, err = filecmp.cmpfiles(a, b, [n for n in names if n != "report.txt"],
                                   shallow=False)
    assert not bad and not err


def test_fingerprint_follows_file_and_cleanups(tmp_path):
    x, _ = make_signal()
    p = write_wav(tmp_path / "a.wav", x)
    k = cache.fingerprint(p, frozenset())
    assert k != cache.fingerprint(p, CLEAN)
    q = write_wav(tmp_path / "b.wav", x * 0.5)
    assert k != cache.fingerprint(q, frozenset())
    assert cache.load(p, k) is None          # nothing kept yet


def test_prune_and_clear(tmp_path):
    x, _ = make_signal()
    p = write_wav(tmp_path / "a.wav", x)
    res = PassResult(p, frozenset())
    for name in ("one", "two"):
        cache.save(res, name)
    os.utime(os.path.join(cache.cache_dir(), "one"), (1, 1))    # used long ago
    cache.prune(limit=cache.size() - 1)
    assert [os.path.basename(d) for d, _, _ in cache.entries()] == ["two"]
    cache.clear()
    assert cache.size() == 0
