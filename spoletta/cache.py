"""Decodings already done, kept so that reopening a recording takes seconds.

One folder per decoding in the user's cache folder (~/.cache/spoletta on
Linux), named after a fingerprint of what the result depends on: the bytes of
the recording, the version of Spoletta and the cleanups. A recording that
changes (e.g. exported again) is decoded again. Nothing is written next to
the recording.

The data are stored as numbers and text (numpy .npz without pickle, and
JSON), so a file in the cache cannot run code. Images and every value used to
build them are kept exactly; the demodulated frequency of each line and the
spectrogram, which are only drawn, are kept at half precision."""

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

from . import __version__, core
from .result import PassResult

FORMAT = 1
LIMIT_BYTES = 1 << 30      # oldest decodings are removed above this size
DRAWN_ONLY = {"f"}         # Recording attributes stored at half precision


def cache_dir():
    if os.environ.get("SPOLETTA_CACHE"):
        return os.environ["SPOLETTA_CACHE"]
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local")
        return os.path.join(base, "spoletta", "cache")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Caches/spoletta")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "spoletta")


def fingerprint(path, cleanup):
    h = hashlib.sha256()
    h.update(f"spoletta {__version__} cache {FORMAT}\n".encode())
    h.update((",".join(sorted(cleanup)) + "\n").encode())
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:40]


# --- encoding: JSON for the structure, arrays apart ---------------------------------
class _Enc:
    def __init__(self, recs):
        self.arrays = {}
        self.rec_ix = {id(r): i for i, r in enumerate(recs)}
        self.seg_ix = {id(s): [ri, si] for ri, r in enumerate(recs)
                       for si, s in enumerate(r.segs)}

    def array(self, a, half=False):
        name = f"a{len(self.arrays)}"
        if half:
            self.arrays[name] = np.asarray(a, np.float16)
            return {"__nd__": name, "as": str(a.dtype)}
        self.arrays[name] = a
        return {"__nd__": name}

    def __call__(self, v):
        if isinstance(v, np.ndarray):
            if v.dtype == object:
                raise TypeError("object array")
            return self.array(v)
        if isinstance(v, core.Recording):
            return {"__rec__": self.rec_ix[id(v)]}
        if isinstance(v, dict):
            if not all(isinstance(k, str) for k in v):
                raise TypeError("dictionary with keys that are not text")
            return {"__map__": {k: self(w) for k, w in v.items()}}
        if isinstance(v, tuple):
            return {"__tuple__": [self(w) for w in v]}
        if isinstance(v, (set, frozenset)):
            return {"__set__": sorted(self(w) for w in v), "frozen": isinstance(v, frozenset)}
        if isinstance(v, list):
            return [self(w) for w in v]
        if isinstance(v, np.generic):
            return v.item()
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        raise TypeError(f"cannot keep a {type(v).__name__} in the cache")

    def rec(self, r):
        out = {}
        for k, v in r.__dict__.items():
            if k in DRAWN_ONLY and isinstance(v, np.ndarray):
                out[k] = self.array(v, half=True)
            elif k == "segs":
                out[k] = [self(s) for s in v]
            else:
                out[k] = self(v)
        return out

    def seg_refs(self, groups):
        return [[self.seg_ix[id(s)] for s in g] for g in groups]


class _Dec:
    def __init__(self, arrays, recs):
        self.arrays, self.recs = arrays, recs

    def __call__(self, v):
        if isinstance(v, list):
            return [self(w) for w in v]
        if not isinstance(v, dict):
            return v
        if "__nd__" in v:
            a = self.arrays[v["__nd__"]]
            return a.astype(v["as"]) if "as" in v else a
        if "__rec__" in v:
            return self.recs[v["__rec__"]]
        if "__map__" in v:
            return {k: self(w) for k, w in v["__map__"].items()}
        if "__tuple__" in v:
            return tuple(self(w) for w in v["__tuple__"])
        if "__set__" in v:
            s = [self(w) for w in v["__set__"]]
            return frozenset(s) if v.get("frozen") else set(s)
        raise ValueError("unknown entry in the cache")


RES_ARRAYS = ("lt", "lg", "ly", "ln", "lr", "ls")


def save(res, key):
    """Keep a decoded result. Returns the folder, or None if it could not be
    written (the cache is a convenience: a failure only costs a decoding)."""
    root = cache_dir()
    try:
        os.makedirs(root, exist_ok=True)
        enc = _Enc(res.recs)
        meta = dict(
            format=FORMAT, version=__version__, title=res.title,
            decoded=time.strftime("%Y-%m-%d %H:%M"),
            cleanup=sorted(res.cleanup), fs=res.fs, n_samples=res.n_samples,
            tx=[[int(p), int(q)] for p, q in res.tx], report=res.report,
            recs=[enc.rec(r) for r in res.recs],
            groups=enc.seg_refs(res.groups),
            images=[enc(d) for d in res.images],
            lines={k: enc(getattr(res, k)) for k in RES_ARRAYS},
            spec=None if res.spec is None else
            [enc(res.spec[0]), enc(res.spec[1]), enc.array(res.spec[2], half=True)])
        tmp = tempfile.mkdtemp(prefix=".tmp-", dir=root)
        np.savez(os.path.join(tmp, "data.npz"), **enc.arrays)
        with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh)
        dest = os.path.join(root, key)
        if os.path.exists(dest):
            shutil.rmtree(dest, ignore_errors=True)
        os.replace(tmp, dest)
    except (OSError, TypeError, ValueError) as e:
        core.log(f"Could not keep the decoding in the cache: {e}")
        if "tmp" in locals():
            shutil.rmtree(tmp, ignore_errors=True)
        return None
    prune(keep=key)
    return dest


def load(path, key, context=None):
    """The kept result for this fingerprint, or None. The context (notes,
    geometry) is attached fresh: it is not part of the decoding."""
    d = os.path.join(cache_dir(), key)
    try:
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        if meta.get("format") != FORMAT or meta.get("version") != __version__:
            return None
        with np.load(os.path.join(d, "data.npz"), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        recs = [core.Recording.__new__(core.Recording) for _ in meta["recs"]]
        dec = _Dec(arrays, recs)
        for r, m in zip(recs, meta["recs"]):
            r.__dict__.update({k: dec(v) for k, v in m.items()})
        res = PassResult.__new__(PassResult)
        res.path, res.title = path, os.path.basename(path)
        res.cleanup = frozenset(meta["cleanup"])
        res.fs, res.n_samples = meta["fs"], meta["n_samples"]
        res.tx = [(p, q) for p, q in meta["tx"]]
        res.recs = recs
        res.groups = [[recs[ri].segs[si] for ri, si in g] for g in meta["groups"]]
        res.report = list(meta["report"])
        res.images = [dec(d_) for d_ in meta["images"]]
        for k in RES_ARRAYS:
            setattr(res, k, dec(meta["lines"][k]))
        res.spec = None if meta["spec"] is None else tuple(dec(v) for v in meta["spec"])
        res.cached = meta["decoded"]
    except (OSError, KeyError, TypeError, ValueError, IndexError):
        return None
    try:
        os.utime(d)          # recently used: removed last
    except OSError:
        pass
    res.set_context(context)
    return res


def entries():
    """[(folder, bytes, last use)] of the kept decodings."""
    root = cache_dir()
    out = []
    if not os.path.isdir(root):
        return out
    for name in os.listdir(root):
        d = os.path.join(root, name)
        if name.startswith(".") or not os.path.isdir(d):
            continue
        size = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))
        out.append((d, size, os.path.getmtime(d)))
    return out


def size():
    return sum(s for _, s, _ in entries())


def prune(limit=LIMIT_BYTES, keep=None):
    """Remove the decodings used least recently until the cache fits in limit."""
    es = sorted(entries(), key=lambda e: e[2])
    total = sum(s for _, s, _ in es)
    for d, s, _ in es:
        if total <= limit:
            break
        if os.path.basename(d) == keep:
            continue
        shutil.rmtree(d, ignore_errors=True)
        total -= s


def clear():
    for d, _, _ in entries():
        shutil.rmtree(d, ignore_errors=True)
