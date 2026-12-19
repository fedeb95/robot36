"""Decoding tests on synthetic Robot36 signals (no real recordings needed)."""

import os

import numpy as np
import pytest
from PIL import Image
from scipy.io import wavfile

from spoletta import bench, cli, core

FS = 44100


def make_signal(noise=0.0, seed=1):
    """Robot36 test pattern with 2 s of silence around it and white noise
    at the given RMS relative to the signal. Returns (samples, YCbCr planes)."""
    clean, ycc = bench.encode(bench.test_pattern(), FS)
    pad = np.zeros(2 * FS, np.float32)
    x = np.concatenate([pad, clean, pad])
    if noise:
        rng = np.random.default_rng(seed)
        x = x + noise * np.std(clean) * rng.standard_normal(len(x)).astype(np.float32)
    return (x / np.max(np.abs(x))).astype(np.float32), ycc


def write_wav(path, x):
    wavfile.write(path, FS, (x * 32000).astype(np.int16))
    return str(path)


def luma(im):
    return np.asarray(im.convert("YCbCr"), dtype=float)[:, :, 0]


@pytest.fixture(scope="module")
def clean_wav(tmp_path_factory):
    x, ycc = make_signal()
    return write_wav(tmp_path_factory.mktemp("sig") / "clean.wav", x), ycc


def decode_file(path, cleanup=frozenset()):
    r = core.load(path, cleanup, None)
    r.chain_unplaced()
    im, mask, st = core.build(r.segs, cleanup)
    return r, im, mask, st


def test_clean_signal_decodes_with_header(clean_wav):
    path, ycc = clean_wav
    r, im, mask, st = decode_file(path)
    assert r.hdr is not None and r.vis == core.VIS_ROBOT36
    assert st["lines"] == core.H
    assert st["reconstructed"] == 0 and st["replaced"] == 0 and mask is None
    # measures on a clean signal: high SNR, no tone offset, one long good stretch
    m = r.metrics
    assert m["snr"] > 40 and abs(m["offset"]) < 5 and m["edge"] < 3
    assert core.longest_good_run(r.segs) >= 230
    assert st["good"] >= 235 and st["from_header"] and st["snr"] > 35
    Y = luma(im)
    assert bench.psnr(Y[bench.FLAT_ROWS], ycc[bench.FLAT_ROWS, :, 0]) > 28
    assert bench.psnr(Y[bench.DETAIL_ROWS], ycc[bench.DETAIL_ROWS, :, 0]) > 12.5


def test_noisy_signal_regression(tmp_path):
    # thresholds a little below the values measured when the test was written
    x, ycc = make_signal(noise=0.5)
    path = write_wav(tmp_path / "noisy.wav", x)
    r, im, _, st = decode_file(path)
    assert st["lines"] == core.H
    Y = luma(im)
    assert bench.psnr(Y[bench.FLAT_ROWS], ycc[bench.FLAT_ROWS, :, 0]) > FLAT_NOISY_MIN
    assert r.metrics is not None and r.metrics["noise"] < NOISE_METRIC_MAX


def test_default_changes_nothing_cleanup_is_reported(clean_wav, tmp_path):
    path, _ = clean_wav
    out = tmp_path / "img.png"
    cli.main(["decode", path, "-o", str(out), "--cleanup", "image"])
    assert out.exists() and (tmp_path / "img_mask.png").exists()


def test_never_overwrites(clean_wav, tmp_path):
    path, _ = clean_wav
    out = tmp_path / "img.png"
    cli.main(["decode", path, "-o", str(out)])
    before = out.read_bytes()
    with pytest.raises(SystemExit):
        cli.main(["decode", path, "-o", str(out)])
    assert out.read_bytes() == before
    assert not (tmp_path / "img_mask.png").exists()


def test_analyze_saves_images_and_report(clean_wav, tmp_path):
    path, _ = clean_wav
    out = tmp_path / "results"
    cli.main(["analyze", path, "-o", str(out)])
    names = sorted(os.listdir(out))
    assert "report.txt" in names
    assert any(n.startswith("image1_") and n.endswith(".png") for n in names)
    im = Image.open(out / next(n for n in names if n.startswith("image1_")))
    assert im.size == (core.W, core.H)


def test_flac_reads_like_wav(clean_wav, tmp_path):
    sf = pytest.importorskip("soundfile")
    path, _ = clean_wav
    fs, x = core.read_audio(path)
    flac = tmp_path / "clean.flac"
    sf.write(flac, (x * 32000).astype(np.int16), fs)
    fs2, x2 = core.read_audio(str(flac))
    assert fs2 == fs and len(x2) == len(x)
    assert np.max(np.abs(x2 - x)) < 1e-3


def test_headerless_recording_is_placed(tmp_path):
    # cut the header and the first lines away: position must be estimated
    x, ycc = make_signal()
    start = 2 * FS + int((0.8 + 30 * core.LINE) * FS)
    path = write_wav(tmp_path / "cut.wav", x[start:])
    out = tmp_path / "res"
    cli.main(["analyze", path, "-o", str(out)])
    report = (out / "report.txt").read_text()
    assert "header missing" in report
    assert "estimated" in report
    # the estimate must put the lines where they belong
    name = next(n for n in os.listdir(out) if n.startswith("image1_"))
    Y = luma(Image.open(out / name))
    rows = np.r_[60:116, 174:196]
    assert bench.psnr(Y[rows], ycc[rows, :, 0]) > 25


# measured on 2026-12-17 with white noise at 0.5 x signal RMS: flat PSNR 24.5 dB,
# sync-pulse noise 17.5 levels
FLAT_NOISY_MIN = 22.0
NOISE_METRIC_MAX = 21.0


def test_fading_transmission_is_kept_to_the_end():
    """The sync pulses fade out before the picture does: the transmission must
    not stop at the last pulse found (here at a chunk boundary), or the bottom
    of the image is lost."""
    clean, _ = bench.encode(bench.test_pattern(), FS)
    start = 43 * FS          # the last strong line falls just before 60 s
    x = np.zeros(start + len(clean) + 30 * FS, np.float32)
    x[start:start + len(clean)] = clean
    rng = np.random.default_rng(3)
    fade = 59 * FS           # from here the pulses drown in the noise
    x[fade:] += 4 * np.std(clean) * rng.standard_normal(len(x) - fade).astype(np.float32)
    tx = core.find_transmissions(FS, x / np.max(np.abs(x)))
    assert len(tx) == 1
    p, q = tx[0]
    assert p <= start and q >= start + len(clean)


def test_weak_segment_without_header_is_kept():
    """A weak header-less transmission (too few good lines to compare with
    other images) still becomes an image, with its position estimated and
    said so; only a segment with almost no good line is left out."""
    def seg(good):
        n = 300
        noise = np.full(n, 500.0)
        noise[100:100 + good] = 50.0
        return dict(Y=np.zeros((n, core.W)), C=np.zeros((n, core.W)), noise=noise,
                    par0=None, t=np.arange(n) * core.LINE * FS, base=None)

    class Rec:
        def __init__(self, name, segs):
            self.name, self.segs = name, segs
    core.reset_report()
    weak, empty = seg(core.MIN_KEEP + 5), seg(core.MIN_KEEP - 5)
    groups = core.group([Rec("weak", [weak]), Rec("empty", [empty])])
    assert groups == [[weak]] and weak.get("weak") and weak["base"] is not None
    report = "\n".join(core.REPORT)
    assert "weak, only 15 good lines" in report and "vertical position estimated" in report
    assert "empty segment 0: only 5 good lines" in report and empty["base"] is None


def test_decode_without_robot36_says_so(tmp_path):
    # sync-like pulses at random times: they pass the first check, but no
    # line period runs through them, so there is no Robot36 line
    rng = np.random.default_rng(3)
    f = np.full(20 * FS, 1500.0)
    t = 0.5
    while t < 19.5:
        f[int(t * FS):int((t + 0.009) * FS)] = 1200
        t += rng.uniform(0.11, 0.37)
    x = np.sin(2 * np.pi * np.cumsum(f) / FS)
    path = write_wav(tmp_path / "pulses.wav", 0.8 * x)
    with pytest.raises(SystemExit, match="Robot36"):
        cli.main(["decode", path, "-o", str(tmp_path / "x.png"), "--start-line", "0"])
