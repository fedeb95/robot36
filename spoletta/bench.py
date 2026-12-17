"""Known-image test bench: encode a test pattern as Robot36, add real noise,
decode and measure how close the result is to the original."""

import os
import sys

import numpy as np
from PIL import Image, ImageDraw

from . import __version__
from .core import (CLEANUPS, CSCAN, H, HZ_PER_LEVEL, PORCH, REPORT, SEP, SEPP, SYNC,
                   VIS_ROBOT36, W, YSCAN, Recording, build, check_new, log, parse_noise,
                   save)


def test_pattern():
    """Built-in reference image: grey steps, colour bars, fine lines, ramp, text."""
    im = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(im)
    for i in range(8):                                   # grey steps
        v = round(i * 255 / 7)
        d.rectangle([i * 40, 0, i * 40 + 39, 59], fill=(v, v, v))
    bars = [(255, 255, 255), (255, 255, 0), (0, 255, 255), (0, 255, 0),
            (255, 0, 255), (255, 0, 0), (0, 0, 255), (0, 0, 0)]
    for i, c in enumerate(bars):                         # colour bars
        d.rectangle([i * 40, 60, i * 40 + 39, 119], fill=c)
    for i, wdt in enumerate((2, 3, 4, 6, 8, 12)):        # vertical lines, finer to coarser
        x0 = i * 53
        for x in range(x0, x0 + 50, 2 * wdt):
            d.rectangle([x, 120, x + wdt - 1, 169], fill=(255, 255, 255))
    for x in range(W):                                   # horizontal ramp
        v = round(x * 255 / (W - 1))
        d.line([x, 170, x, 199], fill=(v, v, v))
    d.text((8, 208), "ROBOT36 BENCH 0123456789", fill=(255, 255, 255))
    d.text((8, 224), "THE QUICK BROWN FOX", fill=(255, 255, 0))
    return im


def encode(im, fs):
    """Robot36 audio (with header) for a 320x240 RGB image, and its YCbCr planes."""
    ycc = np.asarray(im.convert("RGB").resize((W, H)).convert("YCbCr"), dtype=float)
    seq = [(1900, 0.3), (1200, 0.01), (1900, 0.3), (1200, 0.03)]
    for i in range(7):
        seq.append((1100 if (VIS_ROBOT36 >> i) & 1 else 1300, 0.03))
    seq.append((1100 if bin(VIS_ROBOT36).count("1") % 2 else 1300, 0.03))   # even parity
    seq.append((1200, 0.03))
    freq = []

    def tone(hz, dur):
        freq.append(np.full(int(round(dur * fs)), float(hz)))

    def pixels(vals, dur):
        n = int(round(dur * fs))
        idx = np.minimum(np.arange(n) * len(vals) // n, len(vals) - 1)
        freq.append(1500 + vals[idx] * HZ_PER_LEVEL)

    tone(1900, 0.5)
    for hz, dur in seq:
        tone(hz, dur)
    for y in range(H):
        tone(1200, SYNC); tone(1500, PORCH)
        pixels(ycc[y, :, 0], YSCAN)
        even = y % 2 == 0
        tone(1500 if even else 2300, SEP); tone(1900, SEPP)
        pixels(ycc[y, :, 2] if even else ycc[y, :, 1], CSCAN)   # R-Y even, B-Y odd
    tone(1900, 0.5)
    f = np.concatenate(freq)
    return (0.5 * np.sin(2 * np.pi * np.cumsum(f) / fs)).astype(np.float32), ycc


# rows of the built-in pattern: flat areas (steps, bars, ramp) and details (lines, text)
FLAT_ROWS = np.r_[4:56, 64:116, 174:196]
DETAIL_ROWS = np.r_[120:170, 204:240]


def psnr(a, b):
    e = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 99.0 if e == 0 else 10 * np.log10(255 ** 2 / e)


def run(a):
    if a.output:
        check_new(a.output)
    fs, Pn, nx = parse_noise(a.noise)
    if len(nx) < fs:
        sys.exit("the noise stretch must be at least 1 s long")
    ref = Image.open(a.image).convert("RGB").resize((W, H)) if a.image else test_pattern()
    clean, ycc = encode(ref, fs)
    noise = np.resize(nx, len(clean))
    noise = noise / np.std(noise) * np.std(clean)
    modes = [("none", frozenset()), ("clicks", frozenset({"clicks"})),
             ("noise", frozenset({"noise"})), ("image", frozenset({"image"})),
             ("all", frozenset(CLEANUPS))]
    if a.output:
        os.makedirs(a.output)
        ref.save(os.path.join(a.output, "reference.png"))
    log(f"spoletta {__version__} bench: known image + real noise from {a.noise}")
    log("PSNR = closeness of the decoded image to the known one, in dB (higher is better):")
    log("  all = whole image (RGB); flat = steps, bars and ramp (mostly noise);")
    log("  detail = fine lines and text (mostly sharpness). Luminance only for flat/detail.")
    log("noise/edge = what the quality report measures on the sync pulses.")
    builtin = not a.image
    log(f"{'level':>5} {'cleanup':>7} {'all':>5} "
        + (f"{'flat':>5} {'detail':>6} " if builtin else "")
        + f"{'noise':>6} {'edge px':>7} {'lines':>5}")
    for lvl in a.levels:
        x = clean + lvl * noise
        x = (x / np.max(np.abs(x))).astype(np.float32)
        for name, cl in modes:
            try:
                r = Recording(f"bench_{lvl}_{name}", fs, x, cl, Pn)
            except RuntimeError:
                log(f"{lvl:5.2f} {name:>7}  not decodable")
                continue
            r.chain_unplaced()
            im, mask, st = build(r.segs, cl)
            Y = np.asarray(im.convert("YCbCr"), dtype=float)[:, :, 0]
            m = r.metrics or {"noise": float("nan"), "edge": float("nan")}
            log(f"{lvl:5.2f} {name:>7} {psnr(np.asarray(im), np.asarray(ref)):5.1f} "
                + (f"{psnr(Y[FLAT_ROWS], ycc[FLAT_ROWS, :, 0]):5.1f} "
                   f"{psnr(Y[DETAIL_ROWS], ycc[DETAIL_ROWS, :, 0]):6.1f} " if builtin else "")
                + f"{m['noise']:6.1f} {m['edge']:7.1f} {st['lines']:5d}")
            if a.output:
                save(im, os.path.join(a.output, f"level{lvl}_{name}.png"), 1, mask)
    if a.output:
        with open(os.path.join(a.output, "report.txt"), "w") as fh:
            fh.write("\n".join(REPORT) + "\n")
        log(f"Results in {a.output}")

