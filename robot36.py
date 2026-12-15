#!/usr/bin/env python3
"""robot36 - SSTV Robot36 decoder that copes with noise, damaged or missing
headers and cut recordings, and combines several receptions of one image.

Usage:
  robot36 analyze FULL_PASS.wav -o new_folder/
  robot36 combine REC1.wav REC2.wav ... -o new_folder/ [--noise F:START-END]
  robot36 decode REC.wav -o image.png [--noise F:START-END]

Input files are only read. Nothing is ever overwritten: output files and
folders must not exist yet.
Needs numpy, scipy, Pillow; ffmpeg for formats other than WAV.
"""

__version__ = "0.1.0"
import argparse
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter, median_filter
from scipy.signal import butter, hilbert, istft, sosfiltfilt, stft

# --- Robot36 -----------------------------------------------------------------
SYNC, PORCH, YSCAN, SEP, SEPP, CSCAN = 0.009, 0.003, 0.088, 0.0045, 0.0015, 0.044
LINE = SYNC + PORCH + YSCAN + SEP + SEPP + CSCAN  # 150 ms
W, H = 320, 240
VIS_ROBOT36 = 8
GATE_HZ = 150     # sync-pulse noise (Hz) below which a line is reliable
MIN_CORR = 0.50   # minimum similarity to call it "same image/position"
MIN_LINES = 40    # good lines in common needed to compare
MIN_GAP = 0.10    # how far the peak must exceed the typical similarity
MIN_SHARP = 0.05  # how far the peak exceeds offsets 4-10 lines away (narrow peak)
# Different images of one series share title and overlay graphics: they give a
# medium similarity with a broad peak. The same image gives a narrow peak.


def log(*a):
    print(*a, file=sys.stderr)


# --- audio and demodulation -------------------------------------------------
def read_audio(path):
    if path.lower().endswith(".wav"):
        fs, x = wavfile.read(path)
        x = x.astype(np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
    else:
        fs = 44100
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "s16le",
                              "-ac", "1", "-ar", str(fs), "-"],
                             check=True, capture_output=True).stdout
        x = np.frombuffer(raw, np.int16).astype(np.float32)
    x /= (np.max(np.abs(x)) or 1)
    return fs, x


GAIN_FLOOR = 0.25   # maximum attenuation of the noise subtraction
NPERSEG = 256       # spectrum window (samples): short, so edges are not smeared
MAX_CLICK = 0.002   # longest click (s) to be repaired


def noise_profile(fs, x):
    """Noise spectrum (from a stretch without transmission)."""
    _, _, N = stft(x, fs, nperseg=NPERSEG)
    return np.median(np.abs(N) ** 2, axis=1, keepdims=True).astype(np.float32)


def subtract_noise(fs, x, Pn):
    """Spectral subtraction (simple Wiener) of the noise profile."""
    _, _, S = stft(x, fs, nperseg=NPERSEG)
    G = np.maximum(1 - Pn / np.maximum(np.abs(S) ** 2, 1e-20), GAIN_FLOOR)
    _, y = istft(S * G, fs, nperseg=NPERSEG)
    y = y[:len(x)].astype(np.float32)
    return y / (np.max(np.abs(y)) or 1)


def demodulate(fs, x, clean=True):
    """Instantaneous frequency (Hz) per sample, with FM click removal."""
    lo, hi = (1050, 2450) if clean else (900, 2600)
    a = hilbert(sosfiltfilt(butter(6, [lo, hi], "band", fs=fs, output="sos"), x))
    f = np.diff(np.unwrap(np.angle(a))) * fs / (2 * np.pi)
    f = np.append(f, f[-1]).astype(np.float32)
    if clean:
        # click: the envelope collapses and the frequency jumps out of band
        env = np.abs(a)
        k = round(0.02 * fs)
        loc = median_filter(env[::8], size=max(3, k // 8), mode="nearest")
        loc = np.interp(np.arange(len(env)), np.arange(0, len(env), 8), loc)
        bad = (env < 0.35 * loc) | (f < 1000) | (f > 2500)
        bad = np.convolve(bad, np.ones(9), "same") > 0  # widen a little
        # short clicks only: long stretches without signal are left as they are
        e = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(np.int8), [0]])))
        for p, q in zip(e[::2], e[1::2]):
            if q - p > MAX_CLICK * fs:
                bad[p:q] = False
        if bad.any() and not bad.all():
            idx = np.arange(len(f))
            f[bad] = np.interp(idx[bad], idx[~bad], f[~bad])
    lp = 2600 if clean else 3000
    return sosfiltfilt(butter(4, lp, fs=fs, output="sos"),
                       np.clip(f, 500, 3500)).astype(np.float32)


# --- sync pulses and segments-----------------------------------------------
def sync_candidates(fs, f):
    n, g = round(SYNC * fs), round(0.003 * fs)
    low = np.concatenate([[0], np.cumsum(f < 1350)]).astype(np.float32)
    i = np.arange(g, len(f) - n - g)
    inside = (low[i + n] - low[i]) / n
    around = ((low[i] - low[i - g]) + (low[i + n + g] - low[i + n])) / (2 * g)
    score = np.zeros(len(f), np.float32)
    score[i] = inside - around
    cand, taken, sep = [], np.zeros(len(f), bool), round(0.1 * fs)
    for k in np.argsort(score)[::-1]:
        if score[k] < 0.6:
            break
        if not taken[k]:
            cand.append(k)
            taken[max(0, k - sep):k + sep] = True
    return np.sort(np.array(cand, dtype=np.int64))


def line_period(fs, cand):
    """Line period in samples (corrects the sound card clock error)."""
    best = (0, LINE * fs)
    tol = 0.0015 * fs
    for T in np.linspace(LINE * fs * 0.995, LINE * fs * 1.005, 401):
        d = np.abs(np.mod(cand[None, :] - cand[:, None] + T / 2, T) - T / 2)
        near = (np.abs(cand[None, :] - cand[:, None]) < 30 * T)
        cnt = ((d < tol) & near).sum(axis=1).max()
        if cnt > best[0]:
            best = (cnt, T)
    return best[1]


def segments(fs, cand, T, n_samples):
    """Groups of sync pulses with consistent phase: a cut in the audio changes
    the phase and starts a new segment. Returns (segments, line period)."""
    tol = 0.0015 * fs
    parent = list(range(len(cand)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            dt = cand[j] - cand[i]
            if dt > 30 * T:
                break
            if abs(dt - round(dt / T) * T) < tol:
                parent[root(j)] = root(i)
    groups = {}
    for i in range(len(cand)):
        groups.setdefault(root(i), []).append(cand[i])
    big = [np.array(g) for g in groups.values() if len(g) >= 6]
    # precise line period: common regression over all long groups
    num = den = 0.0
    for g in big:
        m = np.round((g - g[0]) / T)
        num += np.sum((m - m.mean()) * (g - g.mean()))
        den += np.sum((m - m.mean()) ** 2)
    if den > 0:
        T = num / den
    segs = []
    for g in big:
        m = np.round((g - g[0]) / T)
        t0 = np.mean(g - m * T)
        segs.append([t0, g[0], g[-1], len(g)])
    segs.sort(key=lambda s: s[1])
    merged = []
    for sg in segs:
        if merged:
            pv = merged[-1]
            d = sg[0] - pv[0]
            if sg[1] > pv[2] and abs(d - round(d / T) * T) < tol:
                pv[2], pv[3] = sg[2], pv[3] + sg[3]
                continue
        merged.append(sg)
    segs = merged
    # drop segments inside a larger one (noise that happens to line up)
    out = []
    for s in segs:
        if out and s[1] < out[-1][2] and s[3] < out[-1][3]:
            continue
        out.append(s)
    # boundaries: halfway between the last sync of one and the first of the next
    res = []
    for k, (t0, a, b, cnt) in enumerate(out):
        start = 0 if k == 0 else (out[k - 1][2] + a) / 2
        end = n_samples - LINE * fs if k == len(out) - 1 else (b + out[k + 1][1]) / 2
        m0 = int(np.ceil((start - t0) / T))
        m1 = int(np.floor((end - t0) / T))
        res.append(dict(t0=t0, m0=m0, m1=m1, n_sync=cnt))
    return res, T


# --- header and VIS ------------------------------------------------------------
def header(fs, f):
    """(header end in samples, VIS value or None), or (None, None)."""
    win = round(0.01 * fs)
    nb = len(f) // win
    blk = np.median(f[:nb * win].reshape(nb, win), axis=1)
    lead = np.abs(blk - 1900) < 60
    run = 0
    for k, v in enumerate(lead):
        run = run + 1 if v else 0
        if run >= 25:
            last = max(q for q in range(k, min(nb, k + 80)) if lead[q])
            vis0 = (last + 1) * win          # start of the start bit (1200 Hz)
            bit = round(0.03 * fs)
            bits = []
            for b in range(1, 9):
                s = f[vis0 + b * bit + bit // 4: vis0 + (b + 1) * bit - bit // 4]
                bits.append(int(np.median(s) < 1200) if len(s) else 0)
            vis = None
            if sum(bits) % 2 == 0 and any(bits):
                vis = sum(bit_ << i for i, bit_ in enumerate(bits[:7]))
            return vis0 + 10 * bit, vis
    return None, None


# --- line extraction ------------------------------------------------------------
def scan(fs, f, start, dur):
    edges = np.round(start + np.linspace(0, dur * fs, W + 1)).astype(np.int64)
    edges = np.clip(edges, 0, len(f) - 1)
    s = np.add.reduceat(f, edges[:-1])
    cnt = np.maximum(np.diff(edges), 1)
    s[np.diff(edges) == 0] = f[edges[:-1]][np.diff(edges) == 0]
    return s / np.where(np.diff(edges) == 0, 1, cnt)


def to_lum(fr):
    return np.clip((fr - 1500) / 3.1372549, 0, 255)


class Recording:
    def __init__(self, name, fs, x, clean=True, Pn=None):
        self.name = name
        self.noise_sub = False
        self._build(fs, x, clean)
        if clean and Pn is not None:
            # also try with noise subtraction and keep the better one
            plain = dict(self.__dict__)
            self._build(fs, subtract_noise(fs, x, Pn), clean)
            if self.quality() < Recording.quality_of(plain):
                self.__dict__ = plain
            else:
                self.noise_sub = True
                # the header reads better on the unprocessed audio
                if plain["hdr"] is not None:
                    self.hdr, self.vis = plain["hdr"], plain["vis"]
                    self._place_header()

    def quality(self):
        return Recording.quality_of(self.__dict__)

    @staticmethod
    def quality_of(d):
        n = np.concatenate([s["noise"] for s in d["segs"]])
        good = n[n < GATE_HZ]
        return (len(good) - (np.median(good) / 10 if len(good) else 0))

    def _build(self, fs, x, clean):
        f = demodulate(fs, x, clean)
        del x
        self.fs = fs
        self.start_s = 0.0
        cand = sync_candidates(fs, f)
        if len(cand) < 10:
            raise RuntimeError(f"{self.name}: too few sync pulses, does not look like Robot36")
        T = line_period(fs, cand)
        self.segs, T = segments(fs, cand, T, len(f))
        self.clock_ppm = (T / (LINE * fs) - 1) * 1e6
        self.hdr, self.vis = header(fs, f)
        sc = T / (LINE * fs)
        # lines: per segment, Y, C, separator, noise
        for s in self.segs:
            rows = []
            for m in range(s["m0"], s["m1"] + 1):
                t = s["t0"] + m * T
                y = to_lum(scan(fs, f, t + (SYNC + PORCH) * fs * sc, YSCAN * sc))
                c = to_lum(scan(fs, f, t + (SYNC + PORCH + YSCAN + SEP + SEPP) * fs * sc,
                                CSCAN * sc))
                a = int(t + (SYNC + PORCH + YSCAN) * fs * sc + 0.0005 * fs)
                sepf = float(np.median(f[a:a + round(0.0035 * fs)]))
                sy = f[int(t + 0.001 * fs):int(t + 0.008 * fs)]
                noise = float(np.std(sy)) if abs(np.median(sy) - 1200) < 100 else 400.0
                rows.append((y, c, sepf, noise, t))
            s["Y"] = np.array([r[0] for r in rows])
            s["C"] = np.array([r[1] for r in rows])
            s["sep"] = np.array([r[2] for r in rows])
            s["noise"] = np.array([r[3] for r in rows])
            s["t"] = np.array([r[4] for r in rows])
            s["base"] = None   # image line of the segment's first line
            # parity (0 = even line, R-Y) from the separator tone: majority vote
            votes = [(k + (1 if sp > 1900 else 0)) % 2 for k, sp in enumerate(s["sep"])
                     if s["noise"][k] < GATE_HZ
                     and (abs(sp - 1500) < 200 or abs(sp - 2300) < 200)]
            # needs a clear vote, otherwise parity is unknown
            s["par0"] = None
            if len(votes) >= 10 and abs(np.mean(votes) - 0.5) >= 0.2:
                s["par0"] = int(np.mean(votes) > 0.5)
        self.T = T
        self._place_header()

    def _place_header(self):
        T_ = self.T
        if self.hdr is not None:
            for s in self.segs:
                s["base"] = None
                if s["t"][0] - T_ <= self.hdr <= s["t"][-1] + T_:
                    k = int(np.argmin(np.abs(s["t"] - self.hdr)))
                    if s["par0"] is not None and (-k) % 2 != s["par0"]:
                        # header and separators disagree by one line:
                        # trust the separators, nearest line
                        k = k + 1 if abs(s["t"][min(k + 1, len(s["t"]) - 1)] - self.hdr) < \
                            abs(s["t"][max(k - 1, 0)] - self.hdr) else k - 1
                    s["base"] = -k
                    s["from_header"] = True

    def describe(self):
        vis = ("missing" if self.hdr is None else
               ("unreadable" if self.vis is None else
                f"{self.vis}{' (Robot36)' if self.vis == VIS_ROBOT36 else ' (NOT Robot36!)'}"))
        hdr = f"found at {self.hdr / self.fs:.2f}s" if self.hdr else "missing"
        out = [f"{self.name}: {'with' if self.noise_sub else 'without'} noise subtraction, "
               f"header {hdr}, VIS {vis}, clock error {self.clock_ppm:+.0f} ppm, "
               f"segments {len(self.segs)}"]
        for i, s in enumerate(self.segs):
            good = int((s["noise"] < GATE_HZ).sum())
            out.append(f"   segment {i}: {s['t'][0] / self.fs:6.2f}-{s['t'][-1] / self.fs:6.2f}s, "
                       f"{len(s['t'])} lines ({good} good)"
                       + (f", first image line {s['base']}" if s["base"] is not None else ""))
        return "\n".join(out)

    def chain_unplaced(self):
        """Segments without a position: continue from the previous/next one as if
        the cut had lost less than one line (minimal assumption)."""
        S = self.segs
        for _ in range(len(S)):
            for i, s in enumerate(S):
                if s["base"] is not None:
                    continue
                if i > 0 and S[i - 1]["base"] is not None:
                    p = S[i - 1]
                    gap = max(1, round((s["t"][0] - p["t"][-1]) / self.T))
                    s["base"] = p["base"] + len(p["t"]) - 1 + gap
                elif i + 1 < len(S) and S[i + 1]["base"] is not None:
                    q = S[i + 1]
                    gap = max(1, round((q["t"][0] - s["t"][-1]) / self.T))
                    s["base"] = q["base"] - gap - (len(s["t"]) - 1)
        for s in S:
            if s["base"] is None:
                s["base"] = 0


# --- images ------------------------------------------------------------------
class Canvas:
    """Accumulates lines (weighted 1/noise^2 mean) in image coordinates."""

    def __init__(self):
        self.Y = [[] for _ in range(H)]
        self.C = [[] for _ in range(H)]

    def add(self, seg, only_good=False):
        for k in range(len(seg["t"])):
            y = seg["base"] + k
            if 0 <= y < H and (not only_good or seg["noise"][k] < GATE_HZ):
                w = 1.0 / max(seg["noise"][k], 20.0) ** 2
                self.Y[y].append((seg["Y"][k], w, seg["noise"][k]))
                self.C[y].append((seg["C"][k], w, seg["noise"][k]))

    def planes(self):
        Y = np.full((H, W), np.nan); C = np.full((H, W), np.nan)
        N = np.full(H, np.inf)
        for y in range(H):
            for P, L in ((Y, self.Y[y]), (C, self.C[y])):
                if not L:
                    continue
                V = np.array([v for v, _, _ in L]); w = np.array([w for _, w, _ in L])
                if len(L) >= 3:   # drop values far from the median
                    med = np.median(V, axis=0)
                    ok = np.abs(V - med) <= 40
                    ww = w[:, None] * ok
                    P[y] = (V * ww).sum(0) / np.maximum(ww.sum(0), 1e-12)
                    P[y][ww.sum(0) == 0] = med[ww.sum(0) == 0]
                else:
                    P[y] = (V * w[:, None]).sum(0) / w.sum()
            if self.Y[y]:
                N[y] = 1.0 / np.sqrt(sum(1.0 / max(n, 20.0) ** 2 for _, _, n in self.Y[y]))
        return Y, C, N


TITLE_LINES = 30   # top lines often identical across a series (title, callsign)


def _edges(Y, valid):
    """Per-line edge strength, normalised (for correlations)."""
    Y = np.array(Y, dtype=float)
    ok = np.flatnonzero(valid)
    if len(ok) == 0:
        return np.zeros_like(Y)
    for k in range(len(Y)):          # missing lines: copy the nearest valid one
        if not valid[k]:
            Y[k] = Y[ok[np.argmin(np.abs(ok - k))]]
    A = gaussian_filter(median_filter(Y, size=3), 1.5)
    E = np.hypot(np.diff(A, axis=1, append=A[:, -1:]), np.diff(A, axis=0, append=A[-1:]))
    E -= E.mean(axis=1, keepdims=True)
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)


def correlate(segY, segN, refY, refN, offsets):
    """Similarity (median of per-line edge correlations) for each offset
    (= image line of the segment's first line). Returns
    (best, offset, lines, margin over typical, peak sharpness) or None."""
    Es = _edges(segY, segN < GATE_HZ)
    Er = _edges(refY, refN < GATE_HZ)
    good_s = segN < GATE_HZ
    good_r = (refN < GATE_HZ) & (np.arange(H) >= TITLE_LINES)
    scores = []
    for off in offsets:
        k = np.arange(len(Es))
        y = k + off
        m = (y >= 0) & (y < H)
        k, y = k[m], y[m]
        sel = good_s[k] & good_r[y]
        if sel.sum() < MIN_LINES:
            continue
        cc = np.einsum("ij,ij->i", Es[k[sel]], Er[y[sel]])
        scores.append((float(np.median(cc)), off, int(sel.sum())))
    if not scores:
        return None
    best = max(scores)
    typical = float(np.median([c for c, _, _ in scores]))
    near = [c for c, o, _ in scores if 4 <= abs(o - best[1]) <= 10]
    sharp = best[0] - max(near) if near else 0.0
    return (*best, best[0] - typical, sharp)


def place_by_sync_run(s):
    """Without a header: a transmission ends (or starts) abruptly, while a
    fading signal comes and goes gradually. If the good lines stop sharply,
    that point is line 239 (or line 0)."""
    good = (s["noise"] < GATE_HZ).astype(float)
    # main continuous run (ignore isolated "good" lines caused by noise)
    dens = np.convolve(good, np.ones(15) / 15, "same")
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (dens >= 0.5).astype(np.int8), [0]])))
    runs = list(zip(edges[::2], edges[1::2]))
    p, q = max(runs, key=lambda r: r[1] - r[0]) if runs else (0, len(good))
    g = np.flatnonzero(good[p:q]) + p
    if len(g) == 0:
        g = np.flatnonzero(good)
    first, last = g[0], g[-1]
    dens_end = good[max(0, last - 19):last + 1].mean()     # density at the end
    dens_start = good[first:first + 20].mean()            # and at the start
    if dens_end >= 0.8 and dens_end >= dens_start:
        return int(H - 1 - last), "from the sharp end of the transmission"
    if dens_start >= 0.8:
        return int(-first), "from the sharp start of the transmission"
    return int(round((H - 1) / 2 - (first + last) / 2)), "by centring the received lines"


def denoise(Y, C, N):
    """Image cleanup scaled to each line's noise."""
    have = ~np.isnan(Y[:, 0])
    Yf = np.where(np.isnan(Y), 0, Y)
    med = median_filter(Yf, size=3)
    sig = np.clip(np.where(np.isfinite(N), N, 400) / 3.137, 3, 120)[:, None]
    imp = np.abs(Yf - med) > np.maximum(3 * sig, 25)       # impulsive pixels
    Yf = np.where(imp, med, Yf)
    a = np.clip((sig - 14) / 30, 0, 0.8)                    # how much to smooth
    Yf = (1 - a) * Yf + a * gaussian_filter(median_filter(Yf, 3), 0.8)
    Yf[~have] = np.nan
    # chroma: R-Y on even lines, B-Y on odd lines, each at half resolution
    Cf = C.copy()
    for p in (0, 1):
        sub = C[p::2]
        ok = ~np.isnan(sub[:, 0])
        s = np.where(np.isnan(sub), 128, sub)
        s = gaussian_filter(median_filter(s, size=(3, 5)), (0.7, 1.5))
        s[~ok] = np.nan
        Cf[p::2] = s
    return Yf, Cf


def render(Y, C):
    img = np.zeros((H, W, 3))
    for y in range(H):
        e = y - y % 2
        cr, cb = C[e], C[e + 1]
        img[y, :, 0] = Y[y]
        img[y, :, 1] = cb
        img[y, :, 2] = cr
    img[:, :, 0] = np.nan_to_num(img[:, :, 0], nan=0)
    img[:, :, 1:] = np.nan_to_num(img[:, :, 1:], nan=128)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "YCbCr").convert("RGB")


def save(im, path, scale=1):
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    kw = {"quality": 95} if path.lower().endswith((".jpg", ".jpeg")) else {}
    im.save(path, **kw)


def build(segs, clean, only_good=False):
    cv = Canvas()
    for s in segs:
        cv.add(s, only_good)
    Y, C, N = cv.planes()
    if clean:
        Y, C = denoise(Y, C, N)
    return render(Y, C)


# --- commands ---------------------------------------------------------------
def parse_noise(spec):
    """'file.wav:START-END' (seconds) -> noise profile."""
    path, _, rng = spec.rpartition(":")
    if not path:
        sys.exit("--noise needs FILE:START-END, e.g. pass.wav:50-110")
    a, b = (float(v) for v in rng.split("-"))
    fs, x = read_audio(path)
    return fs, noise_profile(fs, x[int(a * fs):int(b * fs)])


def load(path, clean, noise):
    fs, x = read_audio(path)
    Pn = None
    if noise is not None:
        if noise[0] != fs:
            sys.exit("the noise profile has a different sample rate")
        Pn = noise[1]
    name = os.path.splitext(os.path.basename(path))[0]
    return Recording(name, fs, x, clean, Pn)


def check_new(path):
    if os.path.exists(path):
        sys.exit(f"{path} already exists: choose another name (nothing is overwritten)")


def cmd_decode(a):
    check_new(a.output)
    pul = not a.no_cleanup
    r = load(a.file, pul, parse_noise(a.noise) if a.noise else None)
    if r.hdr is None and a.start_line is not None:
        r.segs[0]["base"] = a.start_line
    r.chain_unplaced()
    log(r.describe())
    if r.hdr is None:
        log("Note: without a header the vertical position is an estimate "
            "(use --start-line or the 'combine' command).")
    save(build(r.segs, pul), a.output, a.scale)
    log(f"Saved {a.output}")


def combine(recs, outdir, pul, ext, scale):
    """Group by image, align, combine and save into outdir (must be new)."""
    for r in recs:
        log(r.describe())

    def ref_of(segs):
        cv = Canvas()
        for s in segs:
            cv.add(s, only_good=True)
        Y, _, N = cv.planes()
        return Y, N

    # 1) segments with a known position (from a header): one group per image
    groups = []
    for r in recs:
        for s in r.segs:
            if s["base"] is None:
                continue
            s["rec"] = r
            for g in groups:
                Y, N = ref_of(g)
                b = correlate(s["Y"], s["noise"], Y, N, [s["base"]])
                if b is None:
                    continue
                c = correlate(s["Y"], s["noise"], Y, N, range(-len(s["t"]), H))
                if c and abs(c[1] - s["base"]) <= 2 and c[0] >= MIN_CORR \
                        and c[3] >= MIN_GAP and c[4] >= MIN_SHARP:
                    g.append(s)
                    break
            else:
                groups.append([s])

    # 2) other segments: best group and position by correlation
    pending = [(r, s) for r in recs for s in r.segs if s["base"] is None]
    pending.sort(key=lambda rs: -int((rs[1]["noise"] < GATE_HZ).sum()))
    changed = True
    while pending and changed:
        changed = False
        for r, s in list(pending):
            best = None
            for gi, g in enumerate(groups):
                Y, N = ref_of(g)
                need = s["par0"]
                offs = [o for o in range(-len(s["t"]), H)
                        if need is None or (o % 2) == need]
                b = correlate(s["Y"], s["noise"], Y, N, offs)
                if b and (s.get("pos") is None or b[0] > s["pos"][0]):
                    s["pos"] = b      # best position even if not combinable
                if b and (best is None or b[0] > best[0]):
                    best = (b[0], b[1], b[2], gi, b[3], b[4])
            if best and best[0] >= MIN_CORR and best[4] >= MIN_GAP and best[5] >= MIN_SHARP:
                s["base"] = best[1]; s["rec"] = r
                gi = best[3]
                groups[gi].append(s)
                pending.remove((r, s)); changed = True
                log(f"{r.name} segment {r.segs.index(s)}: same image as group "
                    f"{gi + 1}, starts at line {best[1]} "
                    f"(similarity {best[0]:.2f}, margin {best[4]:.2f}, peak {best[5]:.2f}, "
                    f"over {best[2]} lines)")
    for r, s in pending:
        if (s["noise"] < GATE_HZ).sum() >= MIN_LINES:
            pos = s.get("pos")
            if pos and pos[0] >= 0.4 and pos[3] >= MIN_GAP:
                s["base"] = pos[1]
                how = ("from the overlay shared with the other images "
                       f"(similarity {pos[0]:.2f})")
            else:
                b0, how = place_by_sync_run(s)
                if s["par0"] is not None and b0 % 2 != s["par0"]:
                    b0 += 1
                s["base"] = b0
            s["rec"] = r
            groups.append([s])
            log(f"{r.name} segment {r.segs.index(s)}: different image from the others "
                f"(no sharp similarity peak); vertical position estimated {how}: "
                f"first line {s['base']}")
            continue
        log(f"{r.name} segment {r.segs.index(s)}: no reliable match (needs a header "
            f"or {MIN_LINES} good lines in common with a sharp peak): skipped")

    os.makedirs(outdir)
    multi = any(len({id(s["rec"]) for s in g}) > 1 for g in groups)
    for r in recs if multi else []:
        placed = [s for s in r.segs if s["base"] is not None]
        if placed:
            save(build(placed, pul), os.path.join(outdir, f"{r.name}_decoded.{ext}"), scale)
    for gi, g in enumerate(groups):
        names = []
        for s in g:
            if s["rec"].name not in names:
                names.append(s["rec"].name)
        tag = "+".join(n.rsplit("_", 1)[-1] for n in names)
        fn = (f"image{gi + 1}_combined_{tag}.{ext}" if len(names) > 1
              else f"image{gi + 1}_only_{tag}.{ext}")
        save(build(g, pul), os.path.join(outdir, fn), scale)
        log(f"Image {gi + 1}: from {', '.join(names)} -> {fn}")
    log(f"Results in {outdir}")


def cmd_combine(a):
    check_new(a.output)
    pul = not a.no_cleanup
    noise = parse_noise(a.noise) if a.noise else None
    combine([load(p, pul, noise) for p in a.file], a.output, pul, a.format, a.scale)


def find_transmissions(fs, x):
    """Transmissions in a long file: stretches of phase-consistent sync pulses."""
    chunk, spans = 60 * fs, []
    for c0 in range(0, len(x), chunk - 2 * fs):
        f = demodulate(fs, x[c0:c0 + chunk], True)
        cand = sync_candidates(fs, f)
        if len(cand) < 10:
            continue
        T = line_period(fs, cand)
        segs_, T = segments(fs, cand, T, len(f))
        for g in segs_:
            if g["n_sync"] >= 15:
                spans.append([c0 + g["t0"] + g["m0"] * T, c0 + g["t0"] + g["m1"] * T])
    spans.sort()
    merged = []
    for a, b in spans:   # merge nearby stretches (same transmission)
        if merged and a < merged[-1][1] + 10 * fs:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    # margin: 3 s before (header), 1 s after
    out = []
    for a, b in merged:
        a, b = max(0, int(a - 3 * fs)), min(len(x), int(b + 1 * fs))
        out.append((a, b))
    return out


def cmd_analyze(a):
    check_new(a.output)
    pul = not a.no_cleanup
    fs, x = read_audio(a.file)
    tx = find_transmissions(fs, x)
    if not tx:
        sys.exit("no Robot36 transmission found")
    log("Transmissions found: " + ", ".join(f"{p / fs:.0f}-{q / fs:.0f}s" for p, q in tx))
    noise = None
    if pul:
        if a.noise:
            noise = parse_noise(a.noise)[1]
        else:   # stretches at least 5 s away from transmissions
            quiet = np.ones(len(x), bool)
            for p, q in tx:
                quiet[max(0, p - 5 * fs):q + 5 * fs] = False
            # contiguous stretches (scattered samples would distort the spectrum)
            edges = np.flatnonzero(np.diff(np.concatenate([[0], quiet.astype(np.int8), [0]])))
            runs = [(p, q) for p, q in zip(edges[::2], edges[1::2]) if q - p >= 2 * fs]
            total = sum(q - p for p, q in runs)
            if total >= 5 * fs:
                Ps, used = [], 0
                for p, q in runs:
                    q = min(q, p + 90 * fs - used)
                    Ps.append((noise_profile(fs, x[p:q]), q - p))
                    used += q - p
                    if used >= 90 * fs:
                        break
                noise = sum(P * n for P, n in Ps) / sum(n for _, n in Ps)
                log(f"Noise profile from {used / fs:.0f}s without transmissions "
                    f"({total / fs:.0f}s available)")
            else:
                log("No noise-only stretch long enough: no noise subtraction")
    base = os.path.splitext(os.path.basename(a.file))[0]
    recs = []
    for k, (p, q) in enumerate(tx):
        r = Recording(f"{base}_tx{k + 1}_{p / fs:.0f}s", fs, x[p:q], pul, noise)
        recs.append(r)
    combine(recs, a.output, pul, a.format, a.scale)


def main():
    ap = argparse.ArgumentParser(prog="robot36", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode", help="decode one recording")
    d.add_argument("file")
    d.add_argument("-o", "--output", required=True, help="image file (.png or .jpg)")
    d.add_argument("--start-line", type=int,
                   help="image line the recording starts at, when the header is missing")
    c = sub.add_parser("combine", help="align and combine several recordings")
    c.add_argument("file", nargs="+")
    z = sub.add_parser("analyze", help="long file: find transmissions and noise, "
                                       "decode, combine receptions of the same image")
    z.add_argument("file")
    for p in (c, z):
        p.add_argument("-o", "--output", required=True, help="new folder for the results")
        p.add_argument("--format", default="png", choices=["png", "jpg"])
    for p in (d, c, z):
        p.add_argument("--no-cleanup", action="store_true",
                       help="no noise subtraction, click removal or image cleanup")
        p.add_argument("--noise", metavar="FILE:START-END",
                       help="noise-only stretch (seconds) to subtract, e.g. pass.wav:50-110")
        p.add_argument("--scale", type=int, default=1, help="pixel upscaling (e.g. 3)")
    a = ap.parse_args()
    {"decode": cmd_decode, "combine": cmd_combine, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
