"""Spoletta core: Robot36 decoding of weak recordings.

By default it only decodes: every pixel comes from the received signal, and
nothing is repaired, interpolated or smoothed. Cleanups are opt-in and their
effect is measured and reported.
"""

import os
import subprocess
import sys
import warnings

import numpy as np
from PIL import Image
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter, median_filter
from scipy.signal import butter, hilbert, istft, sosfiltfilt, stft

from . import __version__


# --- Robot36 -----------------------------------------------------------------
SYNC, PORCH, YSCAN, SEP, SEPP, CSCAN = 0.009, 0.003, 0.088, 0.0045, 0.0015, 0.044
LINE = SYNC + PORCH + YSCAN + SEP + SEPP + CSCAN  # 150 ms
W, H = 320, 240
VIS_ROBOT36 = 8
HZ_PER_LEVEL = 3.1372549  # 800 Hz (1500-2300) over 255 levels
PIXEL_S = YSCAN / W       # duration of one luminance pixel
GATE_HZ = 150     # sync-pulse noise (Hz) below which a line is reliable
MIN_CORR = 0.50   # minimum similarity to call it "same image/position"
MIN_LINES = 40    # good lines in common needed to compare
MIN_KEEP = 10     # good lines for a segment of its own (weak, position estimated)
MIN_GAP = 0.10    # how far the peak must exceed the typical similarity
MIN_SHARP = 0.05  # how far the peak exceeds offsets 4-10 lines away (narrow peak)
MAX_LINES_BEFORE_HEADER = 10  # good lines allowed before a header (noise lining up)
MIN_SEG_SYNCS = 12  # phase-consistent sync pulses needed for a segment (1.8 s)
# Different images of one series share title and overlay graphics: they give a
# medium similarity with a broad peak. The same image gives a narrow peak.

CLEANUPS = ("clicks", "noise", "image")
REPORT = []        # every log line of the current run: saved as report.txt
LOG_HOOKS = []     # extra receivers of log lines (e.g. the application window)


def log(*a):
    msg = " ".join(str(v) for v in a)
    REPORT.append(msg)
    if sys.stderr is not None:     # None in windowed builds without a console
        print(msg, file=sys.stderr)
    for h in LOG_HOOKS:
        h(msg)


def reset_report():
    REPORT.clear()


class Cancelled(Exception):
    """Raised by a progress callback to stop a running analysis."""


# --- audio and demodulation --------------------------------------------------
def read_audio(path):
    """Mono float32 samples normalised to 1, and the sample rate.
    WAV through scipy, other formats through soundfile (FLAC, OGG, MP3...),
    ffmpeg as a last resort."""
    x = fs = None
    if path.lower().endswith(".wav"):
        try:
            with warnings.catch_warnings():   # bext, LIST...: chunks that are not audio
                warnings.simplefilter("ignore", wavfile.WavFileWarning)
                try:      # mapped, not copied: only the float copy below takes memory
                    fs, x = wavfile.read(path, mmap=True)
                except ValueError:
                    fs, x = wavfile.read(path)
        except Exception:
            x = None
    if x is None:
        try:
            import soundfile
            x, fs = soundfile.read(path, dtype="float32", always_2d=False)
        except Exception:
            x = None
    if x is None:
        fs = 44100
        try:
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "s16le",
                                  "-ac", "1", "-ar", str(fs), "-"],
                                 check=True, capture_output=True).stdout
        except (OSError, subprocess.CalledProcessError):
            raise RuntimeError(f"cannot read {path}: unsupported audio format")
        x = np.frombuffer(raw, np.int16)
    if x.ndim > 1:
        x = x.mean(axis=1, dtype=np.float32)
    if isinstance(x, np.memmap) or x.dtype != np.float32:
        x = np.array(x, dtype=np.float32)   # a copy: the file is no longer mapped
    x /= (np.max(np.abs(x)) or 1)
    return fs, x


BAND = (900, 2450)  # audio band kept before demodulation (Robot36 uses 1100-2300 Hz)
HEADER_BAND = (1050, 2450)  # band used only to find the header and read the VIS
LOWPASS = 3000      # smoothing of the instantaneous frequency
GAIN_FLOOR = 0.25   # maximum attenuation of the noise subtraction
NPERSEG = 256       # spectrum window (samples): short, so edges are not smeared
MAX_CLICK = 0.002   # longest click (s) to be repaired


def noise_profile(fs, x):
    """Noise spectrum (from a stretch without transmission)."""
    _, _, N = stft(x, fs, nperseg=NPERSEG)
    return np.median(np.abs(N) ** 2, axis=1, keepdims=True).astype(np.float32)


def subtract_noise(fs, x, Pn):
    """Cleanup 'noise': spectral subtraction (simple Wiener) of the noise profile."""
    _, _, S = stft(x, fs, nperseg=NPERSEG)
    G = np.maximum(1 - Pn / np.maximum(np.abs(S) ** 2, 1e-20), GAIN_FLOOR)
    _, y = istft(S * G, fs, nperseg=NPERSEG)
    y = y[:len(x)].astype(np.float32)
    return y / (np.max(np.abs(y)) or 1)


def demodulate(fs, x, clicks=False, band=None):
    """Instantaneous frequency (Hz) per sample, and the mask of samples that
    were reconstructed (all False unless the 'clicks' cleanup is on).

    The plain path is band-pass filter, FM demodulation and low-pass filter:
    linear filtering, no sample is replaced.

    The whole input is demodulated at once: in blocks, the phase in the
    noise-only stretches (where it is undefined) comes out differently and
    the decoded images change."""
    a = hilbert(sosfiltfilt(butter(6, band or BAND, "band", fs=fs, output="sos"), x))
    env = np.abs(a) if clicks else None
    ph = np.angle(a)
    del a                   # the analytic signal is the largest array: let it go early
    f = np.diff(np.unwrap(ph)) * fs / (2 * np.pi)
    del ph
    f = np.append(f, f[-1]).astype(np.float32)
    bad = np.zeros(len(f), bool)
    if clicks:
        # click: the envelope collapses AND the frequency jumps out of band
        # (either one alone also fires on real sharp edges, e.g. white text)
        k = round(0.02 * fs)
        loc = median_filter(env[::8], size=max(3, k // 8), mode="nearest")
        loc = np.interp(np.arange(len(env)), np.arange(0, len(env), 8), loc)
        bad = (env < 0.35 * loc) & ((f < 1000) | (f > 2500))
        bad = np.convolve(bad, np.ones(9), "same") > 0  # widen a little
        # short clicks only: long stretches without signal are left as they are
        e = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(np.int8), [0]])))
        for p, q in zip(e[::2], e[1::2]):
            if q - p > MAX_CLICK * fs:
                bad[p:q] = False
        if bad.any() and not bad.all():
            idx = np.arange(len(f))
            f[bad] = np.interp(idx[bad], idx[~bad], f[~bad])
    # the clip only limits impossible values (far outside 1100-2300 Hz) so
    # that a single spike does not spread through the low-pass filter
    f = sosfiltfilt(butter(4, LOWPASS, fs=fs, output="sos"), np.clip(f, 500, 3500))
    return f.astype(np.float32), bad


# --- sync pulses and segments ------------------------------------------------
def sync_candidates(fs, f):
    n, g = round(SYNC * fs), round(0.003 * fs)
    low = np.concatenate([[0], np.cumsum(f < 1350)]).astype(np.float32)
    # for every i in g .. len(f)-n-g-1; slices, not index arrays (memory)
    L = len(f)
    inside = (low[g + n:L - g] - low[g:L - n - g]) / n
    around = ((low[g:L - n - g] - low[:L - n - 2 * g])
              + (low[2 * g + n:L] - low[g + n:L - g])) / (2 * g)
    score = np.zeros(L, np.float32)
    score[g:L - n - g] = inside - around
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
    # a real segment needs at least MIN_SEG_SYNCS phase-consistent pulses: smaller
    # groups are noise that happens to line up (they would cut real segments short)
    big = [np.array(g) for g in groups.values() if len(g) >= MIN_SEG_SYNCS]
    if not big:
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
        res.append(dict(t0=t0, m0=m0, m1=m1, n_sync=cnt, first=a, last=b))
    return res, T


# --- header and VIS ----------------------------------------------------------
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
            # end of the leader: follow the 1900 Hz tone through the short
            # 1200 Hz break (and any longer leader), until the VIS bits start
            last, gap, q = k, 0, k
            while q + 1 < nb and q - k < 300 and gap <= 3:
                q += 1
                if lead[q]:
                    last, gap = q, 0
                else:
                    gap += 1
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


# --- line extraction ---------------------------------------------------------
def prefix_sum(f):
    """Cumulative sum of f with a leading 0, for scan(): computed once per
    signal, not once per line (that was most of the decoding time)."""
    return np.concatenate([[0.0], np.cumsum(f, dtype=np.float64)])


def scan(fs, cs, start, dur):
    """Mean of a signal over each of the W pixel windows of a scan; cs is the
    signal's prefix_sum."""
    n = len(cs) - 1
    edges = np.round(start + np.linspace(0, dur * fs, W + 1)).astype(np.int64)
    edges = np.clip(edges, 0, n - 1)
    a, b = edges[:-1], np.maximum(edges[1:], edges[:-1] + 1)
    b = np.minimum(b, n)
    return (cs[b] - cs[a]) / np.maximum(b - a, 1)


def to_lum(fr):
    return np.clip((fr - 1500) / HZ_PER_LEVEL, 0, 255)


def signal_metrics(fs, f, segs, T):
    """Measured on the parts of every line whose value is known in advance:
    noise = RMS deviation from 1200 Hz inside the sync pulse (in grey levels
    out of 255), and the same as a signal-to-noise ratio of the picture
    (snr = 20 log10(255 / noise), in dB); edge = 10-90% width of the
    1200->1500 Hz step at the end of the sync pulse (in pixels); offset =
    median shift of the sync tone from 1200 Hz (tuning or sound card).
    Uses the good lines only."""
    sc = T / (LINE * fs)
    err, prof, off = [], [], []
    for s in segs:
        for k, t in enumerate(s["t"]):
            if s["noise"][k] >= GATE_HZ:
                continue
            a, b = int(t + 0.001 * fs), int(t + 0.008 * fs)
            err.append(np.mean((f[a:b] - 1200.0) ** 2))
            off.append(np.median(f[a:b]) - 1200.0)
            c = int(round(t + SYNC * fs * sc))
            if c - int(0.002 * fs) >= 0 and c + int(0.003 * fs) <= len(f):
                prof.append(f[c - int(0.002 * fs):c + int(0.003 * fs)])
    if len(err) < 10:
        return None
    P = (np.mean(prof, axis=0) - 1200.0) / 300.0
    edge = (np.argmax(P > 0.9) - np.argmax(P > 0.1)) / fs / PIXEL_S
    noise = float(np.sqrt(np.median(err)) / HZ_PER_LEVEL)
    return dict(noise=noise, snr=snr_db(noise), edge=float(edge), good=len(err),
                offset=float(np.median(off)))


def snr_db(noise_levels):
    """Signal-to-noise ratio of the picture: full scale (255) over the noise."""
    return float(20 * np.log10(255 / max(noise_levels, 1e-3)))


def longest_good_run(segs):
    """Longest stretch of good lines (a single isolated bad line does not end
    it): how long the signal held."""
    best = 0
    for s in segs:
        g = s["noise"] < GATE_HZ
        run = 0
        for k in range(len(g)):
            if g[k] or (0 < k < len(g) - 1 and g[k - 1] and g[k + 1]):
                run += 1
                best = max(best, run)
            else:
                run = 0
    return best


class Recording:
    def __init__(self, name, fs, x, cleanup=frozenset(), Pn=None, offset=0):
        self.name = name
        self.fs = fs
        self.offset = offset   # position (samples) of x inside the source file
        self.cleanup = set(cleanup)
        f_plain, _ = demodulate(fs, x, False)
        if self.cleanup & {"clicks", "noise"}:
            xx = subtract_noise(fs, x, Pn) if ("noise" in self.cleanup and Pn is not None) else x
            f, rep = demodulate(fs, xx, "clicks" in self.cleanup)
        else:
            f, rep = f_plain, np.zeros(len(f_plain), bool)
        self.noise_applied = "noise" in self.cleanup and Pn is not None
        self.f = f             # demodulated frequency the image was built from
        self._build(fs, f, rep.astype(np.float32))
        # the header (timing and VIS code only, no pixels) reads from its own
        # demodulation with a slightly narrower band, which finds it more reliably
        self.hdr, self.vis = header(fs, demodulate(fs, x, False, HEADER_BAND)[0])
        self._place_header()
        self.metrics = signal_metrics(fs, f, self.segs, self.T)
        self.metrics_plain = (signal_metrics(fs, f_plain, self.segs, self.T)
                              if f is not f_plain else None)
        lines = sum(len(s["t"]) for s in self.segs)
        self.reconstructed = float(np.mean(np.concatenate([s["R"].ravel() for s in self.segs]))) \
            if lines else 0.0

    def _build(self, fs, f, rep):
        cand = sync_candidates(fs, f)
        if len(cand) < 10:
            raise RuntimeError(f"{self.name}: too few sync pulses, does not look like Robot36")
        T = line_period(fs, cand)
        self.segs, T = segments(fs, cand, T, len(f))
        self.clock_ppm = (T / (LINE * fs) - 1) * 1e6
        sc = T / (LINE * fs)
        # lines: per segment, Y, C, separator, noise, reconstructed fraction
        cs_f = prefix_sum(f)
        cs_rep = prefix_sum(rep) if rep.any() else None    # None: nothing reconstructed
        for s in self.segs:
            rows = []
            for m in range(s["m0"], s["m1"] + 1):
                t = s["t0"] + m * T
                ys = t + (SYNC + PORCH) * fs * sc
                y = to_lum(scan(fs, cs_f, ys, YSCAN * sc))
                rr = scan(fs, cs_rep, ys, YSCAN * sc) if cs_rep is not None else np.zeros(W)
                c = to_lum(scan(fs, cs_f, t + (SYNC + PORCH + YSCAN + SEP + SEPP) * fs * sc,
                                CSCAN * sc))
                a = int(t + (SYNC + PORCH + YSCAN) * fs * sc + 0.0005 * fs)
                sepf = float(np.median(f[a:a + round(0.0035 * fs)]))
                sy = f[int(t + 0.001 * fs):int(t + 0.008 * fs)]
                noise = float(np.std(sy)) if abs(np.median(sy) - 1200) < 100 else 400.0
                rows.append((y, c, sepf, noise, t, rr))
            s["Y"] = np.array([r[0] for r in rows])
            s["C"] = np.array([r[1] for r in rows])
            s["sep"] = np.array([r[2] for r in rows])
            s["noise"] = np.array([r[3] for r in rows])
            s["t"] = np.array([r[4] for r in rows])
            s["R"] = np.array([r[5] for r in rows])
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

    def _place_header(self):
        T_ = self.T
        self.hdr_ignored = None
        if self.hdr is not None:
            # a header starts the image: if good image lines come before it,
            # it is a tone that only looks like a header (e.g. after the image)
            for s in self.segs:
                if s["t"][0] - T_ <= self.hdr <= s["t"][-1] + T_:
                    k = int(np.argmin(np.abs(s["t"] - self.hdr)))
                    if (s["noise"][:k] < GATE_HZ).sum() > MAX_LINES_BEFORE_HEADER:
                        self.hdr_ignored, self.hdr, self.vis = self.hdr, None, None
                        break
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
        if self.hdr_ignored:
            hdr += (f" (a header-like tone at {self.hdr_ignored / self.fs:.2f}s was ignored: "
                    "image lines come before it)")
        out = [f"{self.name}: header {hdr}, VIS {vis}, clock error {self.clock_ppm:+.0f} ppm, "
               f"segments {len(self.segs)}"]
        out.append("   quality: " + quality_text(self))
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


def quality_text(r):
    m, p = r.metrics, r.metrics_plain
    if m is None:
        return "not measurable (fewer than 10 good lines)"
    total = sum(len(s["t"]) for s in r.segs)
    txt = (f"noise {m['noise']:.1f}/255 (SNR {m['snr']:.1f} dB), edge {m['edge']:.1f} px, "
           f"{m['good']} good lines of {total} (longest good stretch "
           f"{longest_good_run(r.segs)}), "
           f"tone offset {m['offset']:+.0f} Hz")
    used = [c for c in ("clicks", "noise") if c in r.cleanup]
    if "noise" in r.cleanup and not r.noise_applied:
        used.remove("noise")
        txt += " (noise cleanup requested but no noise profile available)"
    if p is not None and used:
        txt += (f"; without cleanup: noise {p['noise']:.1f}/255, edge {p['edge']:.1f} px"
                f"; signal cleanups: {', '.join(used)}")
    if r.reconstructed > 0:
        txt += f"; reconstructed samples {100 * r.reconstructed:.1f}% of all scanned lines"
    return txt


# --- images ------------------------------------------------------------------
class Canvas:
    """Accumulates lines (weighted 1/noise^2 mean) in image coordinates."""

    def __init__(self):
        self.L = [[] for _ in range(H)]

    def add(self, seg, only_good=False):
        for k in range(len(seg["t"])):
            y = seg["base"] + k
            if 0 <= y < H and (not only_good or seg["noise"][k] < GATE_HZ):
                self.L[y].append((seg["Y"][k], seg["C"][k], seg["R"][k], seg["noise"][k]))

    def planes(self):
        Y = np.full((H, W), np.nan); C = np.full((H, W), np.nan)
        R = np.zeros((H, W)); N = np.full(H, np.inf)
        for y in range(H):
            L = self.L[y]
            if not L:
                continue
            w = np.array([1.0 / max(n, 20.0) ** 2 for *_, n in L])
            for idx, P in ((0, Y), (1, C)):
                V = np.array([e[idx] for e in L])
                if len(L) >= 3:   # drop values far from the median
                    med = np.median(V, axis=0)
                    ww = w[:, None] * (np.abs(V - med) <= 40)
                    P[y] = (V * ww).sum(0) / np.maximum(ww.sum(0), 1e-12)
                    P[y][ww.sum(0) == 0] = med[ww.sum(0) == 0]
                else:
                    P[y] = (V * w[:, None]).sum(0) / w.sum()
            R[y] = (np.array([e[2] for e in L]) * w[:, None]).sum(0) / w.sum()
            N[y] = 1.0 / np.sqrt(w.sum())
        return Y, C, R, N


TITLE_LINES = 30   # top lines often identical across a series (title, callsign)


def _edges(Y, valid):
    """Per-line edge strength, normalised (only for correlations, never output)."""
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
    """Cleanup 'image': smoothing scaled to each line's noise, median
    replacement of impulsive pixels, smoothed colour. Returns the cleaned
    planes, the mask of replaced pixels and the smoothing weight per line."""
    have = ~np.isnan(Y[:, 0])
    Yf = np.where(np.isnan(Y), 0, Y)
    med = median_filter(Yf, size=3)
    sig = np.clip(np.where(np.isfinite(N), N, 400) / HZ_PER_LEVEL, 3, 120)[:, None]
    thr = np.maximum(3 * sig, 25)
    # impulsive pixel: far from the 3x3 median AND isolated both horizontally and
    # vertically (the stroke of a letter continues in at least one direction)
    hn = (np.roll(Yf, 1, 1) + np.roll(Yf, -1, 1)) / 2
    vn = (np.roll(Yf, 1, 0) + np.roll(Yf, -1, 0)) / 2
    imp = ((np.abs(Yf - med) > thr) & (np.abs(Yf - hn) > thr) & (np.abs(Yf - vn) > thr)
           & have[:, None])
    Yf = np.where(imp, med, Yf)
    a = np.clip((sig - 14) / 30, 0, 0.8)                                 # how much to smooth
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
    return Yf, Cf, imp, np.where(have, a[:, 0], 0.0)


def render(Y, C):
    img = np.zeros((H, W, 3))
    for y in range(H):
        e = y - y % 2
        cr, cb = C[e], C[e + 1]
        img[y, :, 0] = Y[y]
        img[y, :, 1] = cb
        img[y, :, 2] = cr
    img[:, :, 0] = np.nan_to_num(img[:, :, 0], nan=0)       # missing line: black
    img[:, :, 1:] = np.nan_to_num(img[:, :, 1:], nan=128)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "YCbCr").convert("RGB")


def build(segs, cleanup, only_good=False):
    """Image from placed segments. Returns (image, mask or None, stats)."""
    cv = Canvas()
    for s in segs:
        cv.add(s, only_good)
    Y, C, R, N = cv.planes()
    have = ~np.isnan(Y[:, 0])
    imp = np.zeros((H, W), bool); alpha = np.zeros(H)
    if "image" in cleanup:
        Y, C, imp, alpha = denoise(Y, C, N)
    # noise of each image line: sync-pulse noise of its receptions, combined
    ncomb = np.full(H, np.nan)
    for y, L in enumerate(cv.L):
        if L:
            ncomb[y] = 1 / np.sqrt(sum(1 / max(e[3], 1.0) ** 2 for e in L))
    recv = ~np.isnan(ncomb)
    stats = dict(lines=int(have.sum()),
                 good=int((ncomb[recv] < GATE_HZ).sum()),
                 snr=snr_db(np.median(ncomb[recv]) / HZ_PER_LEVEL) if recv.any() else None,
                 receptions=len({id(s.get("rec")) for s in segs}),
                 from_header=any(s.get("from_header") for s in segs),
                 reconstructed=float((R[have] > 0).mean()) if have.any() else 0.0,
                 replaced=float(imp[have].mean()) if have.any() else 0.0,
                 smoothing=float(alpha[have].mean()) if have.any() else 0.0)
    mask = None
    if cleanup:
        # black: received and untouched; grey: smoothed (brighter = more);
        # red: reconstructed click; yellow: replaced pixel; blue: line not received
        m = np.zeros((H, W, 3), np.uint8)
        m[:, :, :] = (alpha * 200).astype(np.uint8)[:, None, None]
        m[R > 0] = (255, 0, 0)
        m[imp] = (255, 220, 0)
        m[~have] = (0, 0, 140)
        mask = Image.fromarray(m, "RGB")
    return render(Y, C), mask, stats


def stats_text(st):
    snr = f", SNR {st['snr']:.1f} dB" if st.get("snr") is not None else ""
    return (f"{st['lines']}/240 lines received ({st['good']} good{snr}); reconstructed pixels "
            f"{100 * st['reconstructed']:.1f}%, replaced pixels {100 * st['replaced']:.1f}%, "
            f"mean smoothing {100 * st['smoothing']:.0f}%")


def mask_path(path):
    return os.path.splitext(path)[0] + "_mask.png"


def save(im, path, scale=1, mask=None, info=None):
    """Save the image (and its mask). info: text lines stored in the file
    (PNG text chunks, JPEG comment), so an image carries its context."""
    def up(i):
        return i.resize((i.width * scale, i.height * scale), Image.NEAREST) if scale > 1 else i
    text = "\n".join(info) if info else ""
    if path.lower().endswith((".jpg", ".jpeg")):
        kw = {"quality": 95}
        if text:
            kw["comment"] = text.encode("utf-8")
    else:
        from PIL.PngImagePlugin import PngInfo
        meta = PngInfo()
        meta.add_text("Software", f"spoletta {__version__}")
        if text:
            meta.add_itxt("Description", text)
        kw = {"pnginfo": meta}
    up(im).save(path, **kw)
    if mask is not None:
        up(mask).save(mask_path(path))


# --- commands ----------------------------------------------------------------
def parse_cleanup(v):
    if v is None:
        return frozenset()
    if v == "all":
        return frozenset(CLEANUPS)
    items = {p.strip() for p in v.split(",") if p.strip()}
    bad = items - set(CLEANUPS)
    if bad:
        sys.exit(f"unknown cleanup {', '.join(sorted(bad))}: choose from {', '.join(CLEANUPS)} "
                 "(put a bare --cleanup after the input file, or write --cleanup=all)")
    return frozenset(items)


def parse_noise(spec):
    """'file.wav:START-END' (seconds) -> (sample rate, noise profile, samples)."""
    path, _, rng = spec.rpartition(":")
    if not path:
        sys.exit("--noise needs FILE:START-END, e.g. pass.wav:50-110")
    a, b = (float(v) for v in rng.split("-"))
    fs, x = read_audio(path)
    seg = x[int(a * fs):int(b * fs)]
    return fs, noise_profile(fs, seg), seg


def load(path, cleanup, noise):
    fs, x = read_audio(path)
    Pn = None
    if noise is not None:
        if noise[0] != fs:
            sys.exit("the noise profile has a different sample rate")
        Pn = noise[1]
    name = os.path.splitext(os.path.basename(path))[0]
    return Recording(name, fs, x, cleanup, Pn)


def check_new(path, with_mask=False):
    for p in [path] + ([mask_path(path)] if with_mask else []):
        if os.path.exists(p):
            sys.exit(f"{p} already exists: choose another name (nothing is overwritten)")


def noise_needed(cleanup, noise_arg):
    if "noise" in cleanup and not noise_arg:
        sys.exit("--cleanup noise needs a noise-only stretch: add --noise FILE:START-END "
                 "(or use 'analyze', which finds it by itself)")


def group(recs):
    """Group the segments of the recordings by image and place them vertically.
    Returns a list of groups (lists of segments); each placed segment gets
    'base' (image line of its first line) and 'rec' (its Recording)."""
    def ref_of(segs):
        cv = Canvas()
        for s in segs:
            cv.add(s, only_good=True)
        Y, _, _, N = cv.planes()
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
                if correlate(s["Y"], s["noise"], Y, N, [s["base"]]) is None:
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
        good = int((s["noise"] < GATE_HZ).sum())
        if good >= MIN_KEEP:
            pos = s.get("pos")
            if good >= MIN_LINES and pos and pos[0] >= 0.4 and pos[3] >= MIN_GAP:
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
            if good >= MIN_LINES:
                log(f"{r.name} segment {r.segs.index(s)}: different image from the others "
                    f"(no sharp similarity peak); vertical position estimated {how}: "
                    f"first line {s['base']}")
            else:
                s["weak"] = True
                log(f"{r.name} segment {r.segs.index(s)}: weak, only {good} good lines "
                    f"(too few to compare with the other images): kept as an image of its "
                    f"own; vertical position estimated {how}: first line {s['base']}")
            continue
        log(f"{r.name} segment {r.segs.index(s)}: only {good} good lines (fewer than "
            f"{MIN_KEEP}): skipped")
    return groups


def group_name(gi, g):
    """'image2_only_113s' or 'image1_combined_1+3': names of the image files."""
    names = []
    for s in g:
        if s["rec"].name not in names:
            names.append(s["rec"].name)
    tag = "+".join(n.rsplit("_", 1)[-1] for n in names)
    kind = "combined" if len(names) > 1 else "only"
    return f"image{gi + 1}_{kind}_{tag}", names


def combine(recs, outdir, cleanup, ext, scale):
    """Group by image, align, combine and save into outdir (must be new)."""
    for r in recs:
        log(r.describe())
    groups = group(recs)
    save_results(recs, groups, outdir, cleanup, ext, scale)


def save_results(recs, groups, outdir, cleanup, ext="png", scale=1, info=None):
    """Save the images (and masks, with cleanups) and report.txt into outdir,
    which must not exist yet. Returns the paths of the images written.
    info(gi) -> text lines stored inside image gi (None for the per-recording
    images)."""
    info = info or (lambda gi: None)
    os.makedirs(outdir)
    written = []
    multi = any(len({id(s["rec"]) for s in g}) > 1 for g in groups)
    for r in recs if multi else []:
        placed = [s for s in r.segs if s["base"] is not None]
        if placed:
            im, mask, _ = build(placed, cleanup)
            path = os.path.join(outdir, f"{r.name}_decoded.{ext}")
            save(im, path, scale, mask, info(None))
            written.append(path)
    for gi, g in enumerate(groups):
        stem, names = group_name(gi, g)
        fn = f"{stem}.{ext}"
        im, mask, st = build(g, cleanup)
        save(im, os.path.join(outdir, fn), scale, mask, info(gi))
        written.append(os.path.join(outdir, fn))
        log(f"Image {gi + 1}: from {', '.join(names)} -> {fn}: {stats_text(st)}")
    log(f"Results in {outdir}" + (" (each image has a _mask.png of modified pixels)"
                                  if cleanup else ""))
    with open(os.path.join(outdir, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(REPORT) + "\n")
    return written


def find_transmissions(fs, x):
    """Transmissions in a long file: stretches of phase-consistent sync pulses."""
    chunk, spans = 60 * fs, []
    for c0 in range(0, len(x), chunk - 2 * fs):
        f, _ = demodulate(fs, x[c0:c0 + chunk])
        cand = sync_candidates(fs, f)
        if len(cand) < 10:
            continue
        T = line_period(fs, cand)
        segs_, T = segments(fs, cand, T, len(f))
        for g in segs_:
            if g["n_sync"] >= 15:
                spans.append([c0 + g["t0"] + g["m0"] * T, c0 + g["t0"] + g["m1"] * T, c0,
                              c0 + g["last"]])
    spans.sort()
    merged = []
    for a, b, c0, last in spans:   # merge nearby stretches (same transmission)...
        # ...but not two stretches of the same chunk: there the sync pulses
        # changed phase, so a new transmission started
        if merged and a < merged[-1][1] + 10 * fs and c0 not in merged[-1][2]:
            merged[-1][1] = max(merged[-1][1], b)
            merged[-1][2].add(c0)
            merged[-1][3] = max(merged[-1][3], last)
        else:
            merged.append([a, b, {c0}, last])
    # margin: 3 s before (header), 1 s after. When the signal fades the sync
    # pulses are lost before the picture: keep up to one image after the last
    # pulse found (the lines are decoded at the measured clock), but never
    # into the next transmission
    out = []
    for k, (a, b, _, last) in enumerate(merged):
        p = max(0, int(a - 3 * fs))
        q = max(b + 1 * fs, last + (H * LINE + 1) * fs)
        if k + 1 < len(merged):
            q = min(q, max(b + 1 * fs, merged[k + 1][0] - 3 * fs))
        out.append((p, min(len(x), int(q))))
    return out


def quiet_profile(fs, x, tx):
    """Noise profile from contiguous stretches at least 5 s away from transmissions."""
    quiet = np.ones(len(x), bool)
    for p, q in tx:
        quiet[max(0, p - 5 * fs):q + 5 * fs] = False
    edges = np.flatnonzero(np.diff(np.concatenate([[0], quiet.astype(np.int8), [0]])))
    runs = [(p, q) for p, q in zip(edges[::2], edges[1::2]) if q - p >= 2 * fs]
    total = sum(q - p for p, q in runs)
    if total < 5 * fs:
        return None, 0, total
    Ps, used = [], 0
    for p, q in runs:
        q = min(q, p + 90 * fs - used)
        Ps.append((noise_profile(fs, x[p:q]), q - p))
        used += q - p
        if used >= 90 * fs:
            break
    return sum(P * n for P, n in Ps) / sum(n for _, n in Ps), used, total


def analyze_pass(path, cl, noise_spec=None, progress=None):
    """Read a long recording, find its transmissions and decode each one.
    Returns (fs, x, transmissions, recordings). progress(text, fraction) is
    called between stages; it may raise Cancelled to stop."""
    step = progress or (lambda text, frac: None)
    step("Reading the audio", 0.0)
    fs, x = read_audio(path)
    step("Looking for transmissions", 0.05)
    tx = find_transmissions(fs, x)
    if not tx:
        raise RuntimeError("no Robot36 transmission found")
    log("Transmissions found: " + ", ".join(f"{p / fs:.0f}-{q / fs:.0f}s" for p, q in tx))
    Pn = None
    if "noise" in cl:
        if noise_spec:
            Pn = parse_noise(noise_spec)[1]
        else:
            Pn, used, total = quiet_profile(fs, x, tx)
            if Pn is None:
                log("No noise-only stretch long enough: noise cleanup skipped")
            else:
                log(f"Noise profile from {used / fs:.0f}s without transmissions "
                    f"({total / fs:.0f}s available)")
    base = os.path.splitext(os.path.basename(path))[0]
    recs = []
    for k, (p, q) in enumerate(tx):
        step(f"Decoding transmission {k + 1} of {len(tx)}", 0.25 + 0.7 * k / len(tx))
        recs.append(Recording(f"{base}_tx{k + 1}_{p / fs:.0f}s", fs, x[p:q], cl, Pn,
                              offset=p))
    step("Done", 1.0)
    return fs, x, tx, recs
