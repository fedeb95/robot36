"""Everything decoded from one recording, with the time and the pass geometry
of every line when they are known. Used by the command line and the window;
it needs no graphics library."""

import os

import numpy as np
from scipy.signal import resample_poly, spectrogram

from . import __version__, core, orbit
from . import notes as notes_mod

SPEC_MAX_HZ = 3000


def mmss(t, _pos=None):
    return f"{int(t // 60)}:{t % 60:04.1f}" if t % 1 else f"{int(t // 60)}:{int(t % 60):02d}"


SPEC_SEG, SPEC_HOP = 512, 256
SPEC_BLOCK = 2000           # spectrogram columns computed at once (memory)


def spectrum(fs, x):
    """Spectrogram (dB, up to SPEC_MAX_HZ) of the whole recording. Computed
    a block of columns at a time: the columns are the same as in one go."""
    d = max(1, fs // 11025)
    xd = resample_poly(x, 1, d) if d > 1 else x
    fsd = fs / d
    ncol = max(0, (len(xd) - SPEC_SEG) // SPEC_HOP + 1)
    f = np.fft.rfftfreq(SPEC_SEG, 1 / fsd)
    keep = f <= SPEC_MAX_HZ
    out = np.empty((int(keep.sum()), ncol), np.float32)
    for k0 in range(0, ncol, SPEC_BLOCK):
        k1 = min(ncol, k0 + SPEC_BLOCK)
        seg = xd[k0 * SPEC_HOP:(k1 - 1) * SPEC_HOP + SPEC_SEG]
        _, _, S = spectrogram(seg, fsd, nperseg=SPEC_SEG, noverlap=SPEC_SEG - SPEC_HOP)
        out[:, k0:k1] = 10 * np.log10(S[keep] + 1e-12)
    t = (np.arange(ncol) * SPEC_HOP + SPEC_SEG / 2) / fsd
    return f[keep], t, out


def line_snr(noise_hz):
    return core.snr_db(noise_hz / core.HZ_PER_LEVEL)


class PassResult:
    """Everything decoded from one recording: what the view shows and what
    'save' writes. The context (notes, start time, geometry) can be changed
    afterwards with set_context, without decoding again."""

    def __init__(self, path, cleanup, noise_spec=None, progress=None, context=None,
                 spectrogram=True):
        self.path, self.cleanup = path, frozenset(cleanup)
        self.title = os.path.basename(path)
        self.cached = None      # when it comes from the cache: when it was decoded
        fs, x, tx, recs = core.analyze_pass(path, self.cleanup, noise_spec, progress)
        for r in recs:
            core.log(r.describe())
        self.groups = core.group(recs)
        self.fs, self.tx, self.recs = fs, tx, recs
        self.n_samples = len(x)
        self.report = list(core.REPORT)     # what report.txt starts with when saved
        self.images = []
        for gi, g in enumerate(self.groups):
            im, mask, st = core.build(g, self.cleanup)
            stem, names = core.group_name(gi, g)
            self.images.append(dict(im=np.asarray(im), mask=None if mask is None
                                    else np.asarray(mask), stats=st, stem=stem))
            core.log(f"Image {gi + 1}: {stem}: {core.stats_text(st)}")
        # the spectrogram is all the view needs of the audio: once it is made,
        # the samples are let go (they are the largest thing in memory)
        self.spec = None
        if spectrogram:
            if progress:
                progress("Drawing the spectrogram", 0.97)
            self.spec = spectrum(fs, x)
        del x
        # every decoded line: time in the file, image and row it became
        gi_of = {id(s): gi for gi, g in enumerate(self.groups) for s in g}
        L = []
        for ri, r in enumerate(recs):
            for s in r.segs:
                g0 = gi_of.get(id(s), -1)
                for k, t in enumerate(s["t"]):
                    gi, y = g0, (s["base"] + k if g0 >= 0 else -1)
                    if not 0 <= y < core.H:
                        gi, y = -1, -1      # not placed, or outside the image
                    L.append(((r.offset + t) / fs, gi, y, s["noise"][k], ri, int(t)))
        L.sort()
        self.lt = np.array([e[0] for e in L])
        self.lg = np.array([e[1] for e in L], dtype=int)
        self.ly = np.array([e[2] for e in L], dtype=int)
        self.ln = np.array([e[3] for e in L])
        self.lr = np.array([e[4] for e in L], dtype=int)
        self.ls = np.array([e[5] for e in L], dtype=int)
        self.set_context(context)

    @property
    def duration(self):
        return self.n_samples / self.fs

    # --- time and geometry ---------------------------------------------------------
    def set_context(self, ctx):
        """Attach notes, start time and geometry; compute the satellite's
        position for every line (at the middle of the line)."""
        self.ctx = ctx if ctx is not None else orbit.Context()
        self.lel = self.laz = self.lrng = self.track = None
        g = self.ctx.geo
        if g is not None:
            self.lel, self.laz, self.lrng = g.at(self.lt + core.LINE / 2)
            tt = np.linspace(0, self.duration, max(2, int(self.duration) + 1))
            self.track = (tt, *g.at(tt))

    @property
    def has_time(self):
        return self.ctx.start is not None

    @property
    def has_geometry(self):
        return self.lel is not None

    def clock(self, secs, frac=False):
        """UTC time of the clock ('20:29:10') when the start is known, else
        minutes:seconds from the start of the file."""
        t = self.ctx.time_of(secs)
        if t is None:
            return mmss(secs)
        return t.strftime("%H:%M:%S.%f")[:10] if frac else t.strftime("%H:%M:%S")

    def span(self, a, b):
        """'20:29:10–20:31:00 UTC' or '1:10–3:00' (seconds in the file)."""
        return f"{self.clock(a)}–{self.clock(b)}" + (" UTC" if self.has_time else "")

    def tx_geometry(self, k):
        """Geometry over transmission k (sampled every second), or ''."""
        if not self.has_geometry:
            return ""
        p, q = self.tx[k]
        t = np.linspace(p / self.fs, q / self.fs, max(2, int((q - p) / self.fs) + 1))
        return orbit.geometry_text(*self.ctx.geo.at(t))

    def image_lines(self, gi):
        return np.flatnonzero(self.lg == gi)

    def image_geometry(self, gi):
        """Geometry over the lines placed in image gi, or ''."""
        if not self.has_geometry:
            return ""
        k = self.image_lines(gi)
        return orbit.geometry_text(self.lel[k], self.laz[k], self.lrng[k]) if len(k) else ""

    def image_time(self, gi):
        k = self.image_lines(gi)
        return self.span(self.lt[k].min(), self.lt[k].max() + core.LINE) if len(k) else ""

    def peak(self):
        """(seconds, elevation) of the highest point during the recording."""
        if not self.has_geometry:
            return None
        tt, el = self.track[0], self.track[1]
        k = int(np.argmax(el))
        return float(tt[k]), float(el[k])

    def context_report(self, exact_location=False):
        """Report lines: notes, start, location, orbital elements, then the
        time and geometry of each transmission and image."""
        out = ["", "Reception"]
        shared = notes_mod.shared_text(self.ctx.notes, exact_location)
        out += [f"  {ln}" for ln in shared if not ln.startswith(("Locator", "Location",
                                                                 "Start"))]
        out += [f"  {ln}" for ln in self.ctx.lines(exact_location)]
        pk = self.peak()
        if pk is not None:
            out.append(f"  Highest point during the recording: {pk[1]:.0f}° at "
                       f"{self.clock(pk[0])}")
        for k, (p, q) in enumerate(self.tx):
            g = self.tx_geometry(k)
            out.append(f"  tx{k + 1}: {self.span(p / self.fs, q / self.fs)}"
                       + (f", {g}" if g else ""))
        for gi in range(len(self.images)):
            g = self.image_geometry(gi)
            out.append(f"  Image {gi + 1}: lines received {self.image_time(gi)}"
                       + (f", {g}" if g else ""))
        return out

    def image_info(self, gi, exact_location=False):
        """Text stored inside a saved image: source, notes, time, geometry."""
        out = [f"Decoded by spoletta {__version__} from {self.title}"]
        out += notes_mod.shared_text(self.ctx.notes, exact_location)
        out = [ln for ln in out if not ln.startswith("Start")]
        if gi is not None:
            out.append(f"Lines received: {self.image_time(gi)}")
            g = self.image_geometry(gi)
            if g:
                out.append(f"Satellite: {g}")
        if self.ctx.geo is not None:
            out.append(f"Orbital elements: {self.ctx.geo.name} "
                       f"(NORAD {self.ctx.geo.norad})")
        return out

    def save(self, outdir, ext="png", scale=1, exact_location=False):
        """Write the images, masks and report into outdir (must not exist)."""
        return core.save_results(self.recs, self.groups, outdir, self.cleanup, ext, scale,
                                 info=lambda gi: self.image_info(gi, exact_location))
