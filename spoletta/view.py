"""The pass view: spectrogram of a recording, line-quality strip, detail of
the selected line and the decoded images, drawn on a matplotlib Figure.

Click on the spectrogram or the line strip to see which image line that
moment became; click on an image to see where its line is in the audio.
Keys: left/right = previous/next line in the audio, up/down = line above/below
in the image (with Shift: 10 lines), Home = whole recording,
m = show/hide the mask of modified pixels (with cleanups).
Moving with the keys zooms the spectrogram to a few seconds around the line.

Nothing here changes the decoding: it shows what 'analyze' does.
"""

import os

import matplotlib
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
from scipy.signal import resample_poly, spectrogram

from . import core

SPEC_MAX_HZ = 3000
NOISE_SCALE = (0, 300)   # sync-pulse noise (Hz) mapped onto the colour scale
LINE_CMAP = "RdYlGn_r"
ZOOM_S = 8               # seconds shown around the line when moving with the keys


def mmss(t, _pos=None):
    return f"{int(t // 60)}:{t % 60:04.1f}" if t % 1 else f"{int(t // 60)}:{int(t % 60):02d}"


def spectrum(fs, x):
    d = max(1, fs // 11025)
    xd = resample_poly(x, 1, d) if d > 1 else x
    f, t, S = spectrogram(xd, fs / d, nperseg=512, noverlap=256)
    keep = f <= SPEC_MAX_HZ
    return f[keep], t, (10 * np.log10(S[keep] + 1e-12)).astype(np.float32)


class PassResult:
    """Everything decoded from one recording: what the view shows and what
    'save' writes."""

    def __init__(self, path, cleanup, noise_spec=None, progress=None):
        self.path, self.cleanup = path, frozenset(cleanup)
        self.title = os.path.basename(path)
        fs, x, tx, recs = core.analyze_pass(path, self.cleanup, noise_spec, progress)
        for r in recs:
            core.log(r.describe())
        self.groups = core.group(recs)
        self.fs, self.x, self.tx, self.recs = fs, x, tx, recs
        self.report = list(core.REPORT)     # what report.txt starts with when saved
        self.images = []
        for gi, g in enumerate(self.groups):
            im, mask, st = core.build(g, self.cleanup)
            stem, names = core.group_name(gi, g)
            self.images.append(dict(im=np.asarray(im), mask=None if mask is None
                                    else np.asarray(mask), stats=st, stem=stem))
            core.log(f"Image {gi + 1}: {stem}: {core.stats_text(st)}")
        self.spec = spectrum(fs, x)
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

    def save(self, outdir, ext="png", scale=1):
        """Write the images, masks and report into outdir (must not exist)."""
        return core.save_results(self.recs, self.groups, outdir, self.cleanup, ext, scale)


class _Status:
    """Status line: a callback (the application's status bar) or a text at the
    bottom of the figure."""

    def __init__(self, fig, callback):
        self.cb, self.text = callback, ""
        self.art = None if callback else fig.text(0.01, 0.005, "", fontsize=9)

    def set_text(self, text):
        self.text = text
        if self.cb:
            self.cb(text)
        else:
            self.art.set_text(text)

    def get_text(self):
        return self.text


def line_snr(noise_hz):
    return core.snr_db(noise_hz / core.HZ_PER_LEVEL)


def metrics_html(res):
    """The measures of a decoded recording, as HTML tables."""
    cl = bool(res.cleanup)
    td = lambda v: f"<td align='right'>{v}</td>"   # noqa: E731
    out = ["<style>td,th{padding:2px 8px} th{text-align:left}</style>",
           "<b>Images</b><table><tr><th>#</th><th>from</th>"
           "<th>position</th><th>lines</th><th>good</th><th>SNR dB (median line)</th>"
           + ("<th>reconstructed</th><th>replaced</th><th>smoothing</th>" if cl else "")
           + "</tr>"]
    for i, (g, d) in enumerate(zip(res.groups, res.images)):
        st = d["stats"]
        src = ", ".join(sorted({f"tx{res.recs.index(s['rec']) + 1}" for s in g}))
        row = [i + 1, src, "from the header" if st["from_header"] else "estimated",
               f"{st['lines']}/240", st["good"],
               f"{st['snr']:.1f}" if st.get("snr") is not None else ""]
        if cl:
            row += [f"{100 * st['reconstructed']:.1f}%", f"{100 * st['replaced']:.1f}%",
                    f"{100 * st['smoothing']:.0f}%"]
        out.append("<tr>" + "".join(td(v) for v in row) + "</tr>")
    out.append("</table>")
    out.append("<br><b>Transmissions</b><table><tr><th>#</th><th>time</th><th>header</th>"
               "<th>lines</th><th>good</th><th>longest good stretch</th><th>noise /255</th>"
               "<th>SNR dB (good lines)</th><th>edge px</th><th>tone offset Hz</th>"
               "<th>clock ppm</th>"
               + ("<th>noise / edge without cleanup</th>" if cl else "") + "</tr>")
    for k, (r, (p, q)) in enumerate(zip(res.recs, res.tx)):
        m, mp = r.metrics, r.metrics_plain
        total = sum(len(s["t"]) for s in r.segs)
        hdr = ("missing" if r.hdr is None else
               "VIS unreadable" if r.vis is None else
               "Robot36" if r.vis == core.VIS_ROBOT36 else f"VIS {r.vis}")
        row = [f"tx{k + 1}", f"{mmss(p / res.fs)}&ndash;{mmss(q / res.fs)}", hdr, total]
        if m:
            row += [f"{m['good']} ({100 * m['good'] / max(total, 1):.0f}%)",
                    core.longest_good_run(r.segs), f"{m['noise']:.1f}", f"{m['snr']:.1f}",
                    f"{m['edge']:.1f}", f"{m['offset']:+.0f}", f"{r.clock_ppm:+.0f}"]
        else:
            row += ["&lt;10", "", "", "", "", "", f"{r.clock_ppm:+.0f}"]
        if cl:
            row.append(f"{mp['noise']:.1f} / {mp['edge']:.1f}" if mp else "")
        out.append("<tr>" + "".join(td(v) for v in row) + "</tr>")
    out.append("</table><p style='color:gray'>Measured on the parts of every line whose "
               "value is known in advance (sync pulse at 1200 Hz, porch at 1500 Hz). "
               "<b>good</b>: lines whose sync-pulse noise is below 150 Hz. "
               "<b>noise</b>: deviation inside the sync pulse, in grey levels out of 255; "
               "<b>SNR</b>: 20&middot;log10(255 / noise); as a rough guide, above 30 dB the "
               "picture looks clean, 20&ndash;30 dB grainy but readable, below 20 dB "
               "heavily noisy. "
               "<b>edge</b>: width of a sharp step, in pixels (lower is sharper). "
               "<b>tone offset</b>: shift of the tones from their frequency (tuning, "
               "sound card). <b>clock</b>: sound card sample-rate error, corrected. "
               "<b>longest good stretch</b>: consecutive good lines (a single isolated bad "
               "line is tolerated), i.e. how long the signal held. "
               "<b>SNR of a transmission</b> is measured on its good lines; "
               "<b>SNR of an image</b> is the median over all its lines, including the "
               "lost ones, with each line's noise combined over its receptions.</p>")
    return "".join(out)


class PassView:
    def __init__(self, result, fig, on_status=None):
        self.res = result
        self.fig = fig
        self.on_status = on_status
        self.r36 = core
        self.cleanup = result.cleanup
        for name in ("fs", "x", "tx", "recs", "groups", "images", "title",
                     "lt", "lg", "ly", "ln", "lr", "ls"):
            setattr(self, name, getattr(result, name))
        self.sel = None
        self.show_mask = False

    # --- drawing -------------------------------------------------------------
    def build_figure(self):
        n = max(1, len(self.images))
        fig = self.fig
        fig.clear()
        fig.set_layout_engine("constrained")     # titles and labels never overlap
        gs = fig.add_gridspec(4, n, height_ratios=[2.6, 0.3, 1.4, 4.6])
        self.ax_spec = fig.add_subplot(gs[0, :])
        self.ax_q = fig.add_subplot(gs[1, :], sharex=self.ax_spec)
        self.ax_line = fig.add_subplot(gs[2, :])
        self.ax_img = [fig.add_subplot(gs[3, i]) for i in range(n)]
        dur = len(self.x) / self.fs

        f, t, S = self.res.spec
        lo, hi = np.percentile(S, [5, 99.7])
        self.ax_spec.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=lo, vmax=hi,
                            extent=[t[0], t[-1], f[0], f[-1]], interpolation="nearest")
        for hz in (1200, 1500, 2300):
            self.ax_spec.axhline(hz, color="w", lw=0.4, alpha=0.35)
        for k, (p, q) in enumerate(self.tx):
            self.ax_spec.axvspan(p / self.fs, q / self.fs, color="c", alpha=0.08)
            self.ax_spec.text(p / self.fs, SPEC_MAX_HZ * 0.97, f" tx{k + 1}", color="c",
                              va="top", fontsize=9, clip_on=True)
        self.ax_spec.set_ylabel("Hz")
        self.ax_spec.set_title("Spectrogram (faint lines at 1200, 1500 and 2300 Hz)",
                               fontsize=9, loc="left")
        self.ax_spec.set_xlim(0, dur)
        self.ax_spec.xaxis.set_major_formatter(FuncFormatter(mmss))

        cm = matplotlib.colormaps[LINE_CMAP]
        nrm = Normalize(*NOISE_SCALE)
        placed = self.lg >= 0
        self.ax_q.vlines(self.lt[placed], 0, 1, colors=cm(nrm(self.ln[placed])), lw=0.8)
        self.ax_q.vlines(self.lt[~placed], 0, 1, colors="0.6", lw=0.8)
        self.ax_q.set_yticks([])
        self.ax_q.set_ylim(0, 1)
        self.ax_q.set_ylabel("lines", rotation=0, ha="right", va="center", fontsize=9)
        self.ax_q.tick_params(labelbottom=True)
        self.ax_q.xaxis.set_major_formatter(FuncFormatter(mmss))
        self.ax_q.set_title("Decoded lines: green = good, red = lost, grey = not in any image",
                            fontsize=9, loc="left")

        self.img_art = []
        for i, d in enumerate(self.images):
            ax = self.ax_img[i]
            self.img_art.append(ax.imshow(d["im"], interpolation="nearest"))
            ax.set_autoscale_on(False)      # markers outside must not move the limits
            st = d["stats"]
            snr = f", SNR {st['snr']:.0f} dB" if st.get("snr") is not None else ""
            ax.set_title(f"Image {i + 1}: {st['lines']} lines, {st['good']} good{snr}",
                         fontsize=9)
            ax.set_xticks([])
            ax.set_ylabel("line")
        self.marks = []
        self.status = _Status(fig, self.on_status)
        self.status.set_text("Click the spectrogram, the line strip or an image. Keys: "
                             "left/right = line in the audio, up/down = line in the image "
                             "(Shift = 10), Home = whole recording"
                             + (", M = mask" if self.cleanup else ""))
        self.draw_line_detail()
        # the toolbar's Home button returns to this view (whole recording), also
        # after the keys have zoomed in
        tb = getattr(fig.canvas, "toolbar", None)
        if tb is not None and hasattr(tb, "push_current"):
            tb.push_current()
        self.cids = [fig.canvas.mpl_connect("button_press_event", self.on_click),
                     fig.canvas.mpl_connect("key_press_event", self.on_key)]
        return fig

    def draw_line_detail(self):
        ax = self.ax_line
        ax.clear()
        r36 = self.r36
        ax.set_ylim(900, 2500)
        ax.set_xlim(0, r36.LINE * 1000)
        for hz in (1200, 1500, 1900, 2300):
            ax.axhline(hz, color="0.6", lw=0.6, ls="--")
        b = np.cumsum([0, r36.SYNC, r36.PORCH, r36.YSCAN, r36.SEP, r36.SEPP, r36.CSCAN]) * 1000
        for v in b[1:-1]:
            ax.axvline(v, color="0.8", lw=0.6)
        for a_, c_, lab in zip(b[:-1], b[1:], ("sync", "", "luminance", "sep", "", "colour")):
            if lab:
                ax.text((a_ + c_) / 2, 2470, lab, ha="center", va="top", fontsize=8, color="0.4")
        ax.set_ylabel("Hz")
        ax.set_xlabel("ms from the start of the line")
        if self.sel is None:
            ax.set_title("Selected line: none (click the plots, or use the arrow keys)",
                         fontsize=9, loc="left")
            return
        i = self.sel
        r = self.recs[self.lr[i]]
        fs = self.fs
        s0 = self.ls[i]
        n = int(round(r.T))
        seg = r.f[s0:s0 + n]
        ax.plot(np.arange(len(seg)) / fs * 1000 * (r36.LINE * fs / r.T), seg, lw=0.7, color="C0")
        where = (f"image {self.lg[i] + 1}, line {self.ly[i]}" if self.lg[i] >= 0
                 else "not placed in any image")
        noise = self.ln[i]
        quality = "good" if noise < r36.GATE_HZ else "poor"
        ax.set_title(f"Selected line at {mmss(self.lt[i])} (tx{self.lr[i] + 1}): {where}; "
                     f"sync-pulse noise {noise:.0f} Hz, SNR {line_snr(noise):.0f} dB "
                     f"({quality})", fontsize=9, loc="left")

    def select(self, i, recentre=False, zoom=False):
        self.sel = i
        for m in self.marks:
            m.remove()
        self.marks = []
        t = self.lt[i]
        dt = self.r36.LINE
        # every reception that contributed to the same image line
        same = np.flatnonzero((self.lg == self.lg[i]) & (self.ly == self.ly[i])) \
            if self.lg[i] >= 0 else np.array([i])
        for ax in (self.ax_spec, self.ax_q):     # visible even when zoomed out
            self.marks.append(ax.axvline(t, color="c", lw=1))
        for j in same:
            for ax in (self.ax_spec, self.ax_q):
                self.marks.append(ax.axvspan(self.lt[j], self.lt[j] + dt,
                                             color="w" if ax is self.ax_spec else "k",
                                             alpha=0.5 if j == i else 0.25, lw=0))
        if self.lg[i] >= 0:
            ax = self.ax_img[self.lg[i]]
            self.marks.append(ax.axhline(self.ly[i], color="c", lw=1.2))
            for xx, mk in ((-4, ">"), (self.r36.W + 3, "<")):   # arrows at both sides
                self.marks += ax.plot([xx], [self.ly[i]], marker=mk, color="c", ms=7,
                                      clip_on=False)
        if recentre:
            lo, hi = self.ax_spec.get_xlim()
            w = hi - lo
            if zoom and w > ZOOM_S * 2:
                w = ZOOM_S          # keyboard: zoom in so that moving one line shows
            if zoom or not lo <= t <= hi:
                if not lo + w * 0.15 <= t <= lo + w * 0.85 or hi - lo != w:
                    lo = min(max(0.0, t - w / 2), max(0.0, len(self.x) / self.fs - w))
                    self.ax_spec.set_xlim(lo, lo + w)
        others = len(same) - 1
        self.status.set_text(
            f"{mmss(t)}: " + (f"image {self.lg[i] + 1}, line {self.ly[i]}"
                              + (f" (also received {others} more time(s), highlighted)"
                                 if others > 0 else "")
                              if self.lg[i] >= 0 else "line not placed in any image"))
        self.draw_line_detail()
        self.fig.canvas.draw_idle()

    def disconnect(self):
        """Stop receiving events (before another recording is shown)."""
        for c in getattr(self, "cids", []):
            self.fig.canvas.mpl_disconnect(c)
        self.cids = []

    # --- events --------------------------------------------------------------
    def nearest_line(self, t):
        if len(self.lt) == 0:
            return None
        # a line occupies [start, start + LINE): pick the one containing t
        k = np.searchsorted(self.lt, t, side="right") - 1
        if k >= 0 and t - self.lt[k] <= self.r36.LINE:
            return int(k)
        return None

    def on_click(self, ev):
        tb = getattr(self.fig.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return
        if ev.inaxes in (self.ax_spec, self.ax_q) and ev.xdata is not None:
            k = self.nearest_line(ev.xdata)
            if k is None:
                self.status.set_text(f"{mmss(ev.xdata)}: no decoded line here")
                self.fig.canvas.draw_idle()
            else:
                self.select(k)
        elif ev.inaxes in self.ax_img and ev.ydata is not None:
            gi = self.ax_img.index(ev.inaxes)
            y = int(round(ev.ydata))
            cand = np.flatnonzero((self.lg == gi) & (self.ly == y))
            if len(cand) == 0:
                self.status.set_text(f"image {gi + 1}, line {y}: not received")
                self.fig.canvas.draw_idle()
            else:
                self.select(int(cand[np.argmin(self.ln[cand])]), recentre=True)

    def first_visible(self):
        lo, hi = self.ax_spec.get_xlim()
        vis = np.flatnonzero((self.lt >= lo) & (self.lt <= hi) & (self.lg >= 0))
        return int(vis[0]) if len(vis) else (0 if len(self.lt) else None)

    def step_image(self, n):
        """Move n lines up/down in the image of the selected line."""
        i = self.sel
        gi, y = self.lg[i], self.ly[i]
        if gi < 0:
            return None
        step = 1 if n > 0 else -1
        target = y + n
        while 0 <= target < self.r36.H:
            cand = np.flatnonzero((self.lg == gi) & (self.ly == target))
            if len(cand):
                return int(cand[np.argmin(self.ln[cand])])
            target += step          # line not received: skip it
        return None

    def on_key(self, ev):
        key = ev.key or ""
        base = key.replace("shift+", "")
        if base in ("left", "right", "up", "down"):
            if self.sel is None:
                k = self.first_visible()
            else:
                n = (10 if key.startswith("shift+") else 1) * (1 if base in ("right", "down") else -1)
                if base in ("left", "right"):     # previous/next line in the audio
                    k = self.sel + n
                    k = k if 0 <= k < len(self.lt) else None
                else:                             # line above/below in the image
                    k = self.step_image(n)
            if k is not None:
                self.select(k, recentre=True, zoom=True)
        elif key == "home":
            self.ax_spec.set_xlim(0, len(self.x) / self.fs)
            self.fig.canvas.draw_idle()
        elif ev.key == "m" and self.cleanup:
            self.show_mask = not self.show_mask
            for art, d in zip(self.img_art, self.images):
                art.set_data(d["mask"] if self.show_mask and d["mask"] is not None else d["im"])
            self.fig.canvas.draw_idle()
