"""How a decoded recording is shown: the timeline of the whole recording
(spectrogram and decoded lines), one image at a time with its measures, the
detail of the selected line, and an overview of all the images.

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


IMAGE_COLOURS = ["#1f9bd1", "#e6862e", "#3bb273", "#d64f6e", "#9b6bd3", "#c9a227",
                 "#4fb8b0", "#b0603a"]


def image_colour(gi):
    return IMAGE_COLOURS[gi % len(IMAGE_COLOURS)] if gi >= 0 else "#999999"


def image_caption(res, gi):
    st = res.images[gi]["stats"]
    snr = f", SNR {st['snr']:.0f} dB" if st.get("snr") is not None else ""
    return f"Image {gi + 1}: {st['lines']} lines, {st['good']} good{snr}"


def image_sources(res, gi):
    return sorted({res.recs.index(s["rec"]) for s in res.groups[gi]})


def image_metrics_html(res, gi):
    """The measures of one image and of the transmissions it comes from,
    laid out for a narrow side panel."""
    st = res.images[gi]["stats"]
    rows = [("Lines received", f"{st['lines']} of 240"),
            ("Good lines", f"{st['good']} ({100 * st['good'] / 240:.0f}%)"),
            ("SNR (median line)", f"{st['snr']:.1f} dB" if st.get("snr") is not None
             else "&ndash;"),
            ("Vertical position", "from the header" if st["from_header"]
             else "<b>estimated</b> (no header)"),
            ("Receptions combined", str(st["receptions"]))]
    if res.cleanup:
        rows += [("Cleanups", ", ".join(sorted(res.cleanup))),
                 ("Reconstructed pixels", f"{100 * st['reconstructed']:.1f}%"),
                 ("Replaced pixels", f"{100 * st['replaced']:.1f}%"),
                 ("Mean smoothing", f"{100 * st['smoothing']:.0f}%")]
    out = ["<style>td{padding:1px 6px} td.k{color:gray}</style>",
           f"<h3 style='margin:0'>Image {gi + 1}</h3><table>"]
    out += [f"<tr><td class='k'>{k}</td><td>{v}</td></tr>" for k, v in rows]
    out.append("</table>")
    for k in image_sources(res, gi):
        r, (p, q) = res.recs[k], res.tx[k]
        m, mp = r.metrics, r.metrics_plain
        total = sum(len(s["t"]) for s in r.segs)
        hdr = ("missing" if r.hdr is None else "found, VIS unreadable" if r.vis is None
               else "Robot36" if r.vis == core.VIS_ROBOT36 else f"VIS {r.vis}")
        tr = [("Time", f"{mmss(p / res.fs)} &ndash; {mmss(q / res.fs)}"), ("Header", hdr)]
        if m:
            tr += [("Good lines", f"{m['good']} of {total}"),
                   ("Longest good stretch", f"{core.longest_good_run(r.segs)} lines"),
                   ("Noise", f"{m['noise']:.1f} / 255"),
                   ("SNR (good lines)", f"{m['snr']:.1f} dB"),
                   ("Edge width", f"{m['edge']:.1f} px"),
                   ("Tone offset", f"{m['offset']:+.0f} Hz")]
            if mp and res.cleanup:
                tr.append(("Without cleanup", f"noise {mp['noise']:.1f}, edge "
                                              f"{mp['edge']:.1f} px"))
        else:
            tr.append(("Good lines", "fewer than 10: not measurable"))
        tr.append(("Clock error", f"{r.clock_ppm:+.0f} ppm (corrected)"))
        out.append(f"<h4 style='margin:8px 0 0 0'>Transmission tx{k + 1}</h4><table>")
        out += [f"<tr><td class='k'>{a}</td><td>{b}</td></tr>" for a, b in tr]
        out.append("</table>")
    out.append("<p style='color:gray'>SNR: above about 30 dB the picture looks clean, "
               "20&ndash;30 dB grainy but readable, below 20 dB heavily noisy. "
               "All values are measured on the parts of each line whose value is known "
               "in advance (sync pulse, porch). View &rarr; Overview has the full "
               "table and the explanations.</p>")
    return "".join(out)


def wheel_zoom(ax, ev, both=True, factor=1.25):
    """Zoom an axes around the mouse with the scroll wheel."""
    if ev.inaxes is not ax or ev.xdata is None:
        return False
    k = 1 / factor if ev.button == "up" else factor
    x0, x1 = ax.get_xlim()
    ax.set_xlim(ev.xdata + (x0 - ev.xdata) * k, ev.xdata + (x1 - ev.xdata) * k)
    if both:
        y0, y1 = ax.get_ylim()
        ax.set_ylim(ev.ydata + (y0 - ev.ydata) * k, ev.ydata + (y1 - ev.ydata) * k)
    return True


class Workspace:
    """One decoded recording shown in three figures: the timeline of the whole
    recording (spectrogram and line strip), the image being worked on, and the
    selected line. Selection and keys are shared by all three.

    on_status(text): message for the status bar; on_image(gi): the current
    image changed (to update lists and measures)."""

    def __init__(self, res, fig_time, fig_img, fig_line, on_status=None, on_image=None):
        self.res, self.fs = res, res.fs
        self.ft, self.fi, self.fl = fig_time, fig_img, fig_line
        self.on_status = on_status or (lambda text: None)
        self.on_image = on_image or (lambda gi: None)
        self.cleanup = res.cleanup
        self.lt, self.lg, self.ly, self.ln, self.lr, self.ls = (
            res.lt, res.lg, res.ly, res.ln, res.lr, res.ls)
        self.sel = None
        self.gi = 0 if res.images else -1
        self.show_mask = False
        self.cids = []
        self.marks = []

    # --- drawing -------------------------------------------------------------
    def build(self):
        self.draw_timeline()
        self.draw_image()
        self.draw_line()
        for fig in (self.ft, self.fi, self.fl):
            self.cids.append((fig, fig.canvas.mpl_connect("key_press_event", self.on_key)))
        self.cids += [
            (self.ft, self.ft.canvas.mpl_connect("button_press_event", self.on_click_time)),
            (self.ft, self.ft.canvas.mpl_connect("scroll_event", self.on_scroll_time)),
            (self.fi, self.fi.canvas.mpl_connect("button_press_event", self.on_click_image)),
            (self.fi, self.fi.canvas.mpl_connect("scroll_event", self.on_scroll_image))]
        self.on_status("Click the spectrogram, the line strip or the image; the wheel "
                       "zooms. Keys: left/right = line in the audio, up/down = line in "
                       "the image (Shift = 10), PgUp/PgDn = image, Home = whole view")

    def draw_timeline(self):
        fig, res = self.ft, self.res
        fig.clear()
        fig.set_layout_engine("constrained")
        gs = fig.add_gridspec(2, 1, height_ratios=[4, 0.6])
        self.ax_spec = fig.add_subplot(gs[0])
        self.ax_q = fig.add_subplot(gs[1], sharex=self.ax_spec)
        f, t, S = res.spec
        lo, hi = np.percentile(S, [5, 99.7])
        self.ax_spec.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=lo, vmax=hi,
                            extent=[t[0], t[-1], f[0], f[-1]], interpolation="nearest")
        for hz in (1200, 1500, 2300):
            self.ax_spec.axhline(hz, color="w", lw=0.4, alpha=0.35)
        self.ax_spec.set_ylabel("Hz")
        self.ax_spec.set_title("Whole recording: spectrogram and decoded lines (green = "
                               "good, red = lost, grey = not in any image)",
                               fontsize=9, loc="left")
        self.ax_spec.tick_params(labelbottom=False)
        self.tx_spans = []
        gi_of_tx = {}
        for gi in range(len(res.images)):
            for k in image_sources(res, gi):
                gi_of_tx.setdefault(k, gi)
        for k, (p, q) in enumerate(res.tx):
            gi = gi_of_tx.get(k, -1)
            span = self.ax_spec.axvspan(p / self.fs, q / self.fs, ymin=0.93, ymax=1.0,
                                        color=image_colour(gi), alpha=0.9, lw=0)
            label = f" tx{k + 1}" + (f" → image {gi + 1}" if gi >= 0 else "")
            txt = self.ax_spec.text(p / self.fs, SPEC_MAX_HZ * 0.9, label, color="w",
                                    va="top", fontsize=8, clip_on=True)
            self.tx_spans.append((gi, span, txt))
        self.ax_spec.set_xlim(0, len(res.x) / self.fs)
        cm = matplotlib.colormaps[LINE_CMAP]
        nrm = Normalize(*NOISE_SCALE)
        placed = self.lg >= 0
        self.ax_q.vlines(self.lt[placed], 0, 1, colors=cm(nrm(self.ln[placed])), lw=0.8)
        self.ax_q.vlines(self.lt[~placed], 0, 1, colors="0.6", lw=0.8)
        self.ax_q.set_yticks([])
        self.ax_q.set_ylim(0, 1)
        self.ax_q.xaxis.set_major_formatter(FuncFormatter(mmss))
        self.highlight_tx()

    def highlight_tx(self):
        for gi, span, txt in self.tx_spans:
            span.set_alpha(0.95 if gi == self.gi else 0.35)
            txt.set_fontweight("bold" if gi == self.gi else "normal")

    def draw_image(self):
        fig, res = self.fi, self.res
        fig.clear()
        fig.set_layout_engine("constrained")
        self.ax_img = fig.add_subplot()
        self.img_art = None
        if self.gi < 0:
            self.ax_img.text(0.5, 0.5, "No image found", ha="center", va="center")
            self.ax_img.set_axis_off()
            return
        self.img_art = self.ax_img.imshow(self.image_data(), interpolation="nearest")
        self.ax_img.set_autoscale_on(False)      # markers outside must not move the limits
        self.ax_img.set_title(image_caption(res, self.gi), fontsize=10, loc="left",
                              color=image_colour(self.gi), fontweight="bold")
        self.ax_img.set_xticks([])
        self.ax_img.set_ylabel("line")

    def image_data(self):
        d = self.res.images[self.gi]
        return d["mask"] if self.show_mask and d["mask"] is not None else d["im"]

    def draw_line(self):
        ax = self.fl.gca() if self.fl.axes else self.fl.add_subplot()
        self.fl.set_layout_engine("constrained")
        ax.clear()
        self.ax_line = ax
        ax.set_ylim(900, 2500)
        ax.set_xlim(0, core.LINE * 1000)
        for hz in (1200, 1500, 1900, 2300):
            ax.axhline(hz, color="0.6", lw=0.6, ls="--")
        b = np.cumsum([0, core.SYNC, core.PORCH, core.YSCAN, core.SEP, core.SEPP,
                       core.CSCAN]) * 1000
        for v in b[1:-1]:
            ax.axvline(v, color="0.8", lw=0.6)
        for a_, c_, lab in zip(b[:-1], b[1:], ("sync", "", "luminance", "sep", "", "colour")):
            if lab:
                ax.text((a_ + c_) / 2, 2470, lab, ha="center", va="top", fontsize=7,
                        color="0.4")
        ax.set_ylabel("Hz", fontsize=8)
        ax.set_xlabel("ms from the start of the line", fontsize=8)
        ax.tick_params(labelsize=7)
        if self.sel is None:
            ax.set_title("Selected line: none", fontsize=9, loc="left")
            return
        i = self.sel
        r = self.res.recs[self.lr[i]]
        seg = r.f[self.ls[i]:self.ls[i] + int(round(r.T))]
        ax.plot(np.arange(len(seg)) / self.fs * 1000 * (core.LINE * self.fs / r.T), seg,
                lw=0.7, color="C0")
        noise = self.ln[i]
        quality = "good" if noise < core.GATE_HZ else "poor"
        where = f"line {self.ly[i]}" if self.lg[i] >= 0 else "not in any image"
        ax.set_title(f"{where} at {mmss(self.lt[i])} (tx{self.lr[i] + 1}): sync noise "
                     f"{noise:.0f} Hz, SNR {line_snr(noise):.0f} dB, {quality}",
                     fontsize=8, loc="left")

    def redraw(self):
        for fig in (self.ft, self.fi, self.fl):
            fig.canvas.draw_idle()

    # --- selection ---------------------------------------------------------------
    def select_image(self, gi, keep_line=False):
        if not 0 <= gi < len(self.res.images) or gi == self.gi and self.img_art is not None:
            return
        self.gi = gi
        if not (keep_line and self.sel is not None and self.lg[self.sel] == gi):
            self.sel = None
        self.draw_image()
        self.highlight_tx()
        self.mark()
        self.draw_line()
        self.on_image(gi)
        self.redraw()

    def mark(self):
        for m in self.marks:
            try:
                m.remove()
            except (ValueError, NotImplementedError):
                pass
        self.marks = []
        if self.sel is None:
            return
        i, dt = self.sel, core.LINE
        same = np.flatnonzero((self.lg == self.lg[i]) & (self.ly == self.ly[i])) \
            if self.lg[i] >= 0 else np.array([i])
        for ax in (self.ax_spec, self.ax_q):
            self.marks.append(ax.axvline(self.lt[i], color="c", lw=1))
            for j in same:
                self.marks.append(ax.axvspan(self.lt[j], self.lt[j] + dt,
                                             color="w" if ax is self.ax_spec else "k",
                                             alpha=0.5 if j == i else 0.25, lw=0))
        if self.lg[i] == self.gi and self.img_art is not None:
            y = self.ly[i]
            self.marks.append(self.ax_img.axhline(y, color="c", lw=1.2))
            for xx, mk in ((-4, ">"), (core.W + 3, "<")):
                self.marks += self.ax_img.plot([xx], [y], marker=mk, color="c", ms=8,
                                               clip_on=False)

    def select(self, i, recentre=False, zoom=False):
        self.sel = i
        if self.lg[i] >= 0 and self.lg[i] != self.gi:
            self.select_image(int(self.lg[i]), keep_line=True)
        self.mark()
        t = self.lt[i]
        if recentre:
            lo, hi = self.ax_spec.get_xlim()
            w = hi - lo
            if zoom and w > ZOOM_S * 2:
                w = ZOOM_S          # keyboard: zoom in so that moving one line shows
            if zoom or not lo <= t <= hi:
                if not lo + w * 0.15 <= t <= lo + w * 0.85 or hi - lo != w:
                    lo = min(max(0.0, t - w / 2), max(0.0, len(self.res.x) / self.fs - w))
                    self.ax_spec.set_xlim(lo, lo + w)
        same = int(((self.lg == self.lg[i]) & (self.ly == self.ly[i])).sum()) - 1 \
            if self.lg[i] >= 0 else 0
        self.on_status(f"{mmss(t)}: " + (
            f"image {self.lg[i] + 1}, line {self.ly[i]}"
            + (f" (also received {same} more time(s), highlighted)" if same > 0 else "")
            if self.lg[i] >= 0 else "line not placed in any image"))
        self.draw_line()
        self.redraw()

    def toggle_mask(self, on=None):
        self.show_mask = (not self.show_mask) if on is None else on
        if self.img_art is not None:
            self.img_art.set_data(self.image_data())
            self.fi.canvas.draw_idle()

    def home(self):
        self.ax_spec.set_xlim(0, len(self.res.x) / self.fs)
        if self.img_art is not None:
            self.ax_img.set_xlim(-0.5, core.W - 0.5)
            self.ax_img.set_ylim(core.H - 0.5, -0.5)
        self.redraw()

    def disconnect(self):
        for fig, c in self.cids:
            fig.canvas.mpl_disconnect(c)
        self.cids = []

    # --- events --------------------------------------------------------------------
    def nearest_line(self, t):
        k = np.searchsorted(self.lt, t, side="right") - 1
        if len(self.lt) and k >= 0 and t - self.lt[k] <= core.LINE:
            return int(k)
        return None

    @staticmethod
    def tool_active(fig):
        tb = getattr(fig.canvas, "toolbar", None)
        return tb is not None and bool(getattr(tb, "mode", ""))

    def on_click_time(self, ev):
        if self.tool_active(self.ft) or ev.inaxes not in (self.ax_spec, self.ax_q) \
                or ev.xdata is None:
            return
        k = self.nearest_line(ev.xdata)
        if k is None:
            self.on_status(f"{mmss(ev.xdata)}: no decoded line here")
        else:
            self.select(k)

    def on_click_image(self, ev):
        if self.tool_active(self.fi) or ev.inaxes is not self.ax_img or ev.ydata is None \
                or self.gi < 0:
            return
        if ev.dblclick:
            self.home()
            return
        y = int(round(ev.ydata))
        cand = np.flatnonzero((self.lg == self.gi) & (self.ly == y))
        if len(cand) == 0:
            self.on_status(f"image {self.gi + 1}, line {y}: not received")
        else:
            self.select(int(cand[np.argmin(self.ln[cand])]), recentre=True)

    def on_scroll_time(self, ev):
        if ev.inaxes in (self.ax_spec, self.ax_q) and ev.xdata is not None:
            wheel_zoom(self.ax_spec, type("E", (), {"inaxes": self.ax_spec, "xdata": ev.xdata,
                                                    "ydata": 0, "button": ev.button}),
                       both=False)
            self.ft.canvas.draw_idle()

    def on_scroll_image(self, ev):
        if wheel_zoom(self.ax_img, ev):
            self.fi.canvas.draw_idle()

    def first_line(self):
        if self.gi >= 0:
            cand = np.flatnonzero(self.lg == self.gi)
            if len(cand):
                return int(cand[np.argmin(self.ly[cand])])
        return 0 if len(self.lt) else None

    def step_image_line(self, n):
        i = self.sel
        gi, y = self.lg[i], self.ly[i]
        if gi < 0:
            return None
        step = 1 if n > 0 else -1
        target = y + n
        while 0 <= target < core.H:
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
                k = self.first_line()
            else:
                n = (10 if key.startswith("shift+") else 1) \
                    * (1 if base in ("right", "down") else -1)
                if base in ("left", "right"):     # previous/next line in the audio
                    k = self.sel + n
                    k = k if 0 <= k < len(self.lt) else None
                else:                             # line above/below in the image
                    k = self.step_image_line(n)
            if k is not None:
                self.select(k, recentre=True, zoom=True)
        elif key in ("pageup", "pagedown"):
            self.select_image(self.gi + (1 if key == "pagedown" else -1))
        elif key == "home":
            self.home()
        elif key == "m" and self.cleanup:
            self.toggle_mask()


def draw_overview(res, fig, current=-1):
    """All the images in a grid. Returns the axes, one per image."""
    fig.clear()
    fig.set_layout_engine("constrained")
    n = len(res.images)
    if n == 0:
        ax = fig.add_subplot()
        ax.text(0.5, 0.5, "No image found", ha="center", va="center")
        ax.set_axis_off()
        return []
    cols = min(n, 4 if n > 6 else 3)
    rows = -(-n // cols)
    axes = []
    for gi in range(n):
        ax = fig.add_subplot(rows, cols, gi + 1)
        ax.imshow(res.images[gi]["im"], interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        srcs = ", ".join(f"tx{k + 1}" for k in image_sources(res, gi))
        ax.set_title(image_caption(res, gi) + f"\nfrom {srcs}", fontsize=9,
                     color=image_colour(gi), fontweight="bold" if gi == current else "normal")
        for sp in ax.spines.values():
            sp.set_edgecolor(image_colour(gi))
            sp.set_linewidth(3 if gi == current else 1)
        axes.append(ax)
    return axes
