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

from . import __version__, core, orbit
from .result import SPEC_MAX_HZ, line_snr

NOISE_SCALE = (0, 300)   # sync-pulse noise (Hz) mapped onto the colour scale
LINE_CMAP = "RdYlGn_r"
ZOOM_S = 8               # seconds shown around the line when moving with the keys


def metrics_html(res):
    """The measures of a decoded recording, as HTML tables."""
    cl = bool(res.cleanup)
    td = lambda v: f"<td align='right'>{v}</td>"   # noqa: E731
    geo = res.has_geometry
    out = ["<style>td,th{padding:2px 8px} th{text-align:left}</style>",
           context_html(res),
           "<b>Images</b><table><tr><th>#</th><th>from</th>"
           "<th>position</th><th>lines</th><th>good</th><th>SNR dB (median line)</th>"
           + ("<th>reconstructed</th><th>replaced</th><th>smoothing</th>" if cl else "")
           + ("<th>satellite</th>" if geo else "") + "</tr>"]
    for i, (g, d) in enumerate(zip(res.groups, res.images)):
        st = d["stats"]
        src = ", ".join(sorted({f"tx{res.recs.index(s['rec']) + 1}" for s in g}))
        row = [i + 1, src, "from the header" if st["from_header"] else "estimated",
               f"{st['lines']}/240", st["good"],
               f"{st['snr']:.1f}" if st.get("snr") is not None else ""]
        if cl:
            row += [f"{100 * st['reconstructed']:.1f}%", f"{100 * st['replaced']:.1f}%",
                    f"{100 * st['smoothing']:.0f}%"]
        if geo:
            row.append(res.image_geometry(i))
        out.append("<tr>" + "".join(td(v) for v in row) + "</tr>")
    out.append("</table>")
    out.append("<br><b>Transmissions</b><table><tr><th>#</th><th>time</th><th>header</th>"
               "<th>lines</th><th>good</th><th>longest good stretch</th><th>noise /255</th>"
               "<th>SNR dB (good lines)</th><th>edge px</th><th>tone offset Hz</th>"
               "<th>clock ppm</th>"
               + ("<th>noise / edge without cleanup</th>" if cl else "")
               + ("<th>satellite</th>" if geo else "") + "</tr>")
    for k, (r, (p, q)) in enumerate(zip(res.recs, res.tx)):
        m, mp = r.metrics, r.metrics_plain
        total = sum(len(s["t"]) for s in r.segs)
        hdr = ("missing" if r.hdr is None else
               "VIS unreadable" if r.vis is None else
               "Robot36" if r.vis == core.VIS_ROBOT36 else f"VIS {r.vis}")
        row = [f"tx{k + 1}", res.span(p / res.fs, q / res.fs), hdr, total]
        if m:
            row += [f"{m['good']} ({100 * m['good'] / max(total, 1):.0f}%)",
                    core.longest_good_run(r.segs), f"{m['noise']:.1f}", f"{m['snr']:.1f}",
                    f"{m['edge']:.1f}", f"{m['offset']:+.0f}", f"{r.clock_ppm:+.0f}"]
        else:
            row += ["&lt;10", "", "", "", "", "", f"{r.clock_ppm:+.0f}"]
        if cl:
            row.append(f"{mp['noise']:.1f} / {mp['edge']:.1f}" if mp else "")
        if geo:
            row.append(res.tx_geometry(k))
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


def context_html(res):
    """Start time, location, orbital elements and why the geometry is missing."""
    lines = res.ctx.lines(exact_location=True)
    if res.ctx.notes.get("satellite"):
        lines.insert(0, f"Satellite: {res.ctx.notes['satellite']}")
    pk = res.peak()
    if pk is not None:
        lines.append(f"Highest point during the recording: {pk[1]:.0f}° at "
                     f"{res.clock(pk[0])}")
    if not res.has_geometry and not res.ctx.problems:
        lines.append("Pass geometry: add the satellite, the location and its orbital "
                     "elements in Recording &rarr; Reception notes")
    return "<b>Reception</b><br>" + "<br>".join(lines) + "<br><br>"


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
    if res.image_time(gi):
        rows.append(("Received", res.image_time(gi)))
    if res.has_geometry:
        rows.append(("Satellite", res.image_geometry(gi).replace(", ", "<br>")))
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
        tr = [("Time", res.span(p / res.fs, q / res.fs)), ("Header", hdr)]
        if res.has_geometry:
            tr.append(("Satellite", res.tx_geometry(k).replace(", ", "<br>")))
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


def wheel_zoom(ax, x, button, factor=1.25):
    """Zoom the time axis around x with the scroll wheel."""
    k = 1 / factor if button == "up" else factor
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x + (x0 - x) * k, x + (x1 - x) * k)


class Workspace:
    """One decoded recording shown in three figures: the timeline of the whole
    recording (spectrogram and line strip), the image being worked on, and the
    selected line. Selection and keys are shared by all three.

    on_status(text): message for the status bar; on_image(gi): the current
    image changed (to update lists and measures)."""

    def __init__(self, res, fig_time, fig_img, fig_line, on_status=None, on_image=None,
                 on_select=None):
        self.res, self.fs = res, res.fs
        self.ft, self.fi, self.fl = fig_time, fig_img, fig_line
        self.on_status = on_status or (lambda text: None)
        self.on_image = on_image or (lambda gi: None)
        self.on_select = on_select or (lambda i: None)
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
            (self.fi, self.fi.canvas.mpl_connect("button_press_event", self.on_click_image))]
        self.on_status("Click the spectrogram, the line strip or the image; the wheel "
                       "zooms the spectrogram. Keys: left/right = line in the audio, up/down = line in "
                       "the image (Shift = 10), PgUp/PgDn = image, Home = whole view")

    def draw_timeline(self):
        fig, res = self.ft, self.res
        fig.clear()
        fig.set_layout_engine("constrained")
        geo = res.has_geometry
        gs = fig.add_gridspec(3 if geo else 2, 1,
                              height_ratios=[4, 0.6, 1.4] if geo else [4, 0.6])
        self.ax_spec = fig.add_subplot(gs[0])
        self.ax_q = fig.add_subplot(gs[1], sharex=self.ax_spec)
        self.ax_el = fig.add_subplot(gs[2], sharex=self.ax_spec) if geo else None
        self.time_axes = tuple(a for a in (self.ax_spec, self.ax_q, self.ax_el) if a)
        f, t, S = res.spec
        lo, hi = np.percentile(S, [5, 99.7])
        self.ax_spec.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=lo, vmax=hi,
                            extent=[t[0], t[-1], f[0], f[-1]], interpolation="nearest")
        for hz in (1200, 1500, 2300):
            self.ax_spec.axhline(hz, color="w", lw=0.4, alpha=0.35)
        self.ax_spec.set_ylabel("Hz")
        self.ax_spec.set_title("Whole recording: spectrogram and decoded lines (green = "
                               "good, red = lost, grey = not in any image)"
                               + (", satellite elevation" if geo else "")
                               + (" - times in UTC" if res.has_time else ""),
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
        self.ax_spec.set_xlim(0, res.duration)
        cm = matplotlib.colormaps[LINE_CMAP]
        nrm = Normalize(*NOISE_SCALE)
        placed = self.lg >= 0
        self.ax_q.vlines(self.lt[placed], 0, 1, colors=cm(nrm(self.ln[placed])), lw=0.8)
        self.ax_q.vlines(self.lt[~placed], 0, 1, colors="0.6", lw=0.8)
        self.ax_q.set_yticks([])
        self.ax_q.set_ylim(0, 1)
        last = self.ax_el or self.ax_q
        if geo:
            self.ax_q.tick_params(labelbottom=False)
            tt, el = res.track[0], res.track[1]
            self.ax_el.plot(tt, el, color="0.55", lw=0.8)
            self.ax_el.scatter(self.lt[placed], res.lel[placed], s=3, lw=0,
                               c=cm(nrm(self.ln[placed])))
            self.ax_el.axhline(0, color="0.3", lw=0.6)
            top = max(10.0, float(np.max(el)))
            self.ax_el.set_ylim(max(-15.0, min(-2.0, float(np.min(el)))), top * 1.1)
            self.ax_el.set_ylabel("elev. °", fontsize=8)
            self.ax_el.tick_params(labelsize=7)
        last.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: res.clock(v)))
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
        sky = ""
        if self.res.has_geometry:
            sky = (f"\nsatellite at elevation {self.res.lel[i]:.0f}°, azimuth "
                   f"{self.res.laz[i]:.0f}° ({orbit.compass(self.res.laz[i])}), "
                   f"{self.res.lrng[i]:.0f} km")
        ax.set_title(f"{where} at {self.res.clock(self.lt[i], frac=True)} "
                     f"(tx{self.lr[i] + 1}): sync noise {noise:.0f} Hz, "
                     f"SNR {line_snr(noise):.0f} dB, {quality}{sky}",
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
        for ax in self.time_axes:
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
                    lo = min(max(0.0, t - w / 2), max(0.0, self.res.duration - w))
                    self.ax_spec.set_xlim(lo, lo + w)
        same = int(((self.lg == self.lg[i]) & (self.ly == self.ly[i])).sum()) - 1 \
            if self.lg[i] >= 0 else 0
        self.on_status(f"{self.res.clock(t, frac=True)}: " + (
            f"image {self.lg[i] + 1}, line {self.ly[i]}"
            + (f" (also received {same} more time(s), highlighted)" if same > 0 else "")
            if self.lg[i] >= 0 else "line not placed in any image"))
        self.draw_line()
        self.redraw()
        self.on_select(i)

    def toggle_mask(self, on=None):
        self.show_mask = (not self.show_mask) if on is None else on
        if self.img_art is not None:
            self.img_art.set_data(self.image_data())
            self.fi.canvas.draw_idle()

    def home(self):
        self.ax_spec.set_xlim(0, self.res.duration)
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
        if self.tool_active(self.ft) or ev.inaxes not in self.time_axes or ev.xdata is None:
            return
        k = self.nearest_line(ev.xdata)
        if k is None:
            self.on_status(f"{self.res.clock(ev.xdata)}: no decoded line here")
        else:
            self.select(k)

    def on_click_image(self, ev):
        if self.tool_active(self.fi) or ev.inaxes is not self.ax_img or ev.ydata is None \
                or self.gi < 0:
            return
        y = int(round(ev.ydata))
        cand = np.flatnonzero((self.lg == self.gi) & (self.ly == y))
        if len(cand) == 0:
            self.on_status(f"image {self.gi + 1}, line {y}: not received")
        else:
            self.select(int(cand[np.argmin(self.ln[cand])]), recentre=True)

    def on_scroll_time(self, ev):
        if ev.inaxes in self.time_axes and ev.xdata is not None:
            wheel_zoom(self.ax_spec, ev.xdata, ev.button)
            self.ft.canvas.draw_idle()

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


def draw_geometry(res, fig):
    """The pass seen from the station: a sky plot of the satellite's track
    with every decoded line coloured by its quality, and the SNR of each line
    against the elevation. Obstructions and the antenna's pattern show up as
    directions where lines are lost. Returns what mark_geometry and
    pick_geometry need, or None without geometry."""
    fig.clear()
    fig.set_layout_engine("constrained")
    if not res.has_geometry:
        ax = fig.add_subplot()
        why = "<br>".join(res.ctx.problems) or (
            "the start time, the receiving location and the satellite's orbital elements "
            "are needed")
        ax.text(0.5, 0.5, "Pass geometry not available:\n" + why.replace("<br>", "\n")
                + "\n\nAdd them in Recording → Reception notes.",
                ha="center", va="center", wrap=True)
        ax.set_axis_off()
        return None
    cm = matplotlib.colormaps[LINE_CMAP]
    nrm = Normalize(*NOISE_SCALE)
    tt, el, az, _ = res.track
    up = el > -1
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25])
    sky = fig.add_subplot(gs[0], projection="polar")
    sky.set_theta_zero_location("N")
    sky.set_theta_direction(-1)
    sky.set_rlim(0, 90)
    sky.set_rticks([0, 30, 60, 90], labels=["90°", "60°", "30°", "0°"], fontsize=7)
    sky.set_thetagrids(range(0, 360, 45), ["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    th = np.radians(az)
    sky.plot(np.where(up, th, np.nan), 90 - el, color="0.6", lw=1)
    k = np.flatnonzero(up)
    if len(k):
        for j, lab in ((k[0], "start"), (k[-1], "end")):
            sky.annotate(f"{lab} {res.clock(tt[j])}", (th[j], 90 - el[j]), fontsize=7,
                         color="0.35", xytext=(4, 4), textcoords="offset points")
    order = np.argsort(-res.ln)       # good lines drawn last, on top
    sky.scatter(np.radians(res.laz[order]), 90 - res.lel[order], s=6, lw=0,
                c=cm(nrm(res.ln[order])))
    sky.set_title("Sky seen from the station (centre = overhead)\n"
                  "decoded lines: green = good, red = lost", fontsize=9)
    ax = fig.add_subplot(gs[1])
    snr = np.array([line_snr(n) for n in res.ln])
    for gi in sorted(set(res.lg.tolist())):
        m = res.lg == gi
        ax.scatter(res.lel[m], snr[m], s=5, lw=0, color=image_colour(gi),
                   label=f"image {gi + 1}" if gi >= 0 else "not in any image")
    bins = np.arange(0, 95, 5)
    mid, med = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (res.lel >= a) & (res.lel < b)
        if m.sum() >= 5:
            mid.append((a + b) / 2)
            med.append(np.median(snr[m]))
    if mid:
        ax.plot(mid, med, color="k", lw=1.2, marker="o", ms=4, label="median per 5°")
    ax.axhline(line_snr(core.GATE_HZ), color="0.5", ls="--", lw=0.8)
    ax.text(ax.get_xlim()[0], line_snr(core.GATE_HZ), " good above", fontsize=7,
            color="0.4", va="bottom")
    ax.set_xlabel("satellite elevation (°)")
    ax.set_ylabel("line SNR (dB)")
    ax.set_title("SNR of every decoded line against the elevation", fontsize=9, loc="left")
    ax.legend(fontsize=7, loc="lower right", markerscale=2)
    ax.grid(alpha=0.3)
    return dict(sky=sky, snr=ax, snr_db=snr, marks=[])


SEL_COLOUR = "c"   # the selected line, as in the image and the timeline


def mark_geometry(geo, res, i):
    """Show line i (None: no line) on the sky plot and on the SNR plot."""
    if geo is None:
        return
    for m in geo["marks"]:
        m.remove()
    geo["marks"] = []
    if i is None or not np.isfinite(res.lel[i]):
        return
    el, az, snr = res.lel[i], res.laz[i], geo["snr_db"][i]
    sky, ax = geo["sky"], geo["snr"]
    ring = dict(marker="o", ms=11, mfc="none", mec=SEL_COLOUR, mew=2, zorder=5)
    geo["marks"] += sky.plot([np.radians(az)], [90 - el], **ring)
    geo["marks"] += ax.plot([el], [snr], **ring)
    geo["marks"].append(ax.axvline(el, color=SEL_COLOUR, lw=0.8, ls=":", zorder=4))
    what = f"image {res.lg[i] + 1}, line {res.ly[i]}" if res.lg[i] >= 0 else "not in any image"
    text = f"{res.clock(res.lt[i])}  {what}\nelevation {el:.0f}°, {snr:.0f} dB"
    geo["marks"].append(ax.annotate(
        text, (el, snr), xytext=(10, 10), textcoords="offset points", fontsize=8,
        color="k", zorder=6, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=SEL_COLOUR,
                                       alpha=0.9)))
    for m in geo["marks"]:
        m.set_in_layout(False)     # the plots must not move when a line is selected


def pick_geometry(geo, res, ev, radius=12):
    """The decoded line nearest to a click on either plot (within radius
    pixels), or None."""
    if geo is None or ev.inaxes not in (geo["sky"], geo["snr"]):
        return None
    ok = np.isfinite(res.lel)
    if ev.inaxes is geo["sky"]:
        pts = np.column_stack([np.radians(res.laz), 90 - res.lel])
    else:
        pts = np.column_stack([res.lel, geo["snr_db"]])
    xy = ev.inaxes.transData.transform(np.where(ok[:, None], pts, 0))
    d = np.hypot(xy[:, 0] - ev.x, xy[:, 1] - ev.y)
    d[~ok] = np.inf
    k = int(np.argmin(d)) if len(d) else None
    return k if k is not None and d[k] <= radius else None


GEOMETRY_FILE = "pass_geometry.png"


def save_geometry(res, path, exact_location=False, geo=None, dpi=150):
    """Write the pass geometry plots to path (PNG, SVG or PDF, from the
    extension); path must not exist. geo: plots already drawn by
    draw_geometry (as shown, with the selected line); otherwise they are drawn
    afresh without it. Returns path, or None without geometry."""
    if not res.has_geometry:
        return None
    if os.path.exists(path):
        raise FileExistsError(f"{path} already exists: choose another name")
    if geo is None:
        from matplotlib.figure import Figure
        geo = draw_geometry(res, Figure(figsize=(12, 6)))
    sky = geo["sky"]
    fig, title = sky.figure, sky.get_title()
    sky.set_title(f"{res.title}\n{title}", fontsize=9)
    meta = {}
    ext = os.path.splitext(path)[1].lower()
    if ext in (".png", ".svg", ".pdf"):
        desc = "\n".join(res.image_info(None, exact_location))
        meta = {".png": {"Software": f"spoletta {__version__}", "Description": desc},
                ".svg": {"Creator": f"spoletta {__version__}", "Description": desc},
                ".pdf": {"Creator": f"spoletta {__version__}", "Subject": desc}}[ext]
    try:
        fig.savefig(path, dpi=dpi, metadata=meta, bbox_inches="tight", pad_inches=0.2)
    finally:
        sky.set_title(title, fontsize=9)
    return path
