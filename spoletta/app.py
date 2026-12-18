"""Spoletta desktop application (PySide6): open a recording, decode it in the
background, work on one image at a time, save the images found."""

import os
import re
import sys
import traceback
from datetime import datetime, timezone

from PySide6 import QtCore, QtGui, QtWidgets

import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from . import __version__, cache, core, orbit
from . import notes as notes_mod
from .result import PassResult
from .view import (GEOMETRY_FILE, Workspace, draw_geometry, draw_overview, image_colour,
                   image_metrics_html, image_sources, mark_geometry, metrics_html,
                   pick_geometry, save_geometry)

AUDIO_FILTER = "Audio (*.wav *.flac *.ogg *.mp3 *.WAV *.FLAC *.OGG *.MP3);;All files (*)"
CLEANUP_LABELS = {
    "clicks": "Repair FM clicks",
    "noise": "Subtract noise (profile from the quiet parts)",
    "image": "Clean the image (smoothing, impulsive pixels)",
}
HELP_TEXT = """<h3>Using Spoletta</h3>
<p><b>Open</b> a recording of a satellite pass (File &rarr; Open, or drag the file
onto the window). Spoletta finds the Robot36 transmissions and decodes them.</p>
<p>At the top, the <b>whole recording</b>: the spectrogram, coloured bars showing
which image each transmission became, and one mark per decoded line (green =
good, red = lost, grey = not placed in any image).</p>
<p>Below, <b>one image at a time</b>: the list of images on the left (click to
choose, or PgUp/PgDn), the image in the middle, its measures and the detail of
the selected line on the right. <b>View &rarr; Overview</b> shows all the images
together with the full table of measures; click an image to work on it.</p>
<p>Click the spectrogram or the line strip to see which image line that moment
became (the image is chosen for you); click the image to see where its line is
in the audio. The mouse wheel zooms the spectrogram (Home shows it whole); the
image is always shown whole.</p>
<p><b>Keys</b> (click the plots first): left/right = previous/next line in the
audio, up/down = line above/below in the image, Shift = 10 lines, PgUp/PgDn =
previous/next image, Home = whole view, M = mask of modified pixels (when
cleanups are on).</p>
<p><b>Cleanups</b> are off by default: every pixel then comes from the received
signal. Turn them on in the Decoding menu and decode again; their effect is
measured and shown in the mask.</p>
<p><b>Time and pass geometry</b>: when the start of the recording is known
(UTC time in the file name, e.g. <tt>UMKA-1_20261215T202807Z.wav</tt>, or typed
in the notes), the times are shown in UTC. With the receiving location and the
satellite's orbital elements (<b>Recording &rarr; Reception notes</b>) every line
also gets the satellite's elevation, azimuth and range: the elevation is drawn
under the line strip, and <b>View &rarr; Pass geometry</b> shows the sky plot
and the SNR against the elevation. The selected line is circled on both; click
a point there to select its line (the arrow keys work there too).</p>
<p>A decoding is <b>kept</b>: the same recording, with the same cleanups,
opens again in seconds (F5 decodes it again from scratch; Decoding &rarr;
Remove kept decodings empties the cache).</p>
<p><b>Save images</b> writes the images, the masks, the pass geometry plots and
the report into a new folder inside the folder you choose. Nothing is ever overwritten. The saved
files carry only the 4-character locator of your location, unless you choose
otherwise in the File menu.</p>
<p><b>Record from the sound card</b> (Recording menu, Ctrl+R) starts a recorder
that runs on its own: it goes on if this window is closed, writes the audio to
the disk at once, names the file with the UTC start time, and notes every loss
of samples, filling it with silence of the same length.</p>"""


def to_qimage(a):
    a = a.copy(order="C")
    h, w = a.shape[:2]
    return QtGui.QImage(a.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888).copy()


class Worker(QtCore.QThread):
    progress = QtCore.Signal(str, float)
    logged = QtCore.Signal(str)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, path, cleanup, noise_spec=None, use_cache=True, keep=True):
        super().__init__()
        self.path, self.cleanup, self.noise_spec = path, cleanup, noise_spec
        # use_cache False: decode anyway, and replace what was kept. Nothing
        # is kept with a noise profile from another file (not in the fingerprint)
        # or when keep is False (self-test of the packaged builds)
        self.use_cache, self.keep = use_cache, keep
        self.cancel = False

    def step(self, text, frac):
        if self.cancel:
            raise core.Cancelled()
        self.progress.emit(text, frac)

    def run(self):
        hook = self.logged.emit
        core.LOG_HOOKS.append(hook)
        try:
            core.reset_report()
            core.log(f"spoletta {__version__}, cleanups: "
                     f"{', '.join(sorted(self.cleanup)) or 'none'}")
            ctx = load_context(self.path)
            key = None
            if not self.noise_spec and self.keep:
                self.step("Looking for an earlier decoding", 0.0)
                try:
                    key = cache.fingerprint(self.path, self.cleanup)
                except OSError:
                    key = None
            res = cache.load(self.path, key, ctx) if key and self.use_cache else None
            if res is not None:
                core.reset_report()
                for line in res.report:
                    core.log(line)
                for gi, d in enumerate(res.images):
                    core.log(f"Image {gi + 1}: {d['stem']}: {core.stats_text(d['stats'])}")
                core.log(f"Opened from the cache: decoded on {res.cached} "
                         "(Decode again to repeat it)")
            else:
                res = PassResult(self.path, self.cleanup, self.noise_spec, self.step, ctx)
                if key:
                    self.step("Keeping the decoding for next time", 0.99)
                    cache.save(res, key)
            self.done.emit(res)
        except core.Cancelled:
            self.failed.emit("")
        except RuntimeError as e:
            self.failed.emit(str(e))
        except Exception:
            self.failed.emit(traceback.format_exc())
        finally:
            core.LOG_HOOKS.remove(hook)


def load_context(path, nts=None):
    """Notes, start time and geometry of a recording; a problem with them
    never stops the decoding."""
    try:
        return orbit.build_context(path, nts)
    except (ValueError, RuntimeError, OSError) as e:
        c = orbit.Context()
        c.problems.append(str(e))
        return c


def action(menu, text, slot=None, shortcut=None):
    a = QtGui.QAction(text, menu)
    if shortcut is not None:
        a.setShortcut(QtGui.QKeySequence(shortcut))
    if slot is not None:
        a.triggered.connect(slot)
    menu.addAction(a)
    return a


def canvas(fig):
    c = FigureCanvasQTAgg(fig)
    c.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
    c.setMinimumSize(80, 80)
    return c


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QtCore.QSettings("Spoletta", "Spoletta")
        self.result = self.ws = self.worker = None
        self.path = None
        self.smoke_out = None   # self-test of packaged builds: save here, then quit
        self.setWindowTitle("Spoletta")
        self.resize(1360, 920)
        self.setAcceptDrops(True)

        # figures
        self.fig_time = Figure(figsize=(12, 2.4))
        self.fig_img = Figure(figsize=(6, 4.5))
        self.fig_line = Figure(figsize=(4, 2))
        self.fig_over = Figure(figsize=(12, 6))
        self.fig_geo = Figure(figsize=(12, 6))
        self.cv_time, self.cv_img = canvas(self.fig_time), canvas(self.fig_img)
        self.cv_line, self.cv_over = canvas(self.fig_line), canvas(self.fig_over)
        self.cv_over.mpl_connect("button_press_event", self.on_click_overview)
        self.cv_geo = canvas(self.fig_geo)
        self.geo = None
        self.cv_geo.mpl_connect("button_press_event", self.on_click_geometry)
        self.cv_geo.mpl_connect("key_press_event",
                                lambda ev: self.ws is not None and self.ws.on_key(ev))
        self.toolbar = NavigationToolbar2QT(self.cv_time, self)
        self.toolbar.setObjectName("navigation")
        self.toolbar.setWindowTitle("Spectrogram zoom")

        # left: list of images
        self.img_list = QtWidgets.QListWidget()
        self.img_list.setViewMode(QtWidgets.QListView.ViewMode.IconMode)
        self.img_list.setFlow(QtWidgets.QListView.Flow.TopToBottom)
        self.img_list.setWrapping(False)
        self.img_list.setMovement(QtWidgets.QListView.Movement.Static)
        self.img_list.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        self.img_list.setIconSize(QtCore.QSize(160, 120))
        self.img_list.setGridSize(QtCore.QSize(176, 190))
        self.img_list.setWordWrap(True)
        self.img_list.setFixedWidth(196)
        self.img_list.currentRowChanged.connect(self.on_list_row)
        # right: measures of the image and selected line
        self.measures = QtWidgets.QTextBrowser()
        self.measures.setOpenExternalLinks(True)
        right = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        right.addWidget(self.measures)
        right.addWidget(self.cv_line)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 2)
        work = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        work.addWidget(self.img_list)
        work.addWidget(self.cv_img)
        work.addWidget(right)
        work.setStretchFactor(0, 0)
        work.setStretchFactor(1, 3)
        work.setStretchFactor(2, 2)
        work.setSizes([196, 720, 440])
        # overview page: all images and the full table
        self.all_measures = QtWidgets.QTextBrowser()
        over = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        over.addWidget(self.cv_over)
        over.addWidget(self.all_measures)
        over.setStretchFactor(0, 3)
        over.setStretchFactor(1, 2)
        over.setSizes([420, 300])
        self.pages = QtWidgets.QStackedWidget()
        self.pages.addWidget(work)
        self.pages.addWidget(over)
        self.pages.addWidget(self.cv_geo)
        main = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        main.addWidget(self.cv_time)
        main.addWidget(self.pages)
        main.setStretchFactor(0, 1)
        main.setStretchFactor(1, 3)
        main.setSizes([230, 650])
        self.main = main

        welcome = QtWidgets.QLabel(
            "<h2>Spoletta</h2><p>SSTV Robot36 decoder for weak satellite recordings</p>"
            "<p>Open a recording with <b>File &rarr; Open</b> or drag it here.</p>")
        welcome.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(welcome)
        self.stack.addWidget(main)
        self.setCentralWidget(self.stack)

        # report panel
        self.report = QtWidgets.QPlainTextEdit(readOnly=True)
        self.report.setFont(QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.SystemFont.FixedFont))
        dock = QtWidgets.QDockWidget("Report", self)
        dock.setObjectName("report")
        dock.setWidget(self.report)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        dock.hide()

        # status bar: progress and cancel
        self.bar = QtWidgets.QProgressBar(maximumWidth=260, maximum=1000)
        self.bar.hide()
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.hide()
        self.cancel_btn.clicked.connect(self.cancel)
        self.statusBar().addPermanentWidget(self.bar)
        self.statusBar().addPermanentWidget(self.cancel_btn)

        # menus and toolbar
        m = self.menuBar().addMenu("&File")
        self.act_open = action(m, "&Open recording...", self.open_dialog,
                               QtGui.QKeySequence.StandardKey.Open)
        self.act_save = action(m, "&Save images...", self.save_dialog,
                               QtGui.QKeySequence.StandardKey.Save)
        self.act_save_geo = action(m, "Save the pass &geometry plots...",
                                   self.save_geometry_dialog)
        self.act_again = action(m, "&Decode again", self.decode_again,
                                QtGui.QKeySequence("F5"))
        m.addSeparator()
        self.act_exact = action(m, "Include the &exact location in saved files")
        self.act_exact.setCheckable(True)
        self.act_exact.setChecked(self.settings.value("exact_location", False, bool))
        self.act_exact.toggled.connect(
            lambda on: self.settings.setValue("exact_location", on))
        m.addSeparator()
        action(m, "&Quit", self.close, QtGui.QKeySequence.StandardKey.Quit)
        m = self.menuBar().addMenu("&Recording")
        action(m, "&Record from the sound card...", self.recorder_window,
               QtGui.QKeySequence("Ctrl+R"))
        m.addSeparator()
        self.act_notes = action(m, "Reception &notes...", self.notes_dialog,
                                QtGui.QKeySequence("Ctrl+I"))
        self.act_stations = action(m, "&Station profiles...", self.stations_dialog)
        m = self.menuBar().addMenu("&Decoding")
        saved = set(self.settings.value("cleanups", "", str).split(",")) - {""}
        self.act_clean = {}
        for key, label in CLEANUP_LABELS.items():
            a = action(m, label)
            a.setCheckable(True)
            a.setChecked(key in saved)
            a.toggled.connect(self.cleanups_changed)
            self.act_clean[key] = a
        m.addSeparator()
        info = action(m, "Cleanups are off by default: every pixel comes from the signal")
        info.setEnabled(False)
        m.addSeparator()
        action(m, "&Remove kept decodings", self.clear_cache).setToolTip(
            f"Decodings are kept in {cache.cache_dir()} so that a recording opens again "
            "in seconds; the oldest go above 1 GB")
        m = self.menuBar().addMenu("&View")
        group = QtGui.QActionGroup(self)
        self.act_image = action(m, "&One image", lambda: self.show_page(0),
                                QtGui.QKeySequence("Ctrl+1"))
        self.act_over = action(m, "O&verview of all images", lambda: self.show_page(1),
                               QtGui.QKeySequence("Ctrl+2"))
        self.act_geo = action(m, "Pass &geometry", lambda: self.show_page(2),
                              QtGui.QKeySequence("Ctrl+3"))
        for a in (self.act_image, self.act_over, self.act_geo):
            a.setCheckable(True)
            group.addAction(a)
        self.act_image.setChecked(True)
        m.addSeparator()
        self.act_prev = action(m, "&Previous image", lambda: self.step_image(-1),
                               QtGui.QKeySequence("PgUp"))
        self.act_next = action(m, "&Next image", lambda: self.step_image(1),
                               QtGui.QKeySequence("PgDown"))
        self.act_mask = action(m, "Show the &mask of modified pixels", self.toggle_mask,
                               QtGui.QKeySequence("M"))
        self.act_mask.setCheckable(True)
        m.addSeparator()
        m.addAction(dock.toggleViewAction())
        m = self.menuBar().addMenu("&Help")
        action(m, "&How to use", self.show_help, QtGui.QKeySequence.StandardKey.HelpContents)
        action(m, "&About Spoletta", self.show_about)

        tb = self.addToolBar("Main")
        tb.setObjectName("main")
        tb.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        st = self.style()
        self.act_open.setIcon(st.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_DialogOpenButton))
        self.act_save.setIcon(st.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_DialogSaveButton))
        tb.addAction(self.act_open)
        tb.addAction(self.act_save)
        tb.addSeparator()
        tb.addAction(self.act_image)
        tb.addAction(self.act_over)
        tb.addAction(self.act_geo)
        tb.addSeparator()
        tb.addAction(self.act_notes)
        self.addToolBar(self.toolbar)
        self.update_actions()
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)

    # --- state -----------------------------------------------------------------
    def cleanups(self):
        return frozenset(k for k, a in self.act_clean.items() if a.isChecked())

    def busy(self):
        return self.worker is not None

    def update_actions(self):
        has = self.result is not None and not self.busy()
        self.act_open.setEnabled(not self.busy())
        self.act_save.setEnabled(has)
        self.act_save_geo.setEnabled(has and self.result.has_geometry)
        self.act_again.setEnabled(self.path is not None and not self.busy())
        n = len(self.result.images) if self.result is not None else 0
        for a in (self.act_image, self.act_over, self.act_geo, self.act_notes):
            a.setEnabled(has)
        self.act_prev.setEnabled(has and n > 1)
        self.act_next.setEnabled(has and n > 1)
        self.act_mask.setEnabled(has and bool(self.result.cleanup))

    def cleanups_changed(self):
        self.settings.setValue("cleanups", ",".join(sorted(self.cleanups())))
        if self.result is not None and self.result.cleanup != self.cleanups():
            self.statusBar().showMessage("Cleanups changed: Decode again (F5) to apply them")

    # --- opening and decoding ------------------------------------------------------
    def open_dialog(self):
        start = self.settings.value("open_dir", os.path.expanduser("~"), str)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open recording", start,
                                                        AUDIO_FILTER)
        if path:
            self.settings.setValue("open_dir", os.path.dirname(path))
            self.decode(path)

    def decode_again(self):
        """Decode from scratch, without the kept decoding (which is replaced)."""
        if self.path:
            self.decode(self.path, use_cache=False)

    def clear_cache(self):
        mb = cache.size() / 2**20
        cache.clear()
        self.statusBar().showMessage(f"Kept decodings removed ({mb:.0f} MB)")

    def decode(self, path, noise_spec=None, use_cache=True):
        if self.busy():
            return
        self.path = path
        self.report.clear()
        self.setWindowTitle(f"Spoletta - {os.path.basename(path)}")
        self.worker = Worker(path, self.cleanups(), noise_spec, use_cache=use_cache,
                             keep=not self.smoke_out)
        self.worker.progress.connect(self.on_progress)
        self.worker.logged.connect(self.report.appendPlainText)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.on_worker_finished)
        self.bar.setValue(0)
        self.bar.show()
        self.cancel_btn.show()
        self.statusBar().showMessage(f"Decoding {os.path.basename(path)}...")
        self.update_actions()
        self.worker.start()

    def cancel(self):
        if self.worker is not None:
            self.worker.cancel = True
            self.statusBar().showMessage("Cancelling after the current step...")

    def on_progress(self, text, frac):
        self.bar.setValue(int(frac * 1000))
        self.statusBar().showMessage(text + "...")

    def on_done(self, res):
        if self.smoke_out:
            out = new_folder(self.smoke_out, "smoke")
            written = res.save(out)
            plot = save_geometry(res, os.path.join(out, GEOMETRY_FILE))
            geo = plot is not None or not os.path.exists(notes_mod.notes_path(res.path))
            print(f"smoke test: {len(written)} image(s) saved, pass geometry "
                  f"{'computed and plotted' if plot else 'missing: ' + '; '.join(res.ctx.problems)}",
                  flush=True)
            QtWidgets.QApplication.exit(0 if written and geo else 1)
            return
        if self.ws is not None:
            self.ws.disconnect()
        self.result = res
        self.geo = None
        self.ws = Workspace(res, self.fig_time, self.fig_img, self.fig_line,
                            on_status=self.statusBar().showMessage,
                            on_image=self.on_image_changed,
                            on_select=self.on_line_selected)
        self.ws.build()
        self.toolbar.update()          # forget the zoom history of the last recording
        self.toolbar.push_current()    # Home = the whole recording
        self.fill_list()
        self.all_measures.setHtml(metrics_html(res))
        self.act_mask.setChecked(False)
        self.stack.setCurrentIndex(1)
        self.show_page(0)
        self.on_image_changed(self.ws.gi)
        for c in (self.cv_time, self.cv_img, self.cv_line):
            c.draw_idle()
        self.cv_img.setFocus()
        n, t = len(res.images), len(res.tx)
        hint = (" - add the satellite and location in Recording → Reception notes for the "
                "pass geometry" if not res.has_geometry else "")
        self.statusBar().showMessage(
            f"{n} image{'s' if n != 1 else ''} found in {t} transmission{'s' if t != 1 else ''}"
            + (f" (decoded on {res.cached}, kept: F5 decodes again)" if res.cached else "")
            + (hint or " - click the plots, or use the arrow keys"))

    def fill_list(self):
        res = self.result
        self.img_list.blockSignals(True)
        self.img_list.clear()
        for gi, d in enumerate(res.images):
            st = d["stats"]
            snr = f"SNR {st['snr']:.0f} dB" if st.get("snr") is not None else ""
            srcs = ", ".join(f"tx{k + 1}" for k in image_sources(res, gi))
            item = QtWidgets.QListWidgetItem(
                QtGui.QIcon(QtGui.QPixmap.fromImage(to_qimage(d["im"]))),
                f"Image {gi + 1} · {srcs}\n{st['good']}/240 good · {snr}")
            item.setForeground(QtGui.QBrush(QtGui.QColor(image_colour(gi))))
            self.img_list.addItem(item)
        self.img_list.blockSignals(False)
        if res.images:
            self.img_list.setCurrentRow(0)

    def on_list_row(self, row):
        if self.ws is not None and row >= 0:
            self.ws.select_image(row)

    def on_image_changed(self, gi):
        if self.result is None or gi < 0:
            self.measures.clear()
            return
        self.measures.setHtml(image_metrics_html(self.result, gi))
        if self.img_list.currentRow() != gi:
            self.img_list.blockSignals(True)
            self.img_list.setCurrentRow(gi)
            self.img_list.blockSignals(False)
        if self.pages.currentIndex() == 1:
            draw_overview(self.result, self.fig_over, gi)
            self.cv_over.draw_idle()

    def step_image(self, n):
        if self.ws is not None:
            self.ws.select_image(self.ws.gi + n)

    def show_page(self, k):
        if self.result is None:
            return
        self.pages.setCurrentIndex(k)
        (self.act_image, self.act_over, self.act_geo)[k].setChecked(True)
        if k == 1:
            self.over_axes = draw_overview(self.result, self.fig_over, self.ws.gi)
            self.cv_over.draw_idle()
        elif k == 2:
            self.geo = draw_geometry(self.result, self.fig_geo)
            mark_geometry(self.geo, self.result, self.ws.sel)
            self.cv_geo.draw_idle()

    def on_line_selected(self, i):
        if self.pages.currentIndex() == 2 and self.geo is not None:
            mark_geometry(self.geo, self.result, i)
            self.cv_geo.draw_idle()

    def on_click_geometry(self, ev):
        """Click a point of the sky plot or of the SNR plot: select that line."""
        k = pick_geometry(self.geo, self.result, ev)
        if k is not None and self.ws is not None:
            self.ws.select(k, recentre=True)

    def on_click_overview(self, ev):
        axes = getattr(self, "over_axes", [])
        if ev.inaxes in axes:
            self.ws.select_image(axes.index(ev.inaxes))
            self.show_page(0)

    def toggle_mask(self):
        if self.ws is not None and self.result.cleanup:
            self.ws.toggle_mask(self.act_mask.isChecked())

    def on_failed(self, msg):
        if self.smoke_out:
            print(f"smoke test failed: {msg}", flush=True)
            QtWidgets.QApplication.exit(1)
            return
        if not msg:
            self.statusBar().showMessage("Decoding cancelled")
            return
        self.statusBar().showMessage("Decoding failed")
        self.report.appendPlainText(msg)
        QtWidgets.QMessageBox.warning(self, "Spoletta", msg.strip().splitlines()[-1])

    def on_worker_finished(self):
        self.worker = None
        self.bar.hide()
        self.cancel_btn.hide()
        self.update_actions()

    # --- saving ----------------------------------------------------------------------
    def save_dialog(self):
        if self.result is None:
            return
        start = self.settings.value("save_dir", os.path.dirname(self.result.path), str)
        parent = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose where to save the images", start)
        if not parent:
            return
        self.settings.setValue("save_dir", parent)
        outdir = new_folder(parent, os.path.splitext(self.result.title)[0] + "_spoletta")
        try:
            exact = self.act_exact.isChecked()
            core.reset_report()
            core.REPORT.extend(self.result.report)
            core.REPORT.extend(self.result.context_report(exact))
            written = self.result.save(outdir, exact_location=exact)
            plot = save_geometry(self.result, os.path.join(outdir, GEOMETRY_FILE), exact)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Spoletta", f"Could not save: {e}")
            return
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Spoletta")
        box.setText(f"Saved {len(written)} image{'s' if len(written) != 1 else ''}"
                    + (", the pass geometry plots" if plot else "")
                    + f" and the report in:\n{outdir}")
        opener = box.addButton("Open folder", QtWidgets.QMessageBox.ButtonRole.ActionRole)
        box.addButton(QtWidgets.QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() is opener:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(outdir))

    def save_geometry_dialog(self):
        """Save the pass geometry plots as shown (with the selected line)."""
        if self.result is None or not self.result.has_geometry:
            return
        start = self.settings.value("save_dir", os.path.dirname(self.result.path), str)
        stem = os.path.splitext(self.result.title)[0]
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the pass geometry plots",
            os.path.join(start, f"{stem}_pass_geometry.png"),
            "PNG image (*.png);;SVG drawing (*.svg);;PDF (*.pdf)")
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".png"
        if self.pages.currentIndex() != 2:
            self.show_page(2)
        try:
            save_geometry(self.result, path, self.act_exact.isChecked(), geo=self.geo)
        except (OSError, ValueError) as e:
            QtWidgets.QMessageBox.warning(self, "Spoletta", f"Could not save: {e}")
            return
        self.cv_geo.draw_idle()
        self.settings.setValue("save_dir", os.path.dirname(path))
        self.statusBar().showMessage(f"Pass geometry plots saved in {path}")

    # --- notes and geometry -------------------------------------------------------------
    def notes_dialog(self):
        if self.result is None:
            return
        dlg = NotesDialog(self, self.result.path)
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        try:
            notes_mod.save_notes(self.result.path, dlg.values())
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Spoletta", f"Could not save the notes: {e}")
            return
        self.apply_context(load_context(self.result.path))

    def stations_dialog(self):
        StationsDialog(self).exec()

    def apply_context(self, ctx):
        """New notes or geometry: redraw what shows them, no new decoding."""
        res, ws = self.result, self.ws
        res.set_context(ctx)
        ws.draw_timeline()
        ws.marks = []
        ws.mark()
        ws.draw_line()
        ws.redraw()
        self.toolbar.update()
        self.toolbar.push_current()
        self.all_measures.setHtml(metrics_html(res))
        self.on_image_changed(ws.gi)
        if self.pages.currentIndex() == 2:
            self.show_page(2)
        self.update_actions()
        msg = ("Pass geometry computed" if res.has_geometry else
               "Notes saved" + (": " + "; ".join(ctx.problems) if ctx.problems else ""))
        self.statusBar().showMessage(msg)

    # --- misc --------------------------------------------------------------------------
    def show_help(self):
        QtWidgets.QMessageBox.information(self, "How to use Spoletta", HELP_TEXT)

    def show_about(self):
        QtWidgets.QMessageBox.about(
            self, "About Spoletta",
            f"<h3>Spoletta {__version__}</h3><p>SSTV Robot36 decoder for weak satellite "
            "recordings.</p><p><i>Spoletta</i> is Italian for the shuttle of a loom, "
            "which weaves the cloth line after line.</p>"
            "<p>MIT license &middot; <a href='https://github.com/fedeb95/spoletta'>"
            "github.com/fedeb95/spoletta</a></p>")

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls() and not self.busy():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        urls = [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]
        if urls:
            self.decode(urls[0])

    def recorder_window(self):
        from .live import RecorderWindow
        if getattr(self, "rec_win", None) is None:
            self.rec_win = RecorderWindow(self)
        self.rec_win.show()
        self.rec_win.raise_()
        self.rec_win.activateWindow()

    def closeEvent(self, ev):
        from . import record
        if record.is_running() and not os.environ.get("SPOLETTA_SMOKE_TEST"):
            box = QtWidgets.QMessageBox(
                QtWidgets.QMessageBox.Icon.Question, "Spoletta",
                "A recording is going on. It can go on without the window (open "
                "Recording → Record from the sound card again to see it or stop it).", parent=self)
            keep = box.addButton("Keep recording", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
            stop = box.addButton("Stop the recording", QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() not in (keep, stop):
                ev.ignore()
                return
            if box.clickedButton() is stop:
                record.request_stop()
        if getattr(self, "rec_win", None) is not None:
            self.rec_win.close()
        self.settings.setValue("geometry", self.saveGeometry())
        if self.worker is not None:
            self.worker.cancel = True
            self.worker.wait(120000)
        super().closeEvent(ev)


class StartEdit(QtWidgets.QWidget):
    """Start of the recording, picked with a calendar and a clock in UTC or in
    the computer's local time; kept in the notes as UTC (ISO 8601, Z).
    Unticked: the start comes from the file name, or is unknown."""

    def __init__(self, path, value=""):
        super().__init__()
        self.settings = QtCore.QSettings("Spoletta", "Spoletta")
        self.known = QtWidgets.QCheckBox("Known")
        self.known.setToolTip("Tick to give the start of the recording by hand")
        self.dt = QtWidgets.QDateTimeEdit()
        self.dt.setCalendarPopup(True)
        self.dt.setDisplayFormat("yyyy-MM-dd   HH:mm:ss")
        self.dt.setToolTip("Click a part (day, hour, minute...) and use the arrows or "
                           "the wheel, or type it; the small arrow opens a calendar")
        self.zone = QtWidgets.QComboBox()
        self.zone.addItem("UTC", "utc")
        self.zone.addItem(f"local time ({self.local_name()})", "local")
        self.zone.setCurrentIndex(max(0, self.zone.findData(
            self.settings.value("start_zone", "local", str))))
        self.info = QtWidgets.QLabel()
        self.info.setStyleSheet("color: gray")
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.known)
        row.addWidget(self.dt, 1)
        row.addWidget(self.zone)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(row)
        lay.addWidget(self.info)
        t = orbit.start_from_name(path)
        self.how = "the file name"
        if t is None:
            t = orbit.start_from_bext(path)
            self.how = "the WAV bext chunk (time zone not stated)"
        self.from_file = t
        if t is None:          # a date in the file name is a good place to start
            m = re.search(r"(20\d{2})-?(\d{2})-?(\d{2})", os.path.basename(path))
            try:
                t = datetime(*map(int, m.groups())) if m else None
            except ValueError:
                t = None
            t = (t or datetime.now()).replace(hour=0, minute=0, second=0, microsecond=0)
            self.show_naive(t)
        else:
            self.show_utc(t)
        self.known.toggled.connect(self.update_info)
        self.dt.dateTimeChanged.connect(self.update_info)
        self.zone.currentIndexChanged.connect(self.zone_changed)
        self.setText(value)

    @staticmethod
    def local_name():
        off = datetime.now().astimezone().strftime("%z")
        return f"UTC{off[:3]}:{off[3:]}" if off else "unknown"

    def naive(self):
        q = self.dt.dateTime()
        d, t = q.date(), q.time()
        return datetime(d.year(), d.month(), d.day(), t.hour(), t.minute(), t.second())

    def show_naive(self, t):
        self.dt.setDateTime(QtCore.QDateTime(QtCore.QDate(t.year, t.month, t.day),
                                             QtCore.QTime(t.hour, t.minute, t.second)))

    def show_utc(self, t):
        """Show a UTC time in the chosen zone."""
        if self.zone.currentData() == "local":
            t = t.astimezone()
        self.show_naive(t.replace(tzinfo=None))

    def utc(self):
        t = self.naive()
        if self.zone.currentData() == "local":
            return t.astimezone().astimezone(timezone.utc)   # daylight saving of that day
        return t.replace(tzinfo=timezone.utc)

    def zone_changed(self):
        """Same moment, shown in the other zone."""
        self.settings.setValue("start_zone", self.zone.currentData())
        self.dt.blockSignals(True)
        t = self.naive()
        old = "utc" if self.zone.currentData() == "local" else "local"
        t = t.replace(tzinfo=timezone.utc) if old == "utc" else t.astimezone()
        self.show_utc(t.astimezone(timezone.utc))
        self.dt.blockSignals(False)
        self.update_info()

    def text(self):
        return f"{self.utc():%Y-%m-%dT%H:%M:%SZ}" if self.known.isChecked() else ""

    def setText(self, value):
        if value:
            self.show_utc(orbit.parse_start(value))
        self.known.setChecked(bool(value))
        self.update_info()

    def update_info(self):
        on = self.known.isChecked()
        self.dt.setEnabled(on)
        self.zone.setEnabled(on)
        if on:
            u = self.utc()
            other = (f"{u.astimezone():%Y-%m-%d %H:%M:%S} local time"
                     if self.zone.currentData() == "utc" else orbit.format_utc(u))
            self.info.setText(f"= {other}")
        elif self.from_file is not None:
            self.info.setText(f"From {self.how}: {orbit.format_utc(self.from_file)}")
        else:
            self.info.setText("Unknown: times are counted from the start of the file")


class NotesDialog(QtWidgets.QDialog):
    """The reception notes of a recording: satellite, start time, location,
    station, orbital elements. Kept in REC.wav.spoletta.json next to it."""

    def __init__(self, parent, path):
        super().__init__(parent)
        self.path = path
        self.setWindowTitle(f"Reception notes - {os.path.basename(path)}")
        self.resize(620, 760)
        try:
            self.notes = notes_mod.load_notes(path)
        except RuntimeError as e:
            QtWidgets.QMessageBox.warning(self, "Spoletta", str(e))
            self.notes = {}
        try:
            self.stations = notes_mod.load_stations()
        except RuntimeError as e:
            QtWidgets.QMessageBox.warning(self, "Spoletta", str(e))
            self.stations = {}
        form = QtWidgets.QFormLayout()
        self.edits = {}
        for key, label in notes_mod.FIELDS:
            if key == "station":
                w = QtWidgets.QComboBox()
                w.addItem("(none)", "")
                for name in self.stations:
                    w.addItem(name, name)
                cur = self.notes.get("station", "")
                if cur and cur not in self.stations:
                    w.addItem(f"{cur} (profile not found)", cur)
                w.setCurrentIndex(max(0, w.findData(cur)))
                w.currentIndexChanged.connect(self.station_changed)
                row = QtWidgets.QHBoxLayout()
                row.addWidget(w, 1)
                b = QtWidgets.QPushButton("Save as profile...")
                b.clicked.connect(self.save_profile)
                row.addWidget(b)
                form.addRow(label, row)
            elif key == "start":
                try:
                    w = StartEdit(path, self.notes.get(key, ""))
                except ValueError:
                    w = StartEdit(path)
                form.addRow(label, w)
            elif key in ("text", "recording"):
                w = QtWidgets.QPlainTextEdit(self.notes.get(key, ""))
                w.setMaximumHeight(80)
                form.addRow(label, w)
            else:
                w = QtWidgets.QLineEdit(self.notes.get(key, ""))
                form.addRow(label, w)
            self.edits[key] = w
        self.edits["locator"].setToolTip("Maidenhead locator, e.g. JN61fv. Latitude and "
                                         "longitude, when given, are used instead.")
        self.edits["frequency"].setPlaceholderText("e.g. 437.625")
        self.station_changed()

        self.tle = QtWidgets.QPlainTextEdit(self.notes.get("tle", ""))
        self.tle.setFont(QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.SystemFont.FixedFont))
        self.tle.setPlaceholderText("Two-line elements of the satellite (name line "
                                    "optional), downloaded or pasted")
        self.tle.setMaximumHeight(90)
        dl = QtWidgets.QPushButton("Download from CelesTrak")
        dl.setToolTip("Sends only the satellite's name or NORAD number")
        dl.clicked.connect(self.download)
        ld = QtWidgets.QPushButton("Load from file...")
        ld.clicked.connect(self.load_file)
        brow = QtWidgets.QHBoxLayout()
        brow.addWidget(dl)
        brow.addWidget(ld)
        brow.addStretch(1)
        self.tle_info = QtWidgets.QLabel()
        self.tle_info.setWordWrap(True)
        self.tle.textChanged.connect(self.show_tle)
        self.show_tle()

        inner = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(inner)
        lay.addLayout(form)
        lay.addWidget(QtWidgets.QLabel("<b>Orbital elements</b> (for the pass geometry)"))
        lay.addWidget(self.tle)
        lay.addLayout(brow)
        lay.addWidget(self.tle_info)
        note = QtWidgets.QLabel(
            "<span style='color:gray'>The notes are kept next to the recording, in "
            f"{os.path.basename(notes_mod.notes_path(path))}; the recording is not "
            "modified. Your location stays on this computer: CelesTrak receives only the "
            "satellite's name or number, and saved images and reports carry only the "
            "4-character locator unless you choose otherwise (File menu).</span>")
        note.setWordWrap(True)
        lay.addWidget(note)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Save
                                         | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        outer = QtWidgets.QVBoxLayout(self)
        outer.addWidget(scroll)
        outer.addWidget(box)

    def values(self):
        out = {}
        for key, w in self.edits.items():
            if isinstance(w, QtWidgets.QComboBox):
                out[key] = w.currentData() or ""
            elif isinstance(w, QtWidgets.QPlainTextEdit):
                out[key] = w.toPlainText()
            else:
                out[key] = w.text()
        out["tle"] = self.tle.toPlainText()
        return notes_mod.clean(out)

    def station_changed(self):
        """Show the profile's values as placeholders of the empty fields."""
        prof = self.stations.get(self.edits["station"].currentData() or "", {})
        for key in notes_mod.STATION_FIELDS:
            self.edits[key].setPlaceholderText(f"{prof[key]} (from the profile)"
                                               if key in prof else "")

    def save_profile(self):
        v = self.values()
        fields = {k: v[k] for k in notes_mod.STATION_FIELDS if k in v}
        if not fields:
            QtWidgets.QMessageBox.information(
                self, "Spoletta", "Fill in the location or the equipment first: they are "
                "what a station profile remembers.")
            return
        name, ok = QtWidgets.QInputDialog.getText(
            self, "Station profile", "Name of the profile (e.g. Home, Portable):",
            text=v.get("station", ""))
        name = name.strip()
        if not ok or not name:
            return
        self.stations[name] = fields
        try:
            notes_mod.save_stations(self.stations)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Spoletta", f"Could not save: {e}")
            return
        combo = self.edits["station"]
        if combo.findData(name) < 0:
            combo.addItem(name, name)
        combo.setCurrentIndex(combo.findData(name))
        for k in fields:       # now they come from the profile
            self.edits[k].clear()
        self.station_changed()

    def show_tle(self):
        tles = orbit.read_tles(self.tle.toPlainText())
        if not self.tle.toPlainText().strip():
            self.tle_info.setText("")
        elif not tles:
            self.tle_info.setText("<span style='color:#c00'>No valid TLE in the text</span>")
        else:
            t = tles[0]
            self.tle_info.setText(f"{t[0]}, NORAD {orbit.tle_norad(t)}, epoch "
                                  f"{orbit.format_utc(orbit.tle_epoch(t), False)}"
                                  + (f" (+{len(tles) - 1} more sets)" if len(tles) > 1 else ""))

    def start_time(self):
        txt = self.edits["start"].text().strip()
        if txt:
            return orbit.parse_start(txt)
        return orbit.start_from_name(self.path) or orbit.start_from_bext(self.path)

    def download(self):
        v = self.values()
        sat = v.get("norad") or v.get("satellite")
        if not sat:
            QtWidgets.QMessageBox.information(self, "Spoletta",
                                              "Write the satellite's name or NORAD number "
                                              "first.")
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            tles = orbit.download_tle(sat)
        except (RuntimeError, ValueError) as e:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, "Spoletta", str(e))
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self.use_tles(tles, sat)

    def load_file(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Orbital elements", os.path.dirname(self.path),
            "TLE (*.tle *.txt *.3le);;All files (*)")
        if not fn:
            return
        try:
            with open(fn, encoding="utf-8", errors="replace") as fh:
                tles = orbit.read_tles(fh.read())
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Spoletta", str(e))
            return
        v = self.values()
        self.use_tles(tles, v.get("norad") or v.get("satellite"))

    def use_tles(self, tles, sat):
        """Keep the set of the satellite nearest to the recording's date."""
        try:
            start = self.start_time()
        except ValueError:
            start = None
        try:
            one = len({orbit.tle_norad(t) for t in tles}) == 1
            t = orbit.pick_tle(tles, None if one else sat, start)
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Spoletta", str(e))
            return
        self.tle.setPlainText(orbit.tle_text(t))
        if not self.edits["norad"].text():
            self.edits["norad"].setText(str(orbit.tle_norad(t)))
        if start is not None and abs((orbit.tle_epoch(t) - start).days) > orbit.OLD_TLE_DAYS:
            QtWidgets.QMessageBox.information(
                self, "Spoletta",
                f"These elements are from {orbit.tle_epoch(t):%Y-%m-%d}, "
                f"{abs((orbit.tle_epoch(t) - start).days)} days away from the recording: "
                "positions may be off. For an old recording, load elements from the day "
                "of the pass (e.g. from Space-Track) from a file.")

    def accept(self):
        v = self.values()
        try:
            notes_mod.location(v)
            for k in ("frequency", "altitude"):
                if v.get(k):
                    float(v[k])
            if v.get("tle") and not orbit.read_tles(v["tle"]):
                raise ValueError("the orbital elements are not a valid TLE")
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Spoletta", str(e))
            return
        super().accept()


class StationsDialog(QtWidgets.QDialog):
    """Create, change and delete the station profiles."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Station profiles")
        self.resize(640, 420)
        try:
            self.stations = notes_mod.load_stations()
        except RuntimeError as e:
            QtWidgets.QMessageBox.warning(self, "Spoletta", str(e))
            self.stations = {}
        self.list = QtWidgets.QListWidget()
        self.list.addItems(list(self.stations))
        self.list.currentTextChanged.connect(self.show_profile)
        form = QtWidgets.QFormLayout()
        self.edits = {}
        for k in notes_mod.STATION_FIELDS:
            self.edits[k] = QtWidgets.QLineEdit()
            form.addRow(notes_mod.LABELS[k], self.edits[k])
        new = QtWidgets.QPushButton("New...")
        new.clicked.connect(self.new_profile)
        delete = QtWidgets.QPushButton("Delete")
        delete.clicked.connect(self.delete_profile)
        save = QtWidgets.QPushButton("Save")
        save.clicked.connect(self.save_profile)
        buttons = QtWidgets.QHBoxLayout()
        for b in (new, delete, save):
            buttons.addWidget(b)
        right = QtWidgets.QVBoxLayout()
        right.addLayout(form)
        right.addLayout(buttons)
        right.addStretch(1)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.list, 1)
        top.addLayout(right, 2)
        close = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(QtWidgets.QLabel(
            f"<span style='color:gray'>Kept on this computer in "
            f"{notes_mod.stations_path()}</span>"))
        lay.addWidget(close)
        if self.stations:
            self.list.setCurrentRow(0)

    def show_profile(self, name):
        d = self.stations.get(name, {})
        for k, w in self.edits.items():
            w.setText(d.get(k, ""))

    def new_profile(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "Station profile", "Name:")
        name = name.strip()
        if ok and name and name not in self.stations:
            self.stations[name] = {}
            self.list.addItem(name)
            self.list.setCurrentRow(self.list.count() - 1)

    def delete_profile(self):
        item = self.list.currentItem()
        if item is None:
            return
        self.stations.pop(item.text(), None)
        self.list.takeItem(self.list.row(item))
        self.write()

    def save_profile(self):
        item = self.list.currentItem()
        if item is None:
            return
        d = notes_mod.clean({k: w.text() for k, w in self.edits.items()})
        try:
            notes_mod.location(d)
            if d.get("altitude"):
                float(d["altitude"])
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Spoletta", str(e))
            return
        self.stations[item.text()] = d
        self.write()

    def write(self):
        try:
            notes_mod.save_stations(self.stations)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Spoletta", f"Could not save: {e}")


def new_folder(parent, name):
    """A path inside parent that does not exist yet: name, name_2, name_3..."""
    path, k = os.path.join(parent, name), 2
    while os.path.exists(path):
        path = os.path.join(parent, f"{name}_{k}")
        k += 1
    return path


def main(path=None, cleanup=None, noise_spec=None):
    # left/right move between lines in the view, not through the zoom history
    for k, key in (("keymap.back", "left"), ("keymap.forward", "right")):
        matplotlib.rcParams[k] = [v for v in matplotlib.rcParams[k] if v != key]
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("Spoletta")
    app.setOrganizationName("Spoletta")
    icon = os.path.join(os.path.dirname(__file__), "icon.png")
    if os.path.exists(icon):
        app.setWindowIcon(QtGui.QIcon(icon))
    win = MainWindow()
    if cleanup is not None:
        for k, a in win.act_clean.items():
            a.setChecked(k in cleanup)
    win.show()
    smoke = os.environ.get("SPOLETTA_SMOKE_TEST")   # "recording.wav;output_folder"
    if smoke:
        path, win.smoke_out = smoke.split(";")
        QtCore.QTimer.singleShot(600000, lambda: QtWidgets.QApplication.exit(2))
    if path:
        win.decode(os.path.abspath(path), noise_spec)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
