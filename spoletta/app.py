"""Spoletta desktop application (PySide6): open a recording, decode it in the
background, work on one image at a time, save the images found."""

import os
import sys
import traceback

from PySide6 import QtCore, QtGui, QtWidgets

import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from . import __version__, core
from .view import (PassResult, Workspace, draw_overview, image_colour, image_metrics_html,
                   image_sources, metrics_html)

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
in the audio. The mouse wheel zooms the spectrogram and the image;
double-click the image to see it whole.</p>
<p><b>Keys</b> (click the plots first): left/right = previous/next line in the
audio, up/down = line above/below in the image, Shift = 10 lines, PgUp/PgDn =
previous/next image, Home = whole view, M = mask of modified pixels (when
cleanups are on).</p>
<p><b>Cleanups</b> are off by default: every pixel then comes from the received
signal. Turn them on in the Decoding menu and decode again; their effect is
measured and shown in the mask.</p>
<p><b>Save images</b> writes the images, the masks and the report into a new
folder inside the folder you choose. Nothing is ever overwritten.</p>"""


def to_qimage(a):
    a = a.copy(order="C")
    h, w = a.shape[:2]
    return QtGui.QImage(a.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888).copy()


class Worker(QtCore.QThread):
    progress = QtCore.Signal(str, float)
    logged = QtCore.Signal(str)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, path, cleanup, noise_spec=None):
        super().__init__()
        self.path, self.cleanup, self.noise_spec = path, cleanup, noise_spec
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
            res = PassResult(self.path, self.cleanup, self.noise_spec, self.step)
            self.done.emit(res)
        except core.Cancelled:
            self.failed.emit("")
        except RuntimeError as e:
            self.failed.emit(str(e))
        except Exception:
            self.failed.emit(traceback.format_exc())
        finally:
            core.LOG_HOOKS.remove(hook)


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
        self.cv_time, self.cv_img = canvas(self.fig_time), canvas(self.fig_img)
        self.cv_line, self.cv_over = canvas(self.fig_line), canvas(self.fig_over)
        self.cv_over.mpl_connect("button_press_event", self.on_click_overview)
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
        self.act_again = action(m, "&Decode again", self.decode_again,
                                QtGui.QKeySequence("F5"))
        m.addSeparator()
        action(m, "&Quit", self.close, QtGui.QKeySequence.StandardKey.Quit)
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
        m = self.menuBar().addMenu("&View")
        group = QtGui.QActionGroup(self)
        self.act_image = action(m, "&One image", lambda: self.show_page(0),
                                QtGui.QKeySequence("Ctrl+1"))
        self.act_over = action(m, "O&verview of all images", lambda: self.show_page(1),
                               QtGui.QKeySequence("Ctrl+2"))
        for a in (self.act_image, self.act_over):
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
        self.act_again.setEnabled(self.path is not None and not self.busy())
        n = len(self.result.images) if self.result is not None else 0
        for a in (self.act_image, self.act_over):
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
        if self.path:
            self.decode(self.path)

    def decode(self, path, noise_spec=None):
        if self.busy():
            return
        self.path = path
        self.report.clear()
        self.setWindowTitle(f"Spoletta - {os.path.basename(path)}")
        self.worker = Worker(path, self.cleanups(), noise_spec)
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
            written = res.save(new_folder(self.smoke_out, "smoke"))
            print(f"smoke test: {len(written)} image(s) saved", flush=True)
            QtWidgets.QApplication.exit(0 if written else 1)
            return
        if self.ws is not None:
            self.ws.disconnect()
        self.result = res
        self.ws = Workspace(res, self.fig_time, self.fig_img, self.fig_line,
                            on_status=self.statusBar().showMessage,
                            on_image=self.on_image_changed)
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
        self.statusBar().showMessage(
            f"{n} image{'s' if n != 1 else ''} found in {t} transmission{'s' if t != 1 else ''}"
            " - click the plots, or use the arrow keys")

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
        (self.act_image if k == 0 else self.act_over).setChecked(True)
        if k == 1:
            self.over_axes = draw_overview(self.result, self.fig_over, self.ws.gi)
            self.cv_over.draw_idle()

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
            core.reset_report()
            core.REPORT.extend(self.result.report)
            written = self.result.save(outdir)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Spoletta", f"Could not save: {e}")
            return
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Spoletta")
        box.setText(f"Saved {len(written)} image{'s' if len(written) != 1 else ''} "
                    f"and the report in:\n{outdir}")
        opener = box.addButton("Open folder", QtWidgets.QMessageBox.ButtonRole.ActionRole)
        box.addButton(QtWidgets.QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() is opener:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(outdir))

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

    def closeEvent(self, ev):
        self.settings.setValue("geometry", self.saveGeometry())
        if self.worker is not None:
            self.worker.cancel = True
            self.worker.wait(120000)
        super().closeEvent(ev)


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
