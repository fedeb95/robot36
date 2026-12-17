"""Spoletta desktop application (PySide6): open a recording, decode it in the
background, explore it in the pass view, save the images found."""

import os
import sys
import traceback

from PySide6 import QtCore, QtGui, QtWidgets

import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from . import __version__, core
from .view import PassResult, PassView, metrics_html

AUDIO_FILTER = "Audio (*.wav *.flac *.ogg *.mp3 *.WAV *.FLAC *.OGG *.MP3);;All files (*)"
CLEANUP_LABELS = {
    "clicks": "Repair FM clicks",
    "noise": "Subtract noise (profile from the quiet parts)",
    "image": "Clean the image (smoothing, impulsive pixels)",
}
HELP_TEXT = """<h3>Using Spoletta</h3>
<p><b>Open</b> a recording of a satellite pass (File &rarr; Open, or drag the file
onto the window). Spoletta finds the Robot36 transmissions, decodes them and
shows:</p>
<ul>
<li>the <b>spectrogram</b> of the whole recording, with the transmissions found;</li>
<li>a <b>strip</b> with one mark per decoded line: green = good, red = lost,
grey = not placed in any image;</li>
<li>the demodulated frequency of the <b>selected line</b> against the Robot36 tones;</li>
<li>the decoded <b>images</b>.</li>
</ul>
<p>Click the spectrogram or the strip to see which image line that moment became;
click an image to see where its line is in the audio.</p>
<p><b>Keys</b> (click the plots first): left/right = previous/next line in the
audio, up/down = line above/below in the image, Shift = 10 lines, Home = whole
recording, M = mask of modified pixels (when cleanups are on). The toolbar
zooms and pans; turn the tool off to select again.</p>
<p><b>Cleanups</b> are off by default: every pixel then comes from the received
signal. Turn them on in the Decoding menu and decode again; their effect is
measured in the report and shown in the mask.</p>
<p><b>Save images</b> writes the images, the masks and the report into a new
folder inside the folder you choose. Nothing is ever overwritten.</p>"""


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


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QtCore.QSettings("Spoletta", "Spoletta")
        self.result = self.view = self.worker = None
        self.path = None
        self.smoke_out = None   # self-test of packaged builds: save here, then quit
        self.setWindowTitle("Spoletta")
        self.resize(1280, 900)
        self.setAcceptDrops(True)

        # central area: welcome page / plots
        self.stack = QtWidgets.QStackedWidget()
        welcome = QtWidgets.QLabel(
            "<h2>Spoletta</h2><p>SSTV Robot36 decoder for weak satellite recordings</p>"
            "<p>Open a recording with <b>File &rarr; Open</b> or drag it here.</p>")
        welcome.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.stack.addWidget(welcome)
        self.fig = Figure(figsize=(12, 10), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas)
        self.stack.addWidget(page)
        self.setCentralWidget(self.stack)

        # report panel
        self.report = QtWidgets.QPlainTextEdit(readOnly=True)
        self.report.setFont(QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.SystemFont.FixedFont))
        dock = QtWidgets.QDockWidget("Report", self)
        dock.setObjectName("report")
        dock.setWidget(self.report)
        self.metrics = QtWidgets.QTextBrowser()
        self.metrics.setPlaceholderText("The measures of the decoded recording appear here.")
        mdock = QtWidgets.QDockWidget("Measures", self)
        mdock.setObjectName("measures")
        mdock.setWidget(self.metrics)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, mdock)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.tabifyDockWidget(mdock, dock)
        mdock.raise_()
        self.resizeDocks([mdock], [230], QtCore.Qt.Orientation.Vertical)

        # status bar: progress and cancel
        self.bar = QtWidgets.QProgressBar(maximumWidth=260, maximum=1000)
        self.bar.hide()
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.hide()
        self.cancel_btn.clicked.connect(self.cancel)
        self.statusBar().addPermanentWidget(self.bar)
        self.statusBar().addPermanentWidget(self.cancel_btn)

        # menus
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
        m.addAction(mdock.toggleViewAction())
        m.addAction(dock.toggleViewAction())
        m = self.menuBar().addMenu("&Help")
        action(m, "&How to use", self.show_help, QtGui.QKeySequence.StandardKey.HelpContents)
        action(m, "&About Spoletta", self.show_about)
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
        self.act_open.setEnabled(not self.busy())
        self.act_save.setEnabled(self.result is not None and not self.busy())
        self.act_again.setEnabled(self.path is not None and not self.busy())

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
        self.metrics.clear()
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
        if self.view is not None:
            self.view.disconnect()
        self.result = res
        self.view = PassView(res, self.fig, self.show_view_status)
        self.metrics.setHtml(metrics_html(res))
        self.view.build_figure()
        self.toolbar.update()          # forget the zoom history of the last recording
        self.toolbar.push_current()    # Home = the whole recording
        self.canvas.draw()
        self.stack.setCurrentIndex(1)
        self.canvas.setFocus()
        if self.smoke_out:
            written = res.save(new_folder(self.smoke_out, "smoke"))
            print(f"smoke test: {len(written)} image(s) saved", flush=True)
            QtWidgets.QApplication.exit(0 if written else 1)
            return
        n = len(res.images)
        self.statusBar().showMessage(f"{n} image{'s' if n != 1 else ''} found in "
                                     f"{len(res.tx)} transmission{'s' if len(res.tx) != 1 else ''}")

    def show_view_status(self, text):
        self.statusBar().showMessage(text)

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
