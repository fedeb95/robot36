"""Smoke test of the desktop application, without a screen."""

import os

import numpy as np
import pytest
from scipy.io import wavfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("matplotlib")

from spoletta import app, bench, core  # noqa: E402
from spoletta.view import PassResult  # noqa: E402

FS = 44100


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    clean, _ = bench.encode(bench.test_pattern(), FS)
    pad = np.zeros(2 * FS, np.float32)
    x = np.concatenate([pad, clean, pad])
    path = tmp_path_factory.mktemp("app") / "pass.wav"
    wavfile.write(path, FS, (x / np.max(np.abs(x)) * 32000).astype(np.int16))
    return str(path)


class Key:
    def __init__(self, key):
        self.key = key


class Click:
    def __init__(self, ax, x, y):
        self.inaxes, self.xdata, self.ydata = ax, x, y


def test_window_shows_and_saves(recording, tmp_path):
    qapp = app.QtWidgets.QApplication.instance() or app.QtWidgets.QApplication([])
    win = app.MainWindow()
    core.reset_report()
    res = PassResult(recording, frozenset())
    win.path = recording
    win.on_done(res)
    view = win.view
    assert len(res.images) == 1 and len(view.ax_img) == 1
    html = win.metrics.toHtml()
    assert "Transmissions" in html and "Robot36" in html and "from the header" in html

    # keys: the first arrow selects the first visible line, then it moves
    view.on_key(Key("right"))
    first = view.sel
    assert view.lg[first] == 0 and view.ly[first] == 0
    view.on_key(Key("down"))
    assert view.ly[view.sel] == 1
    # clicking image line 100 selects a line of the audio inside the transmission
    view.on_click(Click(view.ax_img[0], 160, 100))
    assert view.ly[view.sel] == 100
    p, q = res.tx[0]
    assert p / FS <= view.lt[view.sel] <= q / FS

    out = app.new_folder(str(tmp_path), "pass_spoletta")
    written = res.save(out)
    assert len(written) == 1 and os.path.exists(written[0])
    assert os.path.exists(os.path.join(out, "report.txt"))
    # a second save goes to a new folder
    assert app.new_folder(str(tmp_path), "pass_spoletta").endswith("pass_spoletta_2")
    win.close()
    qapp.processEvents()
