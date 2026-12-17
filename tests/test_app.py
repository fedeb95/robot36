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
    """Two transmissions of different images, separated by silence."""
    first, _ = bench.encode(bench.test_pattern(), FS)
    second, _ = bench.encode(bench.test_pattern().transpose(bench.Image.FLIP_TOP_BOTTOM), FS)
    rng = np.random.default_rng(1)
    pad = 0.05 * rng.standard_normal(2 * FS).astype(np.float32)
    # a short pause: still two transmissions; not a whole number of lines, as
    # between two real transmissions (else the sync pulses stay in phase)
    gap = 0.05 * rng.standard_normal(int(12.07 * FS)).astype(np.float32)
    x = np.concatenate([pad, first, gap, second, pad])
    path = tmp_path_factory.mktemp("app") / "pass.wav"
    wavfile.write(path, FS, (x / np.max(np.abs(x)) * 32000).astype(np.int16))
    return str(path)


class Key:
    def __init__(self, key):
        self.key = key


class Click:
    def __init__(self, ax, x, y, dblclick=False):
        self.inaxes, self.xdata, self.ydata, self.dblclick = ax, x, y, dblclick


def test_window_shows_and_saves(recording, tmp_path):
    qapp = app.QtWidgets.QApplication.instance() or app.QtWidgets.QApplication([])
    win = app.MainWindow()
    core.reset_report()
    res = PassResult(recording, frozenset())
    win.path = recording
    win.on_done(res)
    ws = win.ws
    assert len(res.images) == 2 and win.img_list.count() == 2
    assert ws.gi == 0 and win.img_list.currentRow() == 0
    html = win.measures.toHtml()
    assert "Image 1" in html and "Robot36" in html and "from the header" in html
    assert "Transmissions" in win.all_measures.toHtml()

    # keys: the first arrow selects the first line of the image, then it moves
    ws.on_key(Key("right"))
    first = ws.sel
    assert ws.lg[first] == 0 and ws.ly[first] == 0
    ws.on_key(Key("down"))
    assert ws.ly[ws.sel] == 1
    # clicking image line 100 selects a line of the audio inside the transmission
    ws.on_click_image(Click(ws.ax_img, 160, 100))
    assert ws.ly[ws.sel] == 100
    p, q = res.tx[0]
    assert p / FS <= ws.lt[ws.sel] <= q / FS

    # next image: list, measures and image follow
    ws.on_key(Key("pagedown"))
    assert ws.gi == 1 and win.img_list.currentRow() == 1 and ws.sel is None
    assert "Image 2" in win.measures.toHtml()
    # clicking a transmission in the timeline switches to its image by itself
    p2, q2 = res.tx[1]
    ws.on_click_time(Click(ws.ax_spec, (p2 + q2) / 2 / FS, 1500))
    assert ws.gi == 1 and ws.lg[ws.sel] == 1
    ws.on_click_time(Click(ws.ax_spec, (p + q) / 2 / FS, 1500))
    assert ws.gi == 0 and win.img_list.currentRow() == 0 and ws.lg[ws.sel] == 0
    # choosing from the list
    win.img_list.setCurrentRow(1)
    assert ws.gi == 1

    # the overview: clicking an image opens it
    win.show_page(1)
    assert len(win.over_axes) == 2
    win.on_click_overview(Click(win.over_axes[0], 100, 100))
    assert ws.gi == 0 and win.pages.currentIndex() == 0

    out = app.new_folder(str(tmp_path), "pass_spoletta")
    written = res.save(out)
    assert len(written) == 2 and all(os.path.exists(w) for w in written)
    assert os.path.exists(os.path.join(out, "report.txt"))
    # a second save goes to a new folder
    assert app.new_folder(str(tmp_path), "pass_spoletta").endswith("pass_spoletta_2")
    win.close()
    qapp.processEvents()
