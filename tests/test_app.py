"""Smoke test of the desktop application, without a screen."""

import os

import numpy as np
import pytest
from scipy.io import wavfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("matplotlib")

from spoletta import app, bench, core  # noqa: E402
from spoletta.result import PassResult  # noqa: E402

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


def test_notes_and_pass_geometry(recording, tmp_path, monkeypatch):
    pytest.importorskip("skyfield")
    from test_orbit import ISS, ROME, iss_pass
    from spoletta import notes as notes_mod, orbit
    monkeypatch.setenv("SPOLETTA_STATIONS", str(tmp_path / "stations.json"))
    qapp = app.QtWidgets.QApplication.instance() or app.QtWidgets.QApplication([])
    win = app.MainWindow()
    core.reset_report()
    res = PassResult(recording, frozenset())
    win.path = recording
    win.on_done(res)
    assert not res.has_geometry and win.ws.ax_el is None
    win.show_page(2)                       # explains what is missing
    assert win.pages.currentIndex() == 2

    # the notes dialog: values typed in become the notes
    start, _ = iss_pass()
    dlg = app.NotesDialog(win, recording)
    dlg.edits["satellite"].setText("ISS")
    dlg.edits["start"].setText(f"{start:%Y-%m-%dT%H:%M:%SZ}")
    se = dlg.edits["start"]
    saved_zone = se.settings.value("start_zone")
    iso = f"{start:%Y-%m-%dT%H:%M:%SZ}"
    for zone in ("utc", "local", "utc"):   # the same moment in either zone
        se.zone.setCurrentIndex(se.zone.findData(zone))
        assert se.text() == iso
    if saved_zone is None:        # leave the user's choice as it was
        se.settings.remove("start_zone")
    else:
        se.settings.setValue("start_zone", saved_zone)
    se.known.setChecked(False)
    assert se.text() == "" and not se.dt.isEnabled()
    se.known.setChecked(True)
    assert se.text() == iso
    dlg.edits["latitude"].setText(ROME.split(",")[0])
    dlg.edits["longitude"].setText(ROME.split(",")[1])
    dlg.use_tles(orbit.read_tles(ISS), "ISS")
    v = dlg.values()
    assert v["norad"] == "25544" and v["tle"].startswith("ISS (ZARYA)")
    notes_mod.save_notes(recording, v)
    win.apply_context(app.load_context(recording))
    assert res.has_geometry and win.ws.ax_el is not None
    assert len(res.lel) == len(res.lt) and np.nanmax(res.lel) > 30
    assert "Orbital elements" in win.all_measures.toHtml()
    assert "Satellite" in win.measures.toHtml()
    win.ws.on_key(Key("right"))
    assert "elevation" in win.ws.ax_line.get_title(loc="left")
    win.show_page(2)
    assert any(ax.name == "polar" for ax in win.fig_geo.axes)
    # the selected line is marked on both plots, and a click there selects a line
    assert win.geo is not None and len(win.geo["marks"]) >= 3
    old = win.ws.sel
    win.ws.on_key(Key("right"))
    assert win.ws.sel != old and len(win.geo["marks"]) >= 3
    k = int(np.flatnonzero(np.isfinite(res.lel))[0])
    win.cv_geo.draw()
    ax = win.geo["snr"]
    x, y = ax.transData.transform((res.lel[k], win.geo["snr_db"][k]))
    ev = type("E", (), {"inaxes": ax, "x": x, "y": y})()
    picked = app.pick_geometry(win.geo, res, ev)
    assert picked is not None and abs(res.lel[picked] - res.lel[k]) < 1
    win.on_click_geometry(ev)
    assert win.ws.sel == picked
    # saved report and images carry the geometry, with the locator only
    core.reset_report()
    core.REPORT.extend(res.context_report())
    out = app.new_folder(str(tmp_path), "geo")
    res.save(out)
    names = os.listdir(out)
    assert any(n.startswith("image1_") for n in names)
    # the pass geometry plots: as shown, or afresh in the results folder
    from PIL import Image
    shown = app.save_geometry(res, str(tmp_path / "geo.svg"), geo=win.geo)
    assert os.path.getsize(shown) > 1000
    plot = app.save_geometry(res, os.path.join(out, app.GEOMETRY_FILE))
    info = Image.open(plot).info
    assert "JN" in info["Description"] and "spoletta" in info["Software"]
    assert "41.9" not in info["Description"]           # locator only
    with pytest.raises(FileExistsError):
        app.save_geometry(res, plot)
    win.close()
    qapp.processEvents()
    os.remove(notes_mod.notes_path(recording))


def test_recorder_window(tmp_path, monkeypatch):
    """The window starts the recorder as a process of its own, follows it with
    the scrolling spectrogram, stops it and opens the recording."""
    import json
    import time
    from spoletta import live, record
    monkeypatch.setenv("SPOLETTA_FAKE_INPUT", json.dumps({"speed": 1, "overflow": [[2.0, 0.1]]}))
    monkeypatch.setattr(record, "input_devices", lambda: [(3, "Fake card", 2, 48000)])
    opened = []

    class Main:
        def decode(self, path):
            opened.append(path)
        raise_ = activateWindow = lambda self: None
    qapp = app.QtWidgets.QApplication.instance() or app.QtWidgets.QApplication([])
    settings = app.QtCore.QSettings("Spoletta", "Spoletta")
    saved = {k: settings.value(k) for k in settings.allKeys() if k.startswith("rec_")}
    try:
        w = live.RecorderWindow(Main())
        w.folder.setText(str(tmp_path / "rec"))
        w.satellite.setText("TEST SAT")
        w.duration.setText("")
        assert w.start_btn.isEnabled() and w.rate.currentText() == "48000"
        w.start()

        def wait(cond, s=20):
            t = time.time()
            while time.time() - t < s:
                qapp.processEvents()
                w.poll()
                if cond():
                    return True
                time.sleep(0.05)
            return False
        assert wait(lambda: record.is_running() and (record.read_status() or {})
                    .get("seconds", 0) > 3)
        assert not w.start_btn.isEnabled() and w.stop_btn.isEnabled()
        assert not w.satellite.isEnabled()
        assert wait(lambda: w.im is not None)
        assert w.tail.img.shape == (w.tail.bins, w.tail.cols)
        assert "loss" in w.losses.text()
        # a second window (Spoletta opened again) sees the same recording
        w2 = live.RecorderWindow(Main())
        w2.poll()
        assert w2.stop_btn.isEnabled() and not w2.start_btn.isEnabled()
        w2.close()
        w.stop()
        assert wait(lambda: not record.is_running() and w.open_btn.isEnabled())
        st = record.read_status()
        assert st["reason"] == "stopped" and st["losses"] == 1
        path = st["files"][0]
        assert os.path.basename(path).startswith("TEST-SAT_") and path.endswith("Z.wav")
        w.open_recording()
        assert opened == [path]
        w.close()
    finally:
        for k in list(settings.allKeys()):
            if k.startswith("rec_"):
                settings.remove(k)
        for k, v in saved.items():
            settings.setValue(k, v)
        if record.is_running():
            record.request_stop()
