"""Time, location, notes and pass geometry (no network: TLEs are inline)."""

import importlib.util
import os
import struct
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from PIL import Image
from scipy.io import wavfile

from spoletta import bench, cli, core, orbit
from spoletta import notes as notes_mod

FS = 44100
# an ISS element set (public); the checksums are not verified
ISS = """ISS (ZARYA)
1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9005
2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815361432490"""
ISS_OLDER = ISS.replace("24001.50000000", "23360.50000000")
OTHER = """OTHERSAT
1 99999U 20001A   24001.50000000  .00000000  00000-0  00000-0 0  9990
2 99999  97.5000 100.0000 0010000  90.0000 270.0000 15.20000000 10000"""
ROME = "41.9,12.5,50"


@pytest.fixture(autouse=True)
def own_stations(tmp_path, monkeypatch):
    monkeypatch.setenv("SPOLETTA_STATIONS", str(tmp_path / "stations.json"))


def test_locator():
    lat, lon = notes_mod.locator_to_latlon("JN61fv")
    assert abs(lat - 41.896) < 0.01 and abs(lon - 12.458) < 0.01
    assert notes_mod.latlon_to_locator(41.9, 12.5) == "JN61gv"
    assert notes_mod.latlon_to_locator(lat, lon, 4) == "JN61"
    assert notes_mod.latlon_to_locator(-33.9, 151.2) == "QF56oc"
    assert notes_mod.parse_location("jn61FV,120") == (lat, lon, 120.0)
    assert notes_mod.parse_location("41.9, 12.5") == (41.9, 12.5, None)
    for bad in ("JN6", "ZZ00", "91,0", "hello"):
        with pytest.raises(ValueError):
            notes_mod.parse_location(bad)


def test_start_time_from_the_name_and_given():
    t = datetime(2026, 12, 15, 20, 28, 7, tzinfo=timezone.utc)
    assert orbit.start_from_name("/x/UMKA-1_20261215T202807Z.wav") == t
    assert orbit.start_from_name("UMKA-1_2026-12-15T20-28-07Z.flac") == t
    assert orbit.start_from_name("UMKA-1_20261215T202807.wav") is None   # no Z: local?
    assert orbit.start_from_name("UMKA-1_20261215_completo.wav") is None
    assert orbit.parse_start("2026-12-15T20:28:07Z") == t
    assert orbit.parse_start("2026-12-15 21:28:07+01:00") == t
    with pytest.raises(ValueError):
        orbit.parse_start("2026-12-15T20:28:07")     # no time zone


def bext_wav(path, date=b"2026-12-15", time=b"20:28:07"):
    """A WAV with a Broadcast Wave bext chunk before the audio."""
    bext = bytearray(602)
    bext[320:330], bext[330:338] = date, time
    x = np.zeros(1000, np.int16).tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, FS, 2 * FS, 2, 16)
    body = (b"WAVE" + b"bext" + struct.pack("<I", len(bext)) + bytes(bext)
            + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(x)) + x)
    with open(path, "wb") as fh:
        fh.write(b"RIFF" + struct.pack("<I", len(body)) + body)
    return str(path)


def test_start_time_from_bext(tmp_path):
    p = bext_wav(tmp_path / "rec.wav")
    assert core.read_audio(p)[0] == FS              # still a readable WAV
    assert orbit.start_from_bext(p) == datetime(2026, 12, 15, 20, 28, 7, tzinfo=timezone.utc)
    c = orbit.build_context(p, {})
    assert "bext" in c.start_how and "time zone" in c.start_how
    plain = tmp_path / "plain.wav"
    wavfile.write(plain, FS, np.zeros(100, np.int16))
    assert orbit.start_from_bext(str(plain)) is None


def test_tle_choice():
    tles = orbit.read_tles(ISS + "\n" + ISS_OLDER + "\n" + OTHER)
    assert [t[0] for t in tles] == ["ISS (ZARYA)", "ISS (ZARYA)", "OTHERSAT"]
    when = datetime(2023, 12, 27, tzinfo=timezone.utc)
    t = orbit.pick_tle(tles, "iss", when)
    assert orbit.tle_epoch(t).date().isoformat() == "2023-12-26"     # nearest epoch
    assert orbit.tle_norad(orbit.pick_tle(tles, "25544")) == 25544
    assert orbit.tle_epoch(orbit.pick_tle(tles, "ISS (ZARYA)")).year == 2024   # newest
    with pytest.raises(ValueError, match="several satellites"):
        orbit.pick_tle(tles)
    with pytest.raises(ValueError, match="no orbital elements"):
        orbit.pick_tle(tles, "UMKA")
    # two-line sets without a name line
    bare = orbit.read_tles("\n".join(ISS.splitlines()[1:]))
    assert bare[0][0] == "NORAD 25544"


def test_notes_and_profiles(tmp_path):
    rec = str(tmp_path / "rec.wav")
    assert notes_mod.load_notes(rec) == {}
    notes_mod.save_stations({"Home": {"locator": "JN61fv", "antenna": "dipole",
                                      "unknown": "x"}})
    assert notes_mod.load_stations() == {"Home": {"locator": "JN61fv", "antenna": "dipole"}}
    saved = notes_mod.save_notes(rec, {"satellite": "ISS", "station": "Home", "radio": " ",
                                       "bogus": "1"})
    assert saved == {"satellite": "ISS", "station": "Home"}
    assert notes_mod.load_notes(rec) == saved
    eff = notes_mod.effective(saved)
    assert eff["locator"] == "JN61fv" and eff["antenna"] == "dipole"
    # a location in the notes wins over the profile's, as a whole
    eff = notes_mod.effective(dict(saved, latitude="10", longitude="20"))
    assert "locator" not in eff and notes_mod.location(eff)[:2] == (10.0, 20.0)
    # what is shared: the locator rounded, unless asked
    text = "\n".join(notes_mod.shared_text(notes_mod.effective(saved)))
    assert "Locator: JN61" in text and "JN61fv" not in text and "41." not in text
    exact = "\n".join(notes_mod.shared_text(notes_mod.effective(saved), True))
    assert "41.89" in exact


def iss_pass():
    """Start (UTC) of an ISS pass over Rome a minute before its highest point."""
    pytest.importorskip("skyfield")
    t0 = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
    g = orbit.Geometry(orbit.read_tles(ISS)[0], 41.9, 12.5, 50, t0)
    t, el = orbit.pass_peak(g, 86400, 10)
    assert el > 30
    return t0 + timedelta(seconds=t - 60), el


def test_geometry_is_consistent():
    start, peak = iss_pass()
    c = orbit.build_context("rec.wav", {}, start, ROME, ISS)
    assert c.geo is not None and not c.problems
    el, az, rng = c.geo.at(np.arange(0, 120, 1.0))
    assert abs(el.max() - peak) < 1 and el[60] == pytest.approx(el.max(), abs=0.5)
    assert np.all((az >= 0) & (az < 360))
    # range from the elevation for a satellite about 420 km high
    R, e = 6371.0, np.radians(el)
    h = np.sqrt(rng ** 2 + R ** 2 + 2 * R * rng * np.sin(e)) - R
    assert np.all((h > 380) & (h < 440))
    text = orbit.geometry_text(el, az, rng)
    assert text.startswith("elevation ") and "azimuth" in text and "km" in text


def test_context_reports_what_is_missing(tmp_path):
    c = orbit.build_context("rec.wav", {}, None, ROME, ISS)
    assert c.geo is None and any("start time" in p for p in c.problems)
    c = orbit.build_context("ISS_20240101T120000Z.wav", {})
    assert c.start is not None and c.geo is None and not c.problems
    old = orbit.build_context("ISS_20240201T120000Z.wav", {}, None, ROME, ISS)
    if orbit.have_skyfield():
        assert any("days older" in p for p in old.problems)


def recording_during_pass(tmp_path):
    start, _ = iss_pass()
    clean, _ = bench.encode(bench.test_pattern(), FS)
    pad = np.zeros(2 * FS, np.float32)
    x = np.concatenate([pad, clean, pad])
    path = tmp_path / f"ISS_{start:%Y%m%dT%H%M%S}Z.wav"
    wavfile.write(path, FS, (x / np.max(np.abs(x)) * 32000).astype(np.int16))
    tle = tmp_path / "iss.tle"
    tle.write_text(ISS + "\n" + ISS_OLDER + "\n")
    return str(path), str(tle), start


def test_analyze_with_geometry(tmp_path):
    path, tle, start = recording_during_pass(tmp_path)
    out = tmp_path / "res"
    cli.main(["analyze", path, "-o", str(out), "--location", ROME, "--tle", tle])
    report = (out / "report.txt").read_text(encoding="utf-8")
    assert f"Start of the recording: {start:%Y-%m-%d %H:%M:%S} UTC (from the file name)" \
        in report
    assert "locator JN61 (exact position not included)" in report
    assert "41.9," not in report and "41.90" not in report
    assert "Orbital elements: ISS (ZARYA) (NORAD 25544)" in report
    assert "tx1:" in report and "elevation" in report and "azimuth" in report
    name = next(n for n in os.listdir(out) if n.startswith("image1_"))
    desc = Image.open(out / name).text["Description"]
    assert "Satellite: elevation" in desc and "Locator: JN61" not in desc  # no notes
    assert "41.9," not in desc and "41.90" not in desc
    if importlib.util.find_spec("matplotlib"):   # the plots, with matplotlib
        assert (out / "pass_geometry.png").exists()


def test_decode_with_notes_and_exact_location(tmp_path):
    path, tle, _ = recording_during_pass(tmp_path)
    cli.main(["station", "Rome", "latitude=41.9", "longitude=12.5", "antenna=QFH"])
    with open(tle) as fh:
        tle_text = fh.read()
    notes_mod.save_notes(path, {"satellite": "ISS", "station": "Rome", "tle": tle_text})
    out = tmp_path / "img.jpg"
    cli.main(["decode", path, "-o", str(out), "--exact-location"])
    comment = Image.open(out).info["comment"].decode("utf-8")
    assert "Antenna: QFH" in comment and "Location: 41.90000, 12.50000" in comment
    assert "Satellite: elevation" in comment


def test_notes_command(tmp_path, capsys):
    rec = str(tmp_path / "rec_20261215T202807Z.wav")
    cli.main(["notes", rec, "satellite=UMKA-1", "start=2026-12-15 21:28:07+01:00",
              "locator=JN61fv"])
    saved = notes_mod.load_notes(rec)
    assert saved == {"satellite": "UMKA-1", "start": "2026-12-15T20:28:07Z",
                     "locator": "JN61fv"}
    cli.main(["notes", rec, "locator="])          # empty removes
    assert "locator" not in notes_mod.load_notes(rec)
    with pytest.raises(SystemExit):
        cli.main(["notes", rec, "colour=red"])
    with pytest.raises(SystemExit):
        cli.main(["notes", rec, "locator=XX"])
    assert not os.path.exists(rec)                # the recording is never created/touched
