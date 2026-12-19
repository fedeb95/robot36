"""Spoletta command line.

  spoletta analyze FULL_PASS.wav -o new_folder/ [--cleanup]
  spoletta combine REC1.wav REC2.wav ... -o new_folder/ [--cleanup] [--noise F:START-END]
  spoletta decode REC.wav -o image.png [--cleanup] [--noise F:START-END]
  spoletta bench --noise PASS.wav:START-END [--image test.png] [-o new_folder/]
  spoletta gui [FULL_PASS.wav] [--cleanup]
  spoletta notes REC.wav [KEY=VALUE ...] [--download-tle]
  spoletta station [NAME [KEY=VALUE ...]]
  spoletta record -o FOLDER [--satellite NAME] [--device N] [--duration 15m]
  spoletta record --stop | --status | --list-devices

With the start time (from the file name, e.g. UMKA-1_20261215T202807Z.wav,
from the notes or --start), the receiving location (--location, --station or
the notes) and the satellite's orbital elements (--tle FILE, --download-tle,
or the notes), every line gets its UTC time and the satellite's elevation,
azimuth and range. The location never leaves the computer, and the report
and the saved images carry only its 4-character locator unless
--exact-location.

By default it only decodes: every pixel comes from the received signal, and
nothing is repaired, interpolated or smoothed. Cleanups are opt-in with
--cleanup, and their effect is measured and reported.

Input files are only read. Nothing is ever overwritten: output files and
folders must not exist yet.
"""

import argparse
import os
import sys

import numpy as np

from . import __version__, bench, orbit, record
from . import notes as notes_mod
from .core import (LINE, build, check_new, combine, load, log, mask_path, noise_needed,
                   parse_cleanup, parse_noise, reset_report, save, stats_text)
from .result import PassResult


def context_from_args(a):
    """Notes of the recording, overridden by the command-line options."""
    try:
        stations = notes_mod.load_stations()
        nts = notes_mod.load_notes(a.file)
        if a.station:
            if a.station not in stations:
                sys.exit(f"no station profile {a.station!r} (spoletta station lists them)")
            nts["station"] = a.station
            for k in notes_mod.LOCATION_FIELDS:      # the profile's location wins
                nts.pop(k, None)
        if a.satellite:
            nts["satellite"] = a.satellite
        tle = None
        if a.tle:
            with open(a.tle, encoding="utf-8") as fh:
                tle = fh.read()
        return orbit.build_context(
            a.file, nts, orbit.parse_start(a.start) if a.start else None, a.location,
            tle, f"from {a.tle}" if a.tle else None, a.satellite, a.download_tle, stations)
    except (ValueError, RuntimeError, OSError) as e:
        sys.exit(str(e))


def cmd_decode(a):
    cl = parse_cleanup(a.cleanup)
    noise_needed(cl, a.noise)
    check_new(a.output, with_mask=bool(cl))
    r = load(a.file, cl, parse_noise(a.noise) if a.noise else None)
    if not r.segs:
        raise RuntimeError(f"no Robot36 lines found in {a.file}")
    if r.hdr is None and a.start_line is not None:
        r.segs[0]["base"] = a.start_line
    r.chain_unplaced()
    log(r.describe())
    if r.hdr is None:
        log("Note: without a header the vertical position is an estimate "
            "(use --start-line or the 'combine' command).")
    ctx = context_from_args(a)
    for ln in ctx.lines(a.exact_location):
        log(ln)
    t = np.concatenate([s["t"] for s in r.segs if s["base"] is not None] or [[]]) / r.fs
    info = [f"Decoded by spoletta {__version__} from {a.file}"]
    info += [ln for ln in notes_mod.shared_text(ctx.notes, a.exact_location)
             if not ln.startswith("Start")]
    if len(t):
        when = (f"{orbit.format_utc(ctx.time_of(t.min()))}–"
                f"{ctx.time_of(t.max() + LINE):%H:%M:%S} UTC" if ctx.start else
                f"{t.min():.0f}–{t.max() + LINE:.0f} s into the recording")
        info.append(f"Lines received: {when}")
        if ctx.geo is not None:
            info.append("Satellite: " + orbit.geometry_text(*ctx.geo.at(t + LINE / 2)))
        for ln in info[-2 if ctx.geo is not None else -1:]:
            log(ln)
    im, mask, st = build(r.segs, cl)
    save(im, a.output, a.scale, mask, info)
    log(f"Saved {a.output}: {stats_text(st)}")
    if mask is not None:
        log(f"Mask of modified pixels: {mask_path(a.output)}")


def cmd_combine(a):
    cl = parse_cleanup(a.cleanup)
    noise_needed(cl, a.noise)
    check_new(a.output)
    noise = parse_noise(a.noise) if a.noise else None
    log(f"spoletta {__version__}, cleanups: {', '.join(sorted(cl)) or 'none'}")
    combine([load(p, cl, noise) for p in a.file], a.output, cl, a.format, a.scale)


def cmd_analyze(a):
    cl = parse_cleanup(a.cleanup)
    check_new(a.output)
    ctx = context_from_args(a)
    log(f"spoletta {__version__}, cleanups: {', '.join(sorted(cl)) or 'none'}")
    try:
        res = PassResult(a.file, cl, a.noise, context=ctx, spectrogram=False)
    except RuntimeError as e:
        sys.exit(str(e))
    for ln in res.context_report(a.exact_location):
        log(ln)
    res.save(a.output, a.format, a.scale, a.exact_location)
    if res.has_geometry:
        try:
            from .view import GEOMETRY_FILE, save_geometry
        except ImportError:
            print("matplotlib is not installed: the pass geometry plots are not saved "
                  "(pip install 'spoletta[gui]')", file=sys.stderr)
        else:
            path = save_geometry(res, os.path.join(a.output, GEOMETRY_FILE), a.exact_location)
            print(f"Pass geometry plots: {path}")


def parse_pairs(items):
    out = {}
    for it in items:
        k, eq, v = it.partition("=")
        if not eq:
            sys.exit(f"{it!r}: write KEY=VALUE (an empty VALUE removes the field)")
        out[k.strip()] = v.strip()
    return out


def cmd_notes(a):
    """Show or change the reception notes of a recording."""
    nts = notes_mod.load_notes(a.file)
    changes = parse_pairs(a.set)
    bad = set(changes) - set(notes_mod.LABELS)
    if bad:
        sys.exit(f"unknown field {', '.join(sorted(bad))}: choose from "
                 + ", ".join(k for k, _ in notes_mod.FIELDS))
    try:
        if "start" in changes and changes["start"]:
            changes["start"] = orbit.parse_start(changes["start"]).strftime(
                "%Y-%m-%dT%H:%M:%SZ")
        for k in ("latitude", "longitude", "altitude", "frequency"):
            if changes.get(k):
                float(changes[k])
        if changes.get("locator"):
            notes_mod.locator_to_latlon(changes["locator"])
        nts.update(changes)
        if a.download_tle:
            sat = nts.get("norad") or nts.get("satellite")
            if not sat:
                sys.exit("say which satellite first: satellite=NAME or norad=NUMBER")
            tles = orbit.download_tle(sat)
            start = orbit.build_context(a.file, nts).start
            tle = orbit.pick_tle(tles, None if len({orbit.tle_norad(t) for t in tles}) == 1
                                 else sat, start)
            nts["tle"] = orbit.tle_text(tle)
            log(f"Orbital elements of {tle[0]} (NORAD {orbit.tle_norad(tle)}), epoch "
                f"{orbit.format_utc(orbit.tle_epoch(tle), False)}, saved in the notes")
    except (ValueError, RuntimeError) as e:
        sys.exit(str(e))
    if changes or a.download_tle:
        nts = notes_mod.save_notes(a.file, nts)
        log(f"Notes saved in {notes_mod.notes_path(a.file)}")
    for k, label in notes_mod.FIELDS:
        if nts.get(k):
            print(f"{label}: {nts[k]}")
    if nts.get("tle"):
        print("Orbital elements:\n  " + nts["tle"].replace("\n", "\n  "))
    ctx = orbit.build_context(a.file, nts)
    for ln in ctx.lines(exact_location=True):
        print(ln)


def cmd_station(a):
    """List the station profiles, or create/change one."""
    try:
        stations = notes_mod.load_stations()
    except RuntimeError as e:
        sys.exit(str(e))
    if not a.name:
        if not stations:
            print("No station profiles yet: spoletta station NAME locator=JN61fv "
                  "antenna=...")
        for name, d in stations.items():
            print(name + ": " + ", ".join(f"{k}={v}" for k, v in d.items()))
        print(f"({notes_mod.stations_path()})")
        return
    changes = parse_pairs(a.set)
    bad = set(changes) - set(notes_mod.STATION_FIELDS)
    if bad:
        sys.exit(f"a station profile has no field {', '.join(sorted(bad))}: choose from "
                 + ", ".join(notes_mod.STATION_FIELDS))
    if a.delete:
        if stations.pop(a.name, None) is None:
            sys.exit(f"no station profile {a.name!r}")
    else:
        stations.setdefault(a.name, {}).update(changes)
        try:
            notes_mod.location(stations[a.name])
        except ValueError as e:
            sys.exit(str(e))
    if changes or a.delete:
        notes_mod.save_stations(stations)
    if a.name in stations:
        print(a.name + ": " + ", ".join(f"{k}={v}" for k, v in
                                       notes_mod.clean(stations[a.name]).items()))


def cmd_gui(a):
    try:
        from . import app
    except ImportError as e:
        sys.exit(f"the window needs the 'gui' extra ({e.name} is missing), e.g.\n"
                 "  pipx install 'spoletta[gui]'")
    app.main(a.file, parse_cleanup(a.cleanup), a.noise)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spoletta", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode", help="decode one recording")
    d.add_argument("file")
    d.add_argument("-o", "--output", required=True, help="image file (.png or .jpg)")
    d.add_argument("--start-line", type=int,
                   help="image line the recording starts at, when the header is missing")
    c = sub.add_parser("combine", help="align and combine several recordings")
    c.add_argument("file", nargs="+")
    z = sub.add_parser("analyze", help="long file: find transmissions, decode, "
                                       "combine receptions of the same image")
    z.add_argument("file")
    for p in (c, z):
        p.add_argument("-o", "--output", required=True, help="new folder for the results")
        p.add_argument("--format", default="png", choices=["png", "jpg"])
    for p in (d, z):
        p.add_argument("--start", metavar="TIME",
                       help="UTC start of the recording, e.g. 2026-12-15T20:28:07Z "
                            "(default: from the notes or the file name)")
        p.add_argument("--location", metavar="LOC",
                       help="receiving location: locator (JN61fv) or LAT,LON[,ALT_M]")
        p.add_argument("--station", metavar="NAME", help="station profile to use")
        p.add_argument("--satellite", metavar="NAME",
                       help="satellite name or NORAD number (to pick or download its "
                            "orbital elements)")
        p.add_argument("--tle", metavar="FILE", help="orbital elements (TLE) from a file; "
                       "the set nearest to the recording's date is used")
        p.add_argument("--download-tle", action="store_true",
                       help="download the current orbital elements from CelesTrak "
                            "(only the satellite's name or number is sent)")
        p.add_argument("--exact-location", action="store_true",
                       help="write the exact location in the report and the images "
                            "(default: only the 4-character locator)")
    for p in (d, c, z):
        p.add_argument("--cleanup", nargs="?", const="all", metavar="LIST",
                       help="opt-in cleanups, comma separated: clicks (repair FM clicks), "
                            "noise (subtract a noise profile), image (smooth and replace "
                            "impulsive pixels). Alone: all of them. Off by default")
        p.add_argument("--noise", metavar="FILE:START-END",
                       help="noise-only stretch (seconds) for the noise cleanup, e.g. "
                            "pass.wav:50-110 ('analyze' finds one by itself)")
        p.add_argument("--scale", type=int, default=1, help="pixel upscaling (e.g. 3)")
    g = sub.add_parser("gui", help="open the application window (optionally with a "
                                   "recording); needs the 'gui' extra")
    g.add_argument("file", nargs="?")
    g.add_argument("--cleanup", nargs="?", const="all", metavar="LIST",
                   help="same as for 'analyze'")
    g.add_argument("--noise", metavar="FILE:START-END", help="same as for 'analyze'")
    n = sub.add_parser("notes", help="show or change the reception notes of a recording "
                                     "(kept in REC.wav.spoletta.json)")
    n.add_argument("file")
    n.add_argument("set", nargs="*", metavar="KEY=VALUE",
                   help="fields: " + ", ".join(k for k, _ in notes_mod.FIELDS))
    n.add_argument("--download-tle", action="store_true",
                   help="download the satellite's orbital elements from CelesTrak and keep "
                        "them in the notes")
    st = sub.add_parser("station", help="list the station profiles, or create or change one")
    st.add_argument("name", nargs="?")
    st.add_argument("set", nargs="*", metavar="KEY=VALUE",
                    help="fields: " + ", ".join(notes_mod.STATION_FIELDS))
    st.add_argument("--delete", action="store_true", help="delete the profile")
    r = sub.add_parser("record", help="record from the sound card into a new WAV file "
                                      "(UTC start in the name; losses noted and filled "
                                      "with silence)")
    record.add_arguments(r)
    b = sub.add_parser("bench", help="measure the decoder on a known image with real noise")
    b.add_argument("--noise", required=True, metavar="FILE:START-END",
                   help="noise-only stretch of a real recording")
    b.add_argument("--image", help="reference image (default: built-in test pattern)")
    b.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 3.0],
                   help="noise levels, relative to the signal RMS")
    b.add_argument("-o", "--output", help="new folder to save the decoded images")
    a = ap.parse_args(argv)
    reset_report()          # report.txt holds this command only
    try:
        {"decode": cmd_decode, "combine": cmd_combine, "analyze": cmd_analyze,
         "gui": cmd_gui, "bench": bench.run, "notes": cmd_notes,
         "station": cmd_station, "record": record.command}[a.cmd](a)
    except RuntimeError as e:
        sys.exit(str(e))
