"""Spoletta command line.

  spoletta analyze FULL_PASS.wav -o new_folder/ [--cleanup]
  spoletta combine REC1.wav REC2.wav ... -o new_folder/ [--cleanup] [--noise F:START-END]
  spoletta decode REC.wav -o image.png [--cleanup] [--noise F:START-END]
  spoletta bench --noise PASS.wav:START-END [--image test.png] [-o new_folder/]
  spoletta gui [FULL_PASS.wav] [--cleanup]

By default it only decodes: every pixel comes from the received signal, and
nothing is repaired, interpolated or smoothed. Cleanups are opt-in with
--cleanup, and their effect is measured and reported.

Input files are only read. Nothing is ever overwritten: output files and
folders must not exist yet.
"""

import argparse
import sys

from . import __version__, bench
from .core import (analyze_pass, build, check_new, combine, load, log, mask_path,
                   noise_needed, parse_cleanup, parse_noise, save, stats_text)


def cmd_decode(a):
    cl = parse_cleanup(a.cleanup)
    noise_needed(cl, a.noise)
    check_new(a.output, with_mask=bool(cl))
    r = load(a.file, cl, parse_noise(a.noise) if a.noise else None)
    if r.hdr is None and a.start_line is not None:
        r.segs[0]["base"] = a.start_line
    r.chain_unplaced()
    log(r.describe())
    if r.hdr is None:
        log("Note: without a header the vertical position is an estimate "
            "(use --start-line or the 'combine' command).")
    im, mask, st = build(r.segs, cl)
    save(im, a.output, a.scale, mask)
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
    log(f"spoletta {__version__}, cleanups: {', '.join(sorted(cl)) or 'none'}")
    _, _, _, recs = analyze_pass(a.file, cl, a.noise)
    combine(recs, a.output, cl, a.format, a.scale)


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
    b = sub.add_parser("bench", help="measure the decoder on a known image with real noise")
    b.add_argument("--noise", required=True, metavar="FILE:START-END",
                   help="noise-only stretch of a real recording")
    b.add_argument("--image", help="reference image (default: built-in test pattern)")
    b.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 3.0],
                   help="noise levels, relative to the signal RMS")
    b.add_argument("-o", "--output", help="new folder to save the decoded images")
    a = ap.parse_args(argv)
    try:
        {"decode": cmd_decode, "combine": cmd_combine, "analyze": cmd_analyze,
         "gui": cmd_gui, "bench": bench.run}[a.cmd](a)
    except RuntimeError as e:
        sys.exit(str(e))
