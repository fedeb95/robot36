"""Time and pass geometry: when each line was received and where the
satellite was in the sky.

- The start of the recording comes from the user (--start, the notes), from
  the file name (ISO 8601 in UTC, e.g. ``UMKA-1_20261215T202807Z.wav``) or
  from the WAV's Broadcast Wave ``bext`` chunk.
- The satellite's position comes from its orbital elements (TLE), from a
  file or downloaded from CelesTrak on request (only the satellite's name or
  NORAD number is sent), and from the receiving location, which never leaves
  the computer.

Nothing here changes the decoding: it only adds times and directions to it.
The propagation needs the optional 'skyfield' package.
"""

import importlib.util
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np

from . import __version__
from . import notes as notes_mod

CELESTRAK = "https://celestrak.org/NORAD/elements/gp.php"
OLD_TLE_DAYS = 3        # orbital elements older than this (from the recording) get a warning


# --- start time ------------------------------------------------------------------
NAME_TIME = re.compile(r"(\d{4})-?(\d{2})-?(\d{2})T(\d{2})[:-]?(\d{2})[:-]?(\d{2})"
                       r"(?:[.,](\d{1,6}))?[Zz]")


def start_from_name(path):
    """UTC start written in the file name (``20261215T202807Z`` or
    ``2026-12-15T20-28-07Z``), or None. Only times marked Z (UTC) count:
    a local time without its zone would be wrong by hours."""
    m = None
    for m in NAME_TIME.finditer(re.split(r"[\\/]", path)[-1]):
        pass
    if m is None:
        return None
    y, mo, d, h, mi, s, frac = m.groups()
    try:
        return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s),
                        int((frac or "0").ljust(6, "0")), tzinfo=timezone.utc)
    except ValueError:
        return None


def start_from_bext(path):
    """Origination date and time of a Broadcast Wave file, or None. The
    standard does not say in which time zone they are: the caller labels the
    result as such."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(12)
            if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
                return None
            while True:
                ch = fh.read(8)
                if len(ch) < 8:
                    return None
                cid, size = ch[:4], struct.unpack("<I", ch[4:])[0]
                if cid == b"bext":
                    data = fh.read(min(size, 360))
                    break
                fh.seek(size + (size & 1), 1)
    except OSError:
        return None
    if len(data) < 338:
        return None
    date = data[320:330].decode("ascii", "replace")
    time = data[330:338].decode("ascii", "replace")
    m = re.fullmatch(r"(\d{4})\D(\d{2})\D(\d{2})", date)
    n = re.fullmatch(r"(\d{2})\D(\d{2})\D(\d{2})", time)
    if not (m and n):
        return None
    try:
        return datetime(*map(int, m.groups()), *map(int, n.groups()), tzinfo=timezone.utc)
    except ValueError:
        return None


def parse_start(text):
    """'2026-12-15T20:28:07Z', '2026-12-15 20:28:07.5Z' or with an offset
    ('+01:00') -> datetime in UTC. A time without its zone is refused."""
    s = text.strip().replace(" ", "T")
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    try:
        t = datetime.fromisoformat(s)
    except ValueError:
        t = start_from_name(text.strip())
        if t is None:
            raise ValueError(f"cannot read the time {text!r}: use ISO 8601 in UTC, "
                             "e.g. 2026-12-15T20:28:07Z")
        return t
    if t.tzinfo is None:
        raise ValueError(f"the time {text!r} has no time zone: add Z for UTC "
                         "(e.g. 2026-12-15T20:28:07Z) or an offset such as +01:00")
    return t.astimezone(timezone.utc)


def format_utc(t, seconds=True):
    return t.strftime("%Y-%m-%d %H:%M:%S" if seconds else "%Y-%m-%d %H:%M") + " UTC"


# --- orbital elements -------------------------------------------------------------
def read_tles(text):
    """[(name, line1, line2)] from TLE text (2 or 3 lines per satellite)."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    out = []
    for i in range(len(lines) - 1):
        a, b = lines[i], lines[i + 1]
        if a.startswith("1 ") and b.startswith("2 ") and len(a) >= 64 and len(b) >= 64:
            name = ""
            if i > 0 and not lines[i - 1].startswith(("1 ", "2 ")):
                name = lines[i - 1].strip()
                name = name[2:].strip() if name.startswith("0 ") else name
            out.append((name or f"NORAD {a[2:7].strip()}", a, b))
    return out


def tle_norad(tle):
    return int(tle[1][2:7])


def tle_epoch(tle):
    """Epoch of a TLE as a UTC datetime."""
    yy, day = int(tle[1][18:20]), float(tle[1][20:32])
    year = 2000 + yy if yy < 57 else 1900 + yy
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=day - 1)


def norm(name):
    return re.sub(r"[^0-9a-z]", "", name.lower())


def pick_tle(tles, satellite=None, when=None):
    """The TLE of the satellite (name or NORAD number; None if the text holds
    only one satellite) whose epoch is nearest to when."""
    if not tles:
        raise ValueError("no orbital elements (TLE) found in the text")
    cand = tles
    if satellite:
        s = str(satellite).strip()
        if s.isdigit():
            cand = [t for t in tles if tle_norad(t) == int(s)]
        else:
            cand = [t for t in tles if norm(t[0]) == norm(s)] or \
                   [t for t in tles if norm(s) in norm(t[0])]
        if not cand:
            raise ValueError(f"no orbital elements for {s!r} "
                             f"(found: {', '.join(sorted({t[0] for t in tles}))})")
    if len({tle_norad(t) for t in cand}) > 1:
        raise ValueError("orbital elements of several satellites: say which one ("
                         + ", ".join(sorted({f'{t[0]} ({tle_norad(t)})' for t in cand})) + ")")
    if when is None:
        return max(cand, key=tle_epoch)
    return min(cand, key=lambda t: abs((tle_epoch(t) - when).total_seconds()))


def name_variants(name):
    """CelesTrak's names differ from the usual ones ('UMKA-1' is 'UMKA 1
    (RS40S)'): the name as written, with spaces for dashes, then its first word."""
    out = [name, re.sub(r"[-_]+", " ", name), re.split(r"[^A-Za-z0-9]", name)[0]]
    return [v for i, v in enumerate(out) if v.strip() and v not in out[:i]]


def download_tle(satellite, timeout=20):
    """Current orbital elements from CelesTrak. Only the satellite's name or
    NORAD number is sent."""
    s = str(satellite).strip()
    if not s:
        raise ValueError("the satellite's name or NORAD number is needed to download")
    queries = [{"CATNR": s}] if s.isdigit() else [{"NAME": v} for v in name_variants(s)]
    text = ""
    for q in queries:
        url = f"{CELESTRAK}?{urllib.parse.urlencode(dict(q, FORMAT='TLE'))}"
        req = urllib.request.Request(url, headers={"User-Agent": f"spoletta/{__version__}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                text = r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code == 404:          # no satellite with that name: try the next form
                continue
            raise RuntimeError(f"could not download the orbital elements from CelesTrak: {e}")
        except OSError as e:
            raise RuntimeError(f"could not download the orbital elements from CelesTrak: {e}")
        tles = read_tles(text)
        if tles:
            return tles
    raise RuntimeError(f"CelesTrak has no orbital elements for {s!r}: try its NORAD number"
                       + (f" ({text.strip()[:80]})" if text.strip() else ""))


def tle_text(tle):
    return "\n".join(tle)


# --- geometry -------------------------------------------------------------------------
def have_skyfield():
    return importlib.util.find_spec("skyfield") is not None


class Geometry:
    """Where the satellite was, seen from the station, t seconds after the
    start of the recording."""

    def __init__(self, tle, lat, lon, alt, start):
        from skyfield.api import EarthSatellite, load, wgs84
        self.tle, self.start = tle, start
        self.lat, self.lon, self.alt = lat, lon, alt
        self.ts = load.timescale()
        self.sat = EarthSatellite(tle[1], tle[2], tle[0], self.ts)
        self.here = wgs84.latlon(lat, lon, elevation_m=alt)
        self.t0 = self.ts.from_datetime(start)
        self.name, self.norad, self.epoch = tle[0], tle_norad(tle), tle_epoch(tle)

    def at(self, secs):
        """Elevation (°), azimuth (° from north, clockwise) and range (km)."""
        secs = np.atleast_1d(np.asarray(secs, float))
        t = self.ts.tt_jd(self.t0.tt + secs / 86400.0)
        el, az, d = (self.sat - self.here).at(t).altaz()
        return el.degrees, az.degrees, d.km

    def epoch_days(self):
        """Days between the orbital elements and the recording (+ = elements newer)."""
        return (self.epoch - self.start).total_seconds() / 86400


class Context:
    """What is known about a recording beyond its audio: notes, start time,
    location, orbital elements and the geometry computed from them. Every
    value says where it comes from."""

    def __init__(self):
        self.notes = {}
        self.start = self.start_how = None
        self.loc = None             # (lat, lon, alt, how)
        self.tle = self.tle_how = None
        self.geo = None
        self.problems = []          # why the geometry is missing or uncertain

    def time_of(self, secs):
        return None if self.start is None else self.start + timedelta(seconds=float(secs))

    def lines(self, exact_location=False):
        """Report lines (the location rounded unless exact_location)."""
        out = []
        if self.start is not None:
            out.append(f"Start of the recording: {format_utc(self.start)} ({self.start_how})")
        else:
            out.append("Start of the recording: unknown (times are from the start of the file)")
        if self.loc is not None:
            lat, lon, alt, how = self.loc
            where = (f"{lat:.5f}, {lon:.5f}, {alt:.0f} m ({how})" if exact_location else
                     f"locator {notes_mod.latlon_to_locator(lat, lon, 4)} (exact position "
                     "not included)")
            out.append(f"Receiving location: {where}")
        if self.geo is not None:
            g = self.geo
            out.append(f"Orbital elements: {g.name} (NORAD {g.norad}), epoch "
                       f"{format_utc(g.epoch, seconds=False)}, {g.epoch_days():+.1f} days from "
                       f"the recording ({self.tle_how})")
        out += [f"Geometry: {p}" for p in self.problems]
        return out


def build_context(path, notes=None, start=None, location=None, tle=None, tle_how=None,
                  satellite=None, download=False, stations=None):
    """Gather the notes and options of a recording and compute its geometry
    when everything is known. Arguments given here win over the notes:
    start (datetime), location ((lat, lon, alt) or a spec string), tle
    (text or list of TLEs), satellite (name or NORAD), download (ask
    CelesTrak when no TLE is given)."""
    c = Context()
    raw = dict(notes if notes is not None else notes_mod.load_notes(path))
    c.notes = notes_mod.effective(raw, stations)
    n = c.notes
    # start
    if start is not None:
        c.start, c.start_how = start, "given"
    elif n.get("start"):
        c.start, c.start_how = parse_start(n["start"]), "from the notes"
    else:
        t = start_from_name(path)
        if t is not None:
            c.start, c.start_how = t, "from the file name"
        else:
            t = start_from_bext(path)
            if t is not None:
                c.start, c.start_how = t, ("from the WAV's bext chunk; the file does not "
                                           "say the time zone, taken as UTC")
    # location
    if location is not None:
        if isinstance(location, str):
            lat, lon, alt = notes_mod.parse_location(location)
        else:
            lat, lon, alt = location
        c.loc = (lat, lon, alt or 0.0, "given")
    else:
        c.loc = notes_mod.location(n)
    # orbital elements
    sat = satellite or n.get("norad") or n.get("satellite")
    if tle is None and n.get("tle"):
        tle, tle_how = n["tle"], tle_how or "from the notes"
    if tle is None and download and sat:
        tle, tle_how = download_tle(sat), f"downloaded from CelesTrak for {sat!r}"
    if tle is not None:
        tles = read_tles(tle) if isinstance(tle, str) else list(tle)
        try:
            c.tle = pick_tle(tles, sat if len({tle_norad(t) for t in tles}) > 1 else None,
                             c.start)
            c.tle_how = tle_how or "given"
        except ValueError as e:
            c.problems.append(str(e))
    # geometry
    missing = [w for w, v in (("start time", c.start), ("receiving location", c.loc),
                              ("orbital elements", c.tle)) if v is None]
    if missing:
        if c.tle is not None or c.loc is not None:
            c.problems.append("not computed: " + ", ".join(missing) + " missing")
        return c
    if not have_skyfield():
        c.problems.append("not computed: the 'skyfield' package is missing "
                          "(pipx install 'spoletta[orbit]')")
        return c
    c.geo = Geometry(c.tle, c.loc[0], c.loc[1], c.loc[2], c.start)
    age = c.geo.epoch_days()
    if abs(age) > OLD_TLE_DAYS:
        c.problems.append(f"the orbital elements are {abs(age):.0f} days "
                          f"{'newer' if age > 0 else 'older'} than the recording: "
                          "positions may be off; use elements from the day of the pass")
    return c


def span_text(lo, hi, unit="°"):
    return f"{lo:.0f}{unit}" if round(lo) == round(hi) else f"{lo:.0f}–{hi:.0f}{unit}"


def azimuth_span(az):
    """Smallest arc containing the azimuths, as (start, end) going clockwise."""
    a = np.sort(np.mod(np.asarray(az, float), 360))
    if len(a) == 0:
        return None
    gaps = np.diff(np.concatenate([a, [a[0] + 360]]))
    k = int(np.argmax(gaps))
    return a[(k + 1) % len(a)], a[k]


def compass(az):
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((az % 360) + 22.5) // 45) % 8]


def geometry_text(el, az, rng):
    """'elevation 12–45°, azimuth 210° (SW) → 250° (W), range 800–1500 km'."""
    if len(el) == 0:
        return ""
    a0, a1 = azimuth_span(az)
    return (f"elevation {span_text(np.min(el), np.max(el))}, azimuth {a0:.0f}° "
            f"({compass(a0)}) → {a1:.0f}° ({compass(a1)}), range "
            f"{span_text(np.min(rng), np.max(rng), ' km')}")


def pass_peak(geo, duration, step=1.0):
    """Highest elevation during the recording: (seconds, elevation)."""
    t = np.arange(0, max(duration, step), step)
    el, _, _ = geo.at(t)
    k = int(np.argmax(el))
    return float(t[k]), float(el[k])
