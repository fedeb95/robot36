"""Reception notes and station profiles.

The notes of a recording live in a small JSON file next to it
(``pass.wav.spoletta.json``): the recording itself is never modified.
Station profiles (equipment and usual location, described once) live in
``stations.json`` in the user's configuration folder.

The receiving location stays on the user's computer: nothing here sends it
anywhere, and what is exported for others (reports, saved images) carries
only the 4-character locator unless the user asks for the exact position.
"""

import json
import os
import re
import sys

# (key, label) of every field, in the order they are shown
FIELDS = [
    ("satellite", "Satellite"),
    ("norad", "NORAD number"),
    ("frequency", "Downlink frequency (MHz)"),
    ("start", "Start of the recording"),
    ("station", "Station profile"),
    ("locator", "Locator"),
    ("latitude", "Latitude (°, north +)"),
    ("longitude", "Longitude (°, east +)"),
    ("altitude", "Altitude (m)"),
    ("callsign", "Callsign"),
    ("radio", "Radio"),
    ("antenna", "Antenna"),
    ("soundcard", "Sound card"),
    ("interface", "Cable or interface"),
    ("settings", "Settings (volume, squelch...)"),
    ("conditions", "Conditions"),
    ("recording", "Recording (sound card, losses)"),
    ("text", "Notes"),
]
LABELS = dict(FIELDS)
# what a station profile describes
STATION_FIELDS = ("locator", "latitude", "longitude", "altitude", "callsign", "radio",
                  "antenna", "soundcard", "interface", "settings")
LOCATION_FIELDS = ("locator", "latitude", "longitude", "altitude")
SUFFIX = ".spoletta.json"


# --- notes file ---------------------------------------------------------------
def notes_path(audio_path):
    return audio_path + SUFFIX


def clean(notes):
    """Only known fields, as stripped strings; empty ones dropped (the TLE
    lines used for the geometry are kept too)."""
    out = {}
    for k, v in (notes or {}).items():
        if (k in LABELS or k == "tle") and v is not None and str(v).strip():
            out[k] = str(v).strip()
    return out


def load_notes(audio_path):
    """The notes of a recording ({} when there are none)."""
    p = notes_path(audio_path)
    if not os.path.exists(p):
        return {}
    try:
        with open(p, encoding="utf-8") as fh:
            return clean(json.load(fh))
    except (OSError, ValueError) as e:
        raise RuntimeError(f"cannot read the notes {p}: {e}")


def write_json(path, data):
    """Write through a temporary file, so a crash never leaves half a file."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def save_notes(audio_path, notes):
    """Write the notes next to the recording (the recording is not touched)."""
    data = clean(notes)
    write_json(notes_path(audio_path), data)
    return data


# --- station profiles ---------------------------------------------------------
def config_dir():
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
        return os.path.join(base, "Spoletta")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/Spoletta")
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(base, "spoletta")


def stations_path():
    return os.environ.get("SPOLETTA_STATIONS") or os.path.join(config_dir(), "stations.json")


def load_stations():
    """{profile name: {field: value}}."""
    p = stations_path()
    if not os.path.exists(p):
        return {}
    try:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as e:
        raise RuntimeError(f"cannot read the station profiles {p}: {e}")
    return {name: {k: v for k, v in clean(d).items() if k in STATION_FIELDS}
            for name, d in data.items()}


def save_stations(stations):
    p = stations_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    write_json(p, {n: {k: v for k, v in clean(d).items() if k in STATION_FIELDS}
                   for n, d in stations.items()})


def effective(notes, stations=None):
    """The notes with the empty station fields taken from their station
    profile. The location is taken from the profile only as a whole, so that
    a locator typed in the notes is not mixed with the profile's latitude."""
    out = dict(notes)
    prof = (stations if stations is not None else load_stations()).get(
        notes.get("station", ""), {})
    if not any(notes.get(k) for k in LOCATION_FIELDS):
        out.update({k: prof[k] for k in LOCATION_FIELDS if k in prof})
    for k in STATION_FIELDS:
        if k not in LOCATION_FIELDS and not out.get(k) and k in prof:
            out[k] = prof[k]
    return out


# --- location -----------------------------------------------------------------
def locator_to_latlon(loc):
    """Centre of a Maidenhead square (4, 6 or 8 characters) -> (lat, lon)."""
    s = loc.strip()
    if not re.fullmatch(r"[A-Ra-r]{2}\d{2}([A-Xa-x]{2}(\d{2})?)?", s):
        raise ValueError(f"not a Maidenhead locator: {loc!r} (e.g. JN61 or JN61fv)")
    s = s.upper()
    lon = (ord(s[0]) - 65) * 20 - 180 + int(s[2]) * 2
    lat = (ord(s[1]) - 65) * 10 - 90 + int(s[3])
    dlon, dlat = 2.0, 1.0
    if len(s) >= 6:
        dlon, dlat = dlon / 24, dlat / 24
        lon += (ord(s[4]) - 65) * dlon
        lat += (ord(s[5]) - 65) * dlat
    if len(s) == 8:
        dlon, dlat = dlon / 10, dlat / 10
        lon += int(s[6]) * dlon
        lat += int(s[7]) * dlat
    return lat + dlat / 2, lon + dlon / 2


def latlon_to_locator(lat, lon, chars=6):
    lon, lat = min(max(lon + 180, 0), 359.999999), min(max(lat + 90, 0), 179.999999)
    s = chr(65 + int(lon // 20)) + chr(65 + int(lat // 10))
    s += str(int(lon % 20 // 2)) + str(int(lat % 10))
    if chars >= 6:
        s += chr(97 + int(lon % 2 * 12)) + chr(97 + int(lat % 1 * 24))
    if chars >= 8:
        s += str(int(lon % (1 / 12) * 120)) + str(int(lat % (1 / 24) * 240))
    return s


def parse_location(spec):
    """'JN61fv', 'JN61fv,50' or '41.9,12.5[,50]' -> (lat, lon, altitude m or None)."""
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    try:
        if parts and re.match(r"[A-Ra-r]{2}\d", parts[0]):
            lat, lon = locator_to_latlon(parts[0])
            alt = float(parts[1]) if len(parts) > 1 else None
        else:
            lat, lon = float(parts[0]), float(parts[1])
            alt = float(parts[2]) if len(parts) > 2 else None
    except (ValueError, IndexError):
        raise ValueError(f"cannot read the location {spec!r}: use a locator (JN61fv) or "
                         "latitude,longitude[,altitude] in degrees and metres")
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"location out of range: {spec!r}")
    return lat, lon, alt


def location(notes):
    """(lat, lon, altitude m, how) from the notes, or None. The latitude and
    longitude win over the locator, which is only accurate to a few km."""
    alt = notes.get("altitude")
    alt = float(alt) if alt not in (None, "") else 0.0
    if notes.get("latitude") and notes.get("longitude"):
        lat, lon, _ = parse_location(f"{notes['latitude']},{notes['longitude']}")
        return lat, lon, alt, "latitude and longitude"
    if notes.get("locator"):
        lat, lon = locator_to_latlon(notes["locator"])
        return lat, lon, alt, f"centre of locator {notes['locator']}"
    return None


def shared_text(notes, exact_location=False):
    """The notes as 'Label: value' lines for reports and saved images. The
    location is rounded to the 4-character locator unless exact_location."""
    out = []
    loc = location(notes) if any(notes.get(k) for k in LOCATION_FIELDS) else None
    for k, label in FIELDS:
        if k in LOCATION_FIELDS:
            if k == "locator" and loc is not None:
                if exact_location:
                    out.append(f"Location: {loc[0]:.5f}, {loc[1]:.5f}, {loc[2]:.0f} m")
                else:
                    out.append(f"Locator: {latlon_to_locator(loc[0], loc[1], 4)}")
            continue
        if notes.get(k):
            out.append(f"{label}: {notes[k]}")
    return out
