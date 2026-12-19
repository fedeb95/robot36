"""Recording from the sound card.

The recorder does one thing, and runs on its own: ``spoletta record`` from a
terminal, or a separate process started (and left running) by the window, so
that nothing the window does (drawing, decoding, a crash) can take samples
away from the recording.

- The sound card fills a ring buffer allocated once, when the recording
  starts; a writer thread empties it into a 16-bit WAV file. Nothing grows
  while recording: memory is the same after ten minutes or ten hours.
- The file is always readable: the sizes in its header are updated and the
  file is synced to disk every few seconds, so a crash or a power cut loses
  at most those seconds. The file name and the Broadcast Wave ``bext`` chunk
  carry the UTC time of the first sample.
- Losses are never hidden. When the sound card reports lost samples, or the
  writer could not keep up, the recorder writes silence of the same length
  (so the times of what follows stay right) and notes where and how long, in
  the reception notes next to the recording and in its status.
- Free space is watched: a warning first, then the file is closed cleanly
  before the disk is full. A sound card that goes away (USB cable pulled)
  closes the file; when it comes back, a new file starts with its own time.

Status goes to ``recorder.json`` in the user's state folder, rewritten a few
times a second; a stop is asked by creating ``recorder.stop`` there (or by
Ctrl+C / SIGTERM). The window reads the one and writes the other, so it can
be closed and opened again while the recording goes on.
"""

import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np

from . import __version__
from . import notes as notes_mod

RING_SECONDS = 60          # between the sound card and the disk
SYNC_EVERY = 2.0           # s between header updates and fsync
STATUS_EVERY = 0.25        # s between status file writes
DEVICE_SILENT = 3.0        # s without audio before the sound card is taken as lost
RETRY_EVERY = 2.0          # s between attempts to open a lost sound card again
SILENT_PEAK = 32           # an input whose peak stays below this (-60 dBFS) is silent
SILENT_AFTER = 5.0         # s of audio before saying so
WARN_FREE = 1 << 30        # warn below 1 GiB free
STOP_FREE = 200 << 20      # close the file below 200 MiB free
MAX_DATA = 0xFFFFFFFF - (1 << 20)   # a RIFF size holds 4 GiB: then a new file
MAX_SILENCE = 3600         # s: a longer gap from the sound card's clock is not believed
BIG_JUMP = 0.5             # s: a jump in the sound card's clock taken as a loss
                           # even when the card does not flag it


# --- places -------------------------------------------------------------------
def state_dir():
    if os.environ.get("SPOLETTA_STATE"):
        return os.environ["SPOLETTA_STATE"]
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "spoletta", "state")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/Spoletta/state")
    base = os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")
    return os.path.join(base, "spoletta")


def status_path():
    return os.path.join(state_dir(), "recorder.json")


def stop_path():
    return os.path.join(state_dir(), "recorder.stop")


def log_path():
    return os.path.join(state_dir(), "recorder.log")


def read_status():
    """The recorder's last status, or None."""
    try:
        with open(status_path(), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def is_running(st=None):
    """Whether a recorder is alive: its status was rewritten in the last
    seconds and it has not finished."""
    st = read_status() if st is None else st
    return bool(st) and not st.get("finished") and time.time() - st.get("heartbeat", 0) < 5


def request_stop():
    os.makedirs(state_dir(), exist_ok=True)
    with open(stop_path(), "w") as fh:
        fh.write(str(os.getpid()))


def safe_name(text):
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", (text or "").strip()).strip("-.")
    return s or "spoletta"


def file_name(prefix, start):
    return f"{safe_name(prefix)}_{start:%Y%m%dT%H%M%SZ}.wav"


def clock_synchronised():
    """True/False when the system says whether its clock is synchronised
    (NTP), None when it cannot tell."""
    if sys.platform.startswith("linux"):
        try:
            out = subprocess.run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
                                 capture_output=True, text=True, timeout=3).stdout.strip()
            return {"yes": True, "no": False}.get(out)
        except (OSError, subprocess.SubprocessError):
            return None
    return None


# --- WAV file -----------------------------------------------------------------
def bext_chunk(start, fs):
    """Broadcast Wave 'bext' chunk: origination date and time (UTC, which the
    description says, since the standard has no time zone) and the time
    reference in samples since midnight."""
    midnight = start.replace(hour=0, minute=0, second=0, microsecond=0)
    ref = int(round((start - midnight).total_seconds() * fs))
    body = (b"Recorded by Spoletta; origination time in UTC".ljust(256, b"\0")
            + f"Spoletta {__version__}".encode()[:32].ljust(32, b"\0")
            + b"".ljust(32, b"\0")
            + start.strftime("%Y-%m-%d").encode()
            + start.strftime("%H:%M:%S").encode()
            + struct.pack("<Q", ref)
            + struct.pack("<H", 1)
            + b"\0" * 64 + b"\0" * 10 + b"\0" * 180)
    assert len(body) == 602
    return b"bext" + struct.pack("<I", len(body)) + body


class WavWriter:
    """16-bit PCM WAV written so that a crash leaves a readable file."""

    def __init__(self, path, fs, channels, start):
        self.path, self.fs, self.channels = path, fs, channels
        self.fh = open(path, "xb")              # never overwrites
        fmt = struct.pack("<HHIIHH", 1, channels, fs, fs * channels * 2, channels * 2, 16)
        head = (b"RIFF" + struct.pack("<I", 0) + b"WAVE" + bext_chunk(start, fs)
                + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data")
        self.size_pos = len(head)
        self.fh.write(head + struct.pack("<I", 0))
        self.data_start = self.fh.tell()
        self.bytes = 0
        self.sync()

    @property
    def frames(self):
        return self.bytes // (2 * self.channels)

    def write(self, block):
        self.fh.write(block)                    # contiguous int16 view: no copy
        self.bytes += block.nbytes

    def flush(self):
        self.fh.flush()

    def sync(self):
        """Sizes into the header, then everything to the disk."""
        self.fh.seek(4)
        self.fh.write(struct.pack("<I", self.data_start - 8 + self.bytes))
        self.fh.seek(self.size_pos)
        self.fh.write(struct.pack("<I", self.bytes))
        self.fh.seek(0, os.SEEK_END)
        self.fh.flush()
        os.fsync(self.fh.fileno())

    def close(self):
        if self.fh.closed:
            return
        try:
            self.sync()
        finally:
            self.fh.close()


def repair_header(path):
    """Sizes of an interrupted recording (written by this module) set from the
    file's length; only the two size fields change. Returns the audio frames,
    or None when the file is not one of ours."""
    with open(path, "r+b") as fh:
        head = fh.read(12)
        if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            return None
        block = None
        while True:
            ch = fh.read(8)
            if len(ch) < 8:
                return None
            cid, size = ch[:4], struct.unpack("<I", ch[4:])[0]
            if cid == b"fmt ":
                f = fh.read(size)
                block = struct.unpack("<H", f[12:14])[0]
                continue
            if cid == b"data":
                start = fh.tell()
                break
            fh.seek(size + (size & 1), 1)
        if not block:
            return None
        total = os.fstat(fh.fileno()).st_size
        data = (total - start) // block * block
        fh.truncate(start + data)
        fh.seek(start - 4)
        fh.write(struct.pack("<I", data))
        fh.seek(4)
        fh.write(struct.pack("<I", start - 8 + data))
        fh.flush()
        os.fsync(fh.fileno())
        return data // block


# --- ring buffer --------------------------------------------------------------
class Ring:
    """Fixed buffer between the sound card callback (the only writer) and the
    writer thread (the only reader). Counters only grow; Python's assignments
    of them are atomic."""

    def __init__(self, frames, channels):
        self.buf = np.zeros((frames, channels), np.int16)
        self.size = frames
        self.w = 0
        self.r = 0

    def free(self):
        return self.size - (self.w - self.r)

    def available(self):
        return self.w - self.r

    def _put(self, src, n):
        i = self.w % self.size
        k = min(n, self.size - i)
        if src is None:
            self.buf[i:i + k] = 0
            if n > k:
                self.buf[:n - k] = 0
        else:
            self.buf[i:i + k] = src[:k]
            if n > k:
                self.buf[:n - k] = src[k:n]
        self.w += n

    def put(self, data):
        self._put(data, len(data))

    def put_zeros(self, n):
        self._put(None, n)

    def views(self, n):
        i = self.r % self.size
        k = min(n, self.size - i)
        out = [self.buf[i:i + k]]
        if n > k:
            out.append(self.buf[:n - k])
        return out

    def advance(self, n):
        self.r += n


# --- sound card ---------------------------------------------------------------
def input_devices():
    """[(number, name, max input channels, default rate)] of the sound card
    inputs; the number is what --device takes."""
    import sounddevice as sd
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append((i, d["name"], d["max_input_channels"], int(d["default_samplerate"])))
    return out


class SoundCard:
    """The sound card through PortAudio (sounddevice)."""

    def __init__(self, device, fs, channels, first=0):
        self.device, self.fs, self.channels, self.first = device, fs, channels, first
        self.stream = None

    def describe(self):
        import sounddevice as sd
        try:
            return sd.query_devices(self.device, "input")["name"]
        except Exception:
            return str(self.device or "default input")

    def open(self, callback):
        import sounddevice as sd
        sd._terminate()            # see sound cards plugged in since the start
        sd._initialize()

        a, b = self.first, self.first + self.channels

        def cb(indata, frames, t, status):
            callback(indata[:, a:b], frames, t.inputBufferAdcTime, t.currentTime,
                     bool(status.input_overflow))
        self.stream = sd.InputStream(device=self.device, samplerate=self.fs,
                                     channels=b, dtype="int16",
                                     latency="high", callback=cb)
        self.stream.start()

    def close(self):
        """Close without ever hanging the recorder: a sound card that went
        away can block the close."""
        s, self.stream = self.stream, None
        if s is None:
            return
        th = threading.Thread(target=lambda: _quiet(s.abort, s.close), daemon=True)
        th.start()
        th.join(3)


def _quiet(*calls):
    for c in calls:
        try:
            c()
        except Exception:
            pass


class FakeCard:
    """A sound card made up for the tests, driven by a description (JSON in
    SPOLETTA_FAKE_INPUT for a recorder in its own process):

    {"speed": 20, "block": 1024, "overflow": [[5.0, 0.2]], "jump": [[8.0, 1.0]],
     "lost": [[10.0, 3.0]], "stall_writer": [[2.0, 4.0]]}

    overflow: at that second of audio the card flags lost samples and its
    clock jumps by that many seconds; jump: the clock jumps without the flag;
    silent: inputs (0 = first) that record nothing, as with nothing plugged in;
    lost: the card goes silent for that many seconds of wall time, then
    comes back (a new file starts); stall_writer: the writer is held for that
    many wall seconds (to fill the ring)."""

    def __init__(self, fs, channels, spec, first=0):
        self.fs, self.channels, self.first = fs, channels, first
        self.spec = dict(spec)
        self.speed = float(self.spec.get("speed", 1))
        self.block = int(self.spec.get("block", 1024))
        self.thread = None
        self.running = False
        self.t = 0.0            # card clock, s
        self.sent = 0           # frames delivered (in all its life)
        self.gone_until = 0.0
        self.lost = sorted(self.spec.get("lost", []))

    def describe(self):
        return "fake sound card (tests)"

    def open(self, callback):
        if time.monotonic() < self.gone_until:
            raise RuntimeError("fake sound card not there")
        self.running = True
        self.thread = threading.Thread(target=self._run, args=(callback,), daemon=True)
        self.thread.start()

    def _run(self, callback):
        events = {"overflow": sorted(self.spec.get("overflow", [])),
                  "jump": sorted(self.spec.get("jump", []))}
        n = self.block
        tt = np.arange(n) / self.fs
        while self.running:
            audio_s = self.sent / self.fs
            if self.lost and audio_s >= self.lost[0][0]:
                self.gone_until = time.monotonic() + self.lost.pop(0)[1]
                self.running = False       # silent: the recorder must notice
                return
            flag = False
            for kind in ("overflow", "jump"):
                ev = events[kind]
                if ev and audio_s >= ev[0][0]:
                    self.t += ev.pop(0)[1]
                    flag = flag or kind == "overflow"
            ph = 2 * np.pi * 1500 * (tt + audio_s)
            block = (np.sin(ph)[:, None] * 8000).astype(np.int16).repeat(
                self.first + self.channels, 1)
            for c in self.spec.get("silent", []):     # inputs with nothing plugged in
                block[:, c] = 0
            callback(block[:, self.first:], n, self.t + 1000.0, self.t + 1000.05, flag)
            self.t += n / self.fs
            self.sent += n
            time.sleep(n / self.fs / self.speed)

    def close(self):
        self.running = False
        if self.thread:
            self.thread.join(2)


# --- recorder -----------------------------------------------------------------
class Recorder:
    def __init__(self, folder, prefix="spoletta", device=None, fs=48000, channels=1,
                 duration=None, notes=None, card=None, ring_seconds=RING_SECONDS, first=0):
        self.folder, self.prefix = folder, prefix
        self.fs, self.channels, self.first_input = int(fs), int(channels), int(first)
        self.duration = duration
        self.notes = dict(notes or {})
        self.card = card or SoundCard(device, self.fs, self.channels, self.first_input)
        self.ch_peak = np.zeros(self.channels, np.int32)   # per recorded channel
        self.ch_frames = 0
        self.silent = []         # recorded channels (0 = first) found silent
        self.silent_warning = None
        self.ring = Ring(int(ring_seconds * self.fs), self.channels)
        self.stop_flag = threading.Event()
        self.reason = None
        self.error = None
        self.warning = None
        self.files = []          # finished and current files: dicts
        self.cur = None          # current file dict
        self.wav = None
        self.state = "starting"
        self.started = time.time()
        self.clock_sync = clock_synchronised()
        self.device_name = self.card.describe()
        self.free = None
        self.peak = 0
        self.rms_db = None
        self.clipped = 0
        self.hold_writer = 0.0   # tests: hold the writer until this monotonic time
        self._reset_stream()

    # -- sound card side (callback: no waiting, no growing) --
    def _reset_stream(self):
        self.first = True
        self.start = None        # datetime of the first frame of this stream
        self.next_adc = 0.0
        self.pending = 0         # frames of silence owed before the next audio
        self.last_audio = time.monotonic()
        self.events = []         # losses in this stream: [frame, frames, cause]

    def _loss(self, n, cause):
        pos = self.ring.w + self.pending
        ev = self.events[-1] if self.events else None
        if ev and ev[2] == cause and ev[0] + ev[1] == pos:
            ev[1] += n
        else:
            self.events.append([pos, n, cause])
        self.pending += n

    def callback(self, indata, frames, adc, now, overflow):
        self.last_audio = time.monotonic()
        if self.first:
            lag = now - adc if adc > 0 and now > adc else 0.0
            self.start = datetime.now(timezone.utc) - timedelta(seconds=min(lag, 1.0))
            self.first = False
        elif adc > 0 and self.next_adc > 0:
            jump = adc - self.next_adc
            if (overflow and jump * self.fs >= 1) or jump > BIG_JUMP:
                self._loss(int(round(min(jump, MAX_SILENCE) * self.fs)),
                           "sound card overflow" if overflow else "gap in the sound card clock")
            elif overflow:
                self.events.append([self.ring.w + self.pending, 0, "sound card overflow, "
                                    "length unknown (no silence inserted)"])
        elif overflow:
            self.events.append([self.ring.w + self.pending, 0, "sound card overflow, "
                                "length unknown (no silence inserted)"])
        self.next_adc = adc + frames / self.fs if adc > 0 else 0.0
        if self.pending:
            k = min(self.pending, self.ring.free())
            if k:
                self.ring.put_zeros(k)
                self.pending -= k
        if self.pending or self.ring.free() < frames:
            self._loss(frames, "writer too slow (ring buffer full)")
            return
        self.ring.put(indata)

    # -- writer thread --
    def _open_file(self):
        os.makedirs(self.folder, exist_ok=True)
        start = self.start
        path = os.path.join(self.folder, file_name(self.prefix, start))
        k = 1
        while os.path.exists(path):
            path = os.path.join(self.folder,
                                file_name(self.prefix, start)[:-4] + f"_{k}.wav")
            k += 1
        self.wav = WavWriter(path, self.fs, self.channels, start)
        self.cur = dict(path=path, start=start.isoformat(timespec="milliseconds")
                        .replace("+00:00", "Z"), base=self.ring.r, losses=[],
                        unknown=0, finished=False)
        self.files.append(self.cur)
        self._write_notes(final=False)

    def _close_file(self, why=""):
        if not self.wav:
            return
        try:
            self.wav.close()
        except OSError as e:
            self.error = self.error or f"cannot finish {self.wav.path}: {e}"
        self.cur["frames"] = self.wav.frames
        self.cur["finished"] = True
        self.cur["ended"] = why
        self._write_notes(final=True)
        self.wav = None

    def _file_losses(self):
        """Losses of the current file, in seconds from its start."""
        base = self.cur["base"]
        out, unknown = [], 0
        for pos, n, cause in list(self.events):
            if pos < base:
                continue
            if n == 0:
                unknown += 1
            else:
                out.append(((pos - base) / self.fs, n / self.fs, cause))
        return out, unknown

    def _write_notes(self, final):
        losses, unknown = self._file_losses()
        self.cur["losses"], self.cur["unknown"] = losses, unknown
        sync = {True: "synchronised (NTP)", False: "NOT synchronised",
                None: "synchronisation unknown"}[self.clock_sync]
        lines = [f"Recorded by Spoletta {__version__} from {self.device_name}, "
                 f"{self.inputs_text()}, {self.fs} Hz; computer clock {sync}."]
        if self.silent:
            lines.append(self.silent_text() + ".")
        if not final:
            lines.append("Recording in progress (or interrupted).")
        elif self.cur.get("ended"):
            lines.append(f"Ended: {self.cur['ended']}.")
        if losses:
            tot = sum(d for _, d, _ in losses)
            lines.append(f"{len(losses)} loss(es), {tot:.3f} s in all, filled with silence:")
            lines += [f"  at {t:.3f} s: {d:.3f} s ({c})" for t, d, c in losses]
        else:
            lines.append("No samples lost." if not unknown else "")
        if unknown:
            lines.append(f"{unknown} overflow(s) of unknown length: samples may be missing "
                         "there, no silence inserted.")
        n = dict(self.notes)
        n["start"] = self.cur["start"]
        n.setdefault("soundcard", self.device_name)
        n["recording"] = "\n".join(x for x in lines if x)
        try:
            notes_mod.save_notes(self.cur["path"], n)
        except OSError as e:
            self.warning = f"cannot write the notes: {e}"

    def _writer(self):
        last_sync = time.monotonic()
        win_peak, win_sq, win_n = 0, 0.0, 0
        last_level = time.monotonic()
        while True:
            if time.monotonic() < self.hold_writer:
                time.sleep(0.01)
                continue
            n = self.ring.available()
            if n == 0:
                if self.stream_done:
                    break
                time.sleep(0.02)
                continue
            if self.wav is None:
                self._open_file()
            try:
                for v in self.ring.views(min(n, self.fs)):   # at most 1 s at a time
                    room = (MAX_DATA - self.wav.bytes) // (2 * self.channels)
                    full = len(v) >= room
                    if full:
                        v = v[:room]
                    self.wav.write(v)
                    a = np.abs(v.astype(np.int32))
                    win_peak = max(win_peak, int(a.max()) if a.size else 0)
                    if len(a):
                        np.maximum(self.ch_peak, a.max(axis=0), out=self.ch_peak)
                        self.ch_frames += len(a)
                    win_sq += float(np.square(v, dtype=np.float64).sum())
                    win_n += v.size
                    self.clipped += int(np.count_nonzero(a >= 32767))
                    self.ring.advance(len(v))
                    if full:
                        self._rotate()
                        break
                self.wav.flush()
                if time.monotonic() - last_sync >= SYNC_EVERY:
                    self.wav.sync()
                    last_sync = time.monotonic()
                    self._check_space()
            except OSError as e:
                self.error = f"cannot write {self.wav.path}: {e}"
                self.stop_flag.set()
                break
            if not self.silent and self.ch_frames >= SILENT_AFTER * self.fs:
                self.silent = [c for c in range(self.channels)
                               if self.ch_peak[c] < SILENT_PEAK]
                if self.silent:
                    self.silent_warning = self.silent_text() + (
                        ": is the radio plugged into another input? Choose it in the "
                        "window (Input) or with --input")
            if time.monotonic() - last_level >= 0.25 and win_n:
                self.peak = win_peak
                self.rms_db = 10 * np.log10(win_sq / win_n / 32768.0 ** 2 + 1e-12)
                win_peak, win_sq, win_n = 0, 0.0, 0
                last_level = time.monotonic()

    def _rotate(self):
        """A new file when the WAV is about to pass 4 GiB: the next one starts
        where this ends, without a gap."""
        frames = self.wav.frames
        self._close_file("4 GiB reached, the recording continues in the next file")
        self.start = self.start + timedelta(seconds=frames / self.fs)
        self._open_file()

    def _check_space(self):
        try:
            self.free = shutil.disk_usage(self.folder).free
        except OSError:
            return
        if self.free < STOP_FREE:
            self.reason = "the disk is almost full"
            self.stop_flag.set()
        elif self.free < WARN_FREE:
            self.warning = f"little free space: {self.free / 2**30:.2f} GiB"

    # -- main loop --
    def run(self):
        os.makedirs(self.folder, exist_ok=True)
        self._check_space()
        if self.free is not None and self.free < STOP_FREE:
            raise RuntimeError("not enough free space to record")
        try:
            while not self.stop_flag.is_set():
                if not self._one_stream():
                    break
        finally:
            self.state = "stopped"

    def _one_stream(self):
        """Record from the sound card until a stop or until it goes away.
        True to try again with the card (it went away), False to finish."""
        self._reset_stream()
        self.stream_done = False
        try:
            self.card.open(self.callback)
        except Exception as e:
            if not self.files:                 # never opened: a real error
                raise RuntimeError(f"cannot open the sound card: {e}")
            self.state = "waiting for the sound card"
            return self._wait(RETRY_EVERY)
        self.state = "recording"
        writer = threading.Thread(target=self._writer, name="writer", daemon=True)
        writer.start()
        lost = False
        try:
            while not self.stop_flag.is_set():
                if self.duration and self.total_seconds() >= self.duration:
                    self.reason = "duration reached"
                    break
                if time.monotonic() - self.last_audio > DEVICE_SILENT:
                    lost = True
                    self.warning = "the sound card went away; waiting for it to come back"
                    break
                self.stop_flag.wait(0.1)
        finally:
            self.card.close()
            # silence still owed for what was lost just before the end
            while self.pending and writer.is_alive():
                k = min(self.pending, self.ring.free())
                if k:
                    self.ring.put_zeros(k)
                    self.pending -= k
                else:
                    time.sleep(0.01)
            self.stream_done = True
            writer.join()
            self._close_file("the sound card went away" if lost
                             else (self.reason or "stopped"))
        if lost and not self.stop_flag.is_set():
            self.state = "waiting for the sound card"
            return True
        return False

    def inputs_text(self):
        a, b = self.first_input + 1, self.first_input + self.channels
        return f"input {a}" if a == b else f"inputs {a}-{b}"

    def silent_text(self):
        names = ", ".join(str(self.first_input + c + 1) for c in self.silent)
        return (f"input {names} records silence" if len(self.silent) == 1
                else f"inputs {names} record silence")

    def _wait(self, s):
        self.stop_flag.wait(s)
        return not self.stop_flag.is_set()

    def total_seconds(self):
        done = sum(f.get("frames", 0) for f in self.files if f["finished"])
        return (done + (self.wav.frames if self.wav else 0)) / self.fs

    def status(self):
        cur = self.cur
        losses = [x for f in self.files if f["finished"] for x in f["losses"]]
        if cur and not cur["finished"]:
            losses += self._file_losses()[0]
        unknown = sum(f.get("unknown", 0) for f in self.files)
        return dict(
            pid=os.getpid(), version=__version__, state=self.state,
            heartbeat=time.time(), started=self.started, finished=self.state == "stopped",
            device=self.device_name, fs=self.fs, channels=self.channels,
            inputs=self.inputs_text(), silent=[self.first_input + c + 1 for c in self.silent],
            file=self.wav.path if self.wav else (cur["path"] if cur else None),
            data_start=self.wav.data_start if self.wav else None,
            files=[f["path"] for f in self.files],
            start=cur["start"] if cur else None,
            seconds=self.total_seconds(),
            file_seconds=self.wav.frames / self.fs if self.wav else 0,
            peak=self.peak, rms_db=self.rms_db, clipped=self.clipped,
            losses=len(losses), lost_seconds=sum(d for _, d, _ in losses),
            unknown_losses=unknown, ring_used=self.ring.available() / self.ring.size,
            free=self.free, clock_synchronised=self.clock_sync,
            warning="; ".join(w for w in (getattr(self, "silent_warning", None),
                                          self.warning) if w) or None,
            error=self.error, reason=self.reason)


# --- running it ---------------------------------------------------------------
def write_status(data):
    os.makedirs(state_dir(), exist_ok=True)
    tmp = status_path() + f".{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, status_path())


def recover_interrupted(say=print):
    """After a recorder that died (killed, power cut): set the header of its
    last file from the file's length, and say so in its notes. Returns the
    repaired paths."""
    st = read_status()
    if not st or st.get("finished") or is_running(st):
        return []
    out = []
    for p in st.get("files", [])[-1:]:
        if not os.path.exists(p):
            continue
        try:
            frames = repair_header(p)
        except OSError as e:
            say(f"cannot repair {p}: {e}")
            continue
        if frames is None:
            continue
        out.append(p)
        try:
            n = notes_mod.load_notes(p)
            n["recording"] = (n.get("recording", "").replace(
                "Recording in progress (or interrupted).",
                "The recorder was interrupted; the file header was set from its length "
                f"({frames / st.get('fs', 48000):.1f} s).")).strip()
            notes_mod.save_notes(p, n)
        except (OSError, RuntimeError):
            pass
        say(f"repaired the interrupted recording {p}")
    st["finished"] = True
    st["state"] = "interrupted"
    write_status(st)
    return out


def record(folder, prefix="spoletta", device=None, fs=None, channels=1, duration=None,
           notes=None, say=print, first=0):
    """Record until a stop (Ctrl+C, SIGTERM, the stop file), the duration, a
    full disk or a write error. Returns the recorder."""
    if is_running():
        raise RuntimeError("a recorder is already running (spoletta record --stop stops it)")
    recover_interrupted(say)
    try:
        os.remove(stop_path())
    except FileNotFoundError:
        pass
    fake = os.environ.get("SPOLETTA_FAKE_INPUT")
    if fake:
        spec = json.loads(fake)
        fs = int(fs or 48000)
        card = FakeCard(fs, channels, spec, first)
    else:
        try:
            import sounddevice as sd
        except (ImportError, OSError) as e:
            raise RuntimeError(f"recording needs sounddevice and PortAudio ({e}), e.g.\n"
                               "  pipx install 'spoletta[gui]'")
        info = sd.query_devices(device, "input")
        if first + channels > info["max_input_channels"]:
            raise RuntimeError(f"{info['name']} has {info['max_input_channels']} input(s): "
                               f"cannot record input {first + channels}")
        if fs is None:
            fs = int(info["default_samplerate"])
        card = SoundCard(device, int(fs), channels, first)
    rec = Recorder(folder, prefix, device, fs, channels, duration, notes, card, first=first)
    if fake:
        stall = json.loads(fake).get("stall_writer")
        if stall:
            rec._stall = stall

    def on_signal(sig, frame):
        rec.reason = "stopped"
        rec.stop_flag.set()
    old = {}
    for s in (signal.SIGINT, signal.SIGTERM):
        try:
            old[s] = signal.signal(s, on_signal)
        except (ValueError, OSError):      # not in the main thread
            pass
    failure = []

    def runner():
        try:
            rec.run()
        except Exception as e:
            rec.error = str(e)
            failure.append(e)
        finally:
            rec.stop_flag.set()
    th = threading.Thread(target=runner, name="recorder")
    th.start()
    stall = getattr(rec, "_stall", None)
    t0 = time.monotonic()
    shown = None
    try:
        while th.is_alive():
            if os.path.exists(stop_path()):
                rec.reason = "stopped"
                rec.stop_flag.set()
            if stall and time.monotonic() - t0 >= stall[0][0]:
                rec.hold_writer = time.monotonic() + stall.pop(0)[1]
            try:
                write_status(rec.status())
            except OSError:
                pass
            if rec.state != shown:
                say(f"{rec.state}" + (f": {rec.cur['path']}" if rec.cur and
                                      rec.state == "recording" else ""))
                shown = rec.state
            th.join(STATUS_EVERY)
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        write_status(rec.status())
        try:
            os.remove(stop_path())
        except FileNotFoundError:
            pass
    if failure and not rec.files:
        raise RuntimeError(str(failure[0]))
    return rec


def spawn(args, log=None):
    """Start ``spoletta record ARGS`` as a process of its own, which outlives
    the window that starts it."""
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "--recorder", *args]
    else:
        cmd = [sys.executable, "-m", "spoletta", "record", *args]
    os.makedirs(state_dir(), exist_ok=True)
    out = open(log or log_path(), "ab")
    kw = dict(stdin=subprocess.DEVNULL, stdout=out, stderr=out, close_fds=True)
    if sys.platform == "win32":
        kw["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP
                               | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW)
    else:
        kw["start_new_session"] = True
    try:
        return subprocess.Popen(cmd, **kw)
    finally:
        out.close()


# --- command line ---------------------------------------------------------------
# kept here, without the decoder, so that the recorder starts at once
def parse_duration(text):
    """'900', '15m', '1h30m', '90s' -> seconds."""
    if text is None:
        return None
    t = text.strip().lower()
    if re.fullmatch(r"\d+(\.\d+)?", t):
        return float(t)
    parts = re.findall(r"(\d+(?:\.\d+)?)([hms])", t)
    if not parts or "".join(n + u for n, u in parts) != t:
        raise SystemExit(f"cannot read the duration {text!r} (e.g. 900, 15m, 1h30m)")
    return sum(float(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in parts)


def command(a):
    if a.list_devices:
        try:
            devs = input_devices()
        except (ImportError, OSError) as e:
            sys.exit(f"recording needs sounddevice and PortAudio ({e})")
        for i, name, ch, fs in devs:
            print(f"{i:3d}  {name}  ({ch} channels, {fs} Hz)")
        return
    if a.status or a.stop:
        st = read_status()
        running = is_running(st)
        if a.stop:
            if not running:
                sys.exit("no recorder is running")
            request_stop()
            for _ in range(100):
                time.sleep(0.1)
                if not is_running():
                    break
            st = read_status()
        if not st:
            print("no recorder has run yet")
            return
        print(record_status_text(st, running and not a.stop))
        return
    if not a.output:
        sys.exit("give the folder for the recordings with -o")
    notes = {}
    if a.satellite:
        notes["satellite"] = a.satellite
    if a.station:
        if a.station not in notes_mod.load_stations():
            sys.exit(f"no station profile {a.station!r} (spoletta station lists them)")
        notes["station"] = a.station
    if a.frequency:
        notes["frequency"] = a.frequency
    device = a.device
    if device is not None and device.isdigit():
        device = int(device)
    if a.input < 1:
        sys.exit("--input counts from 1")
    rec = record(a.output, a.satellite or "spoletta", device, a.rate, a.channels,
                 parse_duration(a.duration), notes, first=a.input - 1)
    st = rec.status()
    print(record_status_text(st, False))
    if rec.error:
        sys.exit(rec.error)


def record_status_text(st, running):
    out = [f"Recorder: {'running, ' if running else ''}{st.get('state')}"]
    for p in st.get("files", []):
        out.append(f"  {p}")
    out.append(f"Recorded {st.get('seconds', 0):.1f} s from {st.get('device')} "
               f"({st.get('inputs') or str(st.get('channels')) + ' channel(s)'}, "
               f"{st.get('fs')} Hz)")
    if st.get("losses"):
        out.append(f"Losses filled with silence: {st['losses']} "
                   f"({st.get('lost_seconds', 0):.3f} s); see the notes of the recording")
    else:
        out.append("No samples lost")
    if st.get("unknown_losses"):
        out.append(f"Overflows of unknown length: {st['unknown_losses']}")
    for k in ("reason", "warning", "error"):
        if st.get(k):
            out.append(f"{k.capitalize()}: {st[k]}")
    return "\n".join(out)


def add_arguments(p):
    p.add_argument("-o", "--output", help="folder for the recordings")
    p.add_argument("--satellite", metavar="NAME", help="satellite: file name and notes")
    p.add_argument("--station", metavar="NAME", help="station profile for the notes")
    p.add_argument("--frequency", metavar="MHZ", help="downlink frequency for the notes")
    p.add_argument("--device", help="input: number or part of the name "
                                    "(spoletta record --list-devices)")
    p.add_argument("--rate", type=int, help="sample rate (default: the sound card's own)")
    p.add_argument("--input", type=int, default=1, metavar="N",
                   help="sound card input to record, from 1 (default 1; on a stereo "
                        "input 1 is left, 2 is right)")
    p.add_argument("--channels", type=int, default=1,
                   help="how many inputs from --input on (default 1; 2 for both sides)")
    p.add_argument("--duration", help="stop after this long (e.g. 900, 15m, 1h30m)")
    p.add_argument("--list-devices", action="store_true", help="list the sound card inputs")
    p.add_argument("--status", action="store_true", help="show the recorder's status")
    p.add_argument("--stop", action="store_true", help="stop the running recorder")


def main(argv=None):
    """``spoletta record`` without loading the decoder."""
    import argparse
    ap = argparse.ArgumentParser(prog="spoletta record",
                                 description="record from the sound card into a new WAV file")
    add_arguments(ap)
    try:
        command(ap.parse_args(argv))
    except RuntimeError as e:
        sys.exit(str(e))
