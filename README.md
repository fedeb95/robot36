# Spoletta

An **SSTV Robot36** decoder for noisy recordings: it gets the most out of a
weak signal that fades in and out, with a damaged or missing header (VIS),
and it measures how good the result is. It comes as a desktop application
and as a command-line tool.

It was written for recordings of whole amateur satellite passes, analysed
after the pass, which may hold several transmissions in one file.

*Spoletta* is Italian for the shuttle of a loom, which carries the thread
back and forth and weaves the cloth line after line, the way an SSTV image is
built.

**By default it only decodes.** Every pixel comes from the received signal:
nothing is repaired, interpolated or smoothed, and a line that was not
received stays black. Cleanups are opt-in, and the program measures and
reports what they do.

![Spoletta with a whole pass of UMKA-1: the spectrogram of the recording with
the satellite's elevation, the three images found, the measures of image 3
and the demodulated frequency of one line](https://raw.githubusercontent.com/fedeb95/spoletta/main/docs/images/main.jpg)

*A pass of UMKA-1 (RS40S), received on 15 December 2026: three
transmissions, three images. The start of the recording is estimated, so the
satellite positions are approximate.*

## Install

### Desktop application

Download the installer for your system from the
[Releases page](https://github.com/fedeb95/spoletta/releases):

| System | File |
|---|---|
| Windows | `Spoletta-…-windows-setup.exe` (or the portable `.zip`) |
| Linux | `Spoletta-…-linux-x86_64.AppImage` |

The installers are not signed yet, so the system warns the first time:

- **Windows**: in the "Windows protected your PC" window choose
  *More info* → *Run anyway*.
- **Linux**: make the file executable (`chmod +x Spoletta-*.AppImage`) and
  run it.

### With Python (command line, and the application)

Needs Python 3.10 or later.

```
pipx install spoletta            # command line only
pipx install "spoletta[orbit]"   # command line with the pass geometry
pipx install "spoletta[gui]"     # command line and application (spoletta-gui),
                                 # pass geometry included
```

To try the development version from GitHub:
`pipx install "spoletta[gui] @ git+https://github.com/fedeb95/spoletta"`.

WAV, FLAC, OGG and MP3 are read directly; other formats need `ffmpeg`.

## Recording a pass

Spoletta records from the sound card itself: *Recording → Record from the
sound card* (Ctrl+R) in the application, or on the command line:

```
spoletta record -o recordings/ --satellite UMKA-1 --station Home --duration 15m
spoletta record --list-devices      # the sound cards, and their numbers for --device
spoletta record -o recordings/ --device M-Track --input 2   # the radio on the right input
spoletta record --status            # what the recorder is doing
spoletta record --stop
```

Start a little before the satellite rises and stop after it sets (or give
`--duration`). The recording is named with the UTC time of its first sample
(`UMKA-1_20261220T203512Z.wav`, also in the WAV's `bext` chunk), and its
reception notes get the start, the sound card and the satellite, so the
[pass geometry](#time-and-pass-geometry) works at once, with nothing to
estimate.

Not losing audio comes first:

- The recorder is a process of its own. The window only starts and watches
  it: closing Spoletta, or Spoletta crashing, does not stop the recording;
  opening the recording window again shows it going on (or stop it with
  `spoletta record --stop`).
- The audio goes to the disk at once, through a buffer allocated once: the
  memory used is the same after ten minutes or ten hours. The file is
  readable at any moment: its header is updated and the file synced to disk
  every 2 seconds, so a power cut loses at most those seconds, and the next
  start repairs the header of an interrupted recording.
- A loss of samples is never hidden. When the sound card reports one, or the
  disk could not keep up, the recorder writes silence of the same length, so
  the times of everything after it stay right, and lists where and how long
  in the notes of the recording (*Recording (sound card, losses)*) and in the
  window.
- Free space is watched: a warning under 1 GiB, and the file is closed
  cleanly under 200 MiB. If the sound card goes away (USB cable pulled), the
  file is closed and, when it comes back, a new file starts with its own
  time. Past 4 GiB (about 12 hours at 48 kHz) the recording continues in a
  new file, without a gap.
- The window shows the level (and clipped samples: lower the volume), the
  losses, the free space, whether the computer clock is synchronised, and a
  scrolling spectrogram of the last minute.
- Choose the input the radio is plugged into (*Input* in the window,
  `--input` on the command line; on a stereo input 1 is left, 2 is right).
  An input that records silence is reported after a few seconds: the radio
  is probably on the other one.

Keep the whole recording as it is: cutting its beginning moves every time in
it. On Linux, recording needs PortAudio (`libportaudio2`, already in most
distributions and in the AppImage).

With another program, put the UTC start time in the file name: it is the only
way to know later when each line was received (WAV files and Audacity
projects do not store it). With the computer's clock synchronised (NTP), for
example with `sox`:

```
rec -c 1 -r 44100 "UMKA-1_$(date -u +%Y%m%dT%H%M%SZ).wav"
```

Spoletta reads this time and shows, for every line, the real time and, with
the satellite's orbital elements and your location (see [Time and pass
geometry](#time-and-pass-geometry)), its elevation, azimuth and range.

## The application

Open a recording of a pass (*File → Open*, or drag it onto the window).
Spoletta finds the Robot36 transmissions and decodes them in the background.
The decoding is kept, so the same recording opens again in a second or two:
it is used only if the file, the version of Spoletta and the cleanups are the
same. *File → Decode again* (F5) repeats it from scratch. Kept decodings
(about 50 MB for an 11-minute pass) are in your user cache folder
(`~/.cache/spoletta` on Linux, `%LOCALAPPDATA%\spoletta\cache` on Windows),
never next to the recording; the oldest go above 1 GB, and *Decoding →
Remove kept decodings* empties it. The command line always decodes.

Across the top is the **whole recording**: the spectrogram, a coloured bar
over each transmission (the colour of the image it became) and a strip with
one mark per decoded line, coloured by the noise measured on its sync pulse:
green = good, red = lost, grey = not placed in any image.

Below, you work on **one image at a time**:

- on the left, the list of the images found, with their good lines and SNR:
  click one to work on it (or PgUp/PgDn);
- in the middle, the image;
- on the right, its **measures** and the demodulated frequency of the
  selected line against the Robot36 reference tones.

The measures of an image are the lines received, how many are good, the
signal-to-noise ratio and whether its vertical position comes from the header;
for each transmission it comes from, the header, the good lines and the
longest stretch of them (how long the signal held), the noise and SNR, the
sharpness of edges, the shift of the tones from their frequency and the sound
card clock error. With cleanups, also the share of reconstructed, replaced
and smoothed pixels, and the values without cleanup. All of them are measured
on the parts of each line whose value is known in advance, so no reference
image is needed.

*View → Overview of all images* (Ctrl+2) shows all the images side by side
with the full table of measures; click an image to open it.

![The overview: the three images side by side and the reception
report](https://raw.githubusercontent.com/fedeb95/spoletta/main/docs/images/overview.jpg)

Click the spectrogram or the strip to see which image line that moment
became (the image switches by itself); click the image to see where its line
is in the audio (all the receptions of that line are highlighted). The mouse
wheel zooms the spectrogram (Home shows it whole); the image is always shown
whole. Keys: left/right = previous/next line in the audio, up/down = line
above/below in the image, Shift = 10 lines, PgUp/PgDn = previous/next image,
Home = whole view, M = mask of modified pixels (with cleanups).

![Moving down image 3 with the arrow keys: the selected line in the image,
its place in the audio and its demodulated frequency](https://raw.githubusercontent.com/fedeb95/spoletta/main/docs/images/navigate.gif)

*Recording → Reception notes* (Ctrl+I) holds what you know about the
recording: satellite, frequency, start time, location, station, conditions.
The start time is picked with a calendar and a clock, in UTC or in your
computer's local time (it is kept in UTC; the other zone is shown below it).
With the start time, the location and the orbital elements (*Download from
CelesTrak* or *Load from file*), the satellite's elevation is drawn under the
line strip, every line shows where the satellite was, and *View → Pass
geometry* (Ctrl+3) shows the pass on a sky plot, with each decoded line
coloured by its quality, next to the SNR of every line against the
elevation; the selected line is circled on both, and clicking a point there
selects its line. *Recording → Station profiles* keeps your equipment and usual
location, to pick them for each recording.

![The pass geometry: the pass on a sky plot with every decoded line coloured
by its quality, and the SNR of every line against the satellite's
elevation](https://raw.githubusercontent.com/fedeb95/spoletta/main/docs/images/geometry.png)

In this pass the first two transmissions came while the satellite was low in
the south; the third, by far the cleanest, while it was 30–40° high in the
north-west.

*File → Save images* writes the images, their masks (with cleanups), the
pass geometry plots (`pass_geometry.png`, when the geometry is known) and the
report into a new folder inside the folder you choose. *File → Save the pass
geometry plots* saves them as shown, with the selected line, as PNG, SVG or
PDF. Cleanups are chosen in
the *Decoding* menu and apply when the recording is decoded (again).

## Command line

```
# A single recording.
spoletta decode rec.wav -o image.png [--cleanup] [--start-line N]

# A whole recorded pass: finds the transmissions by itself and decodes them
# (if the same image was received more than once, the receptions are combined).
spoletta analyze pass.wav -o results/ [--format jpg] [--cleanup]

# Optional: several separate recordings (or excerpts) of the same image,
# aligned and combined.
spoletta combine rec1.wav rec2.wav -o results/ [--cleanup] [--noise pass.wav:50-110]

# Measure the decoder on a known image with real noise from a recording.
spoletta bench --noise pass.wav:50-110 [--image test.png] [-o bench/]

# The application, optionally opening a recording.
spoletta gui [pass.wav] [--cleanup]

# Record from the sound card (see "Recording a pass").
spoletta record -o recordings/ --satellite UMKA-1 [--device N] [--duration 15m]

# Reception notes of a recording (kept in pass.wav.spoletta.json), and
# station profiles.
spoletta notes pass.wav satellite=UMKA-1 station=Home --download-tle
spoletta station Home locator=JN61fv antenna="QFH" radio="..."
```

Options:

- `--cleanup [LIST]`: opt-in cleanups, comma separated. A bare `--cleanup`
  turns them all on; put it after the input file, or write `--cleanup=all`.
  - `clicks`: repairs FM clicks (short drops of a weak signal) by interpolating
    the frequency over them. Mostly useful when the signal is very weak: it
    keeps the sync pulses readable. It can also fire on very sharp real
    edges: check the mask.
  - `noise`: subtracts the spectrum of a noise-only stretch. Needs `--noise`,
    except with `analyze`, which finds noise-only stretches by itself.
  - `image`: smooths each line in proportion to its measured noise, replaces
    isolated impulsive pixels, smooths the colour (sent at half resolution).
- `--noise FILE:START-END`: a stretch (in seconds) with noise only, no
  transmission.
- `--scale N`: pixel upscaling (e.g. 3 gives 960×720).
- `--start-line N` (`decode` only): when the header is missing, the image line
  the recording starts at.
- `--start TIME`, `--location LOC`, `--station NAME`, `--satellite NAME`,
  `--tle FILE`, `--download-tle`, `--exact-location` (`decode` and
  `analyze`): see [Time and pass geometry](#time-and-pass-geometry).

Input files are only read. Nothing is ever overwritten: output files and
folders must not exist yet. `analyze` and `combine` also write a `report.txt`;
`analyze` also writes `pass_geometry.png` when the geometry is known and
matplotlib is installed.

## Time and pass geometry

**Start time.** Spoletta takes it, in this order, from `--start` (ISO 8601,
e.g. `2026-12-15T20:28:07Z`; a time without its zone is refused), from the
notes, from the file name (`…_20261215T202807Z.wav`, see
[Recording a pass](#recording-a-pass); only times marked `Z`, i.e. UTC,
count) or from the `bext` chunk of a Broadcast Wave file (which does not
state the time zone: it is taken as UTC, and the report says so). Times are
then shown in UTC everywhere.

<img src="https://raw.githubusercontent.com/fedeb95/spoletta/main/docs/images/notes.png" width="480" alt="The reception notes: the
start of the recording picked with a calendar and a clock, in UTC or local
time">

**Location.** A Maidenhead locator (`JN61fv`, accurate to a few km) or
latitude, longitude and altitude, from `--location`, the notes or a station
profile. It stays on your computer: reports and saved images carry only the
4-character locator, unless you ask for the exact position
(`--exact-location`, or *File → Include the exact location in saved files*).

**Orbital elements.** From a TLE file (`--tle`; when it holds several sets,
the one nearest to the recording's date is used) or downloaded from
CelesTrak (`--download-tle`, *Download from CelesTrak*), which receives only
the satellite's name or NORAD number. CelesTrak serves only current elements:
for an old recording load elements from the day of the pass from a file
(e.g. from Space-Track); elements more than 3 days away from the recording
get a warning.

With all three, the report gives the highest point of the pass and, for each
transmission and image, the time, the elevation and azimuth range and the
range in km; the saved images carry the notes, the time and the geometry in
their metadata (PNG text, JPEG comment). Doppler is not corrected: on FM it
does not shift the audio tones.

## Measuring the results

Every Robot36 line carries parts whose value is known in advance: the 1200 Hz
sync pulse and the 1500 Hz porch after it. The quality report measures on
them, so no reference image is needed:

- **noise**: deviation from 1200 Hz inside the sync pulse, in grey levels out
  of 255 (lower is better);
- **edge**: width of the 1200→1500 Hz step, in pixels (lower is sharper).

With `--cleanup` the report also gives the same numbers without cleanup, and
each image gets a `_mask.png`:

| colour | meaning |
|---|---|
| black | received and untouched |
| grey | smoothed (brighter = more) |
| red | reconstructed by the `clicks` cleanup |
| yellow | replaced by the `image` cleanup |
| blue | line not received |

`bench` encodes a known image (by default a built-in test pattern) as Robot36,
adds real noise taken from your recording at increasing levels, decodes it
with each cleanup and reports how close the result is to the original (PSNR,
separately for flat areas and for fine detail) next to the noise and edge
measured by the report. Note that noise added to a clean signal does not
reproduce exactly the clicks of a weak FM signal.

## What it does

1. **FM demodulation**: band-pass 900–2450 Hz, instantaneous frequency,
   low-pass 3 kHz. Linear filtering only.
2. **Sync pulses**: finds the line pulses, corrects the sound card clock error
   (slanted images) and detects cuts in the audio.
3. **Vertical position**: from the header, cross-checked with each line's
   separator tone (1500 Hz on even lines) so colours come out right; without a
   header, by matching other receptions of the same image or from the sharp
   start/end of the transmission. These are estimates and are reported as such.
4. **Combining**: line-by-line average weighted by the noise measured on the
   sync pulse, only when the similarity between receptions has a sharp peak.
   Different images of the same series (same title and overlay, different
   picture) are kept apart.
5. **Cleanups**, only if asked (see above).

## Limits

- Robot36 only (the VIS is read and reported if it is another mode).
- Where the signal was lost there is nothing to recover: those lines stay noise.
- Without a header the vertical position is an estimate: check it by eye.

## Development

```
pip install -e ".[gui,dev]"
python -m pytest
```

The tests use synthetic signals only. The design and the roadmap are in
[docs/design.md](https://github.com/fedeb95/spoletta/blob/main/docs/design.md).

## License

MIT, see [LICENSE](https://github.com/fedeb95/spoletta/blob/main/LICENSE).
