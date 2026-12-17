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
pipx install "spoletta[gui]"     # command line and application (spoletta-gui)
```

To try the development version from GitHub:
`pipx install "spoletta[gui] @ git+https://github.com/fedeb95/spoletta"`.

WAV, FLAC, OGG and MP3 are read directly; other formats need `ffmpeg`.

## Recording a pass

Put the UTC start time in the file name: it is the only way to know later
when each line was received (WAV files and Audacity projects do not store
it). With the computer's clock synchronised (NTP), for example with `sox`:

```
rec -c 1 -r 44100 "UMKA-1_$(date -u +%Y%m%dT%H%M%SZ).wav"
```

Start a little before the satellite rises, stop with Ctrl+C after it sets,
and keep this whole recording as it is: cutting its beginning moves every
time in it. A future version of Spoletta will read this time and show, for
every line, the real time and the satellite's elevation and azimuth.

## The application

Open a recording of a pass (*File → Open*, or drag it onto the window).
Spoletta finds the Robot36 transmissions and decodes them in the background.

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

Click the spectrogram or the strip to see which image line that moment
became (the image switches by itself); click the image to see where its line
is in the audio (all the receptions of that line are highlighted). The mouse
wheel zooms the spectrogram and the image; double-click the image to see it
whole. Keys: left/right = previous/next line in the audio, up/down = line
above/below in the image, Shift = 10 lines, PgUp/PgDn = previous/next image,
Home = whole view, M = mask of modified pixels (with cleanups).

*File → Save images* writes the images, their masks (with cleanups) and the
report into a new folder inside the folder you choose. Cleanups are chosen in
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

Input files are only read. Nothing is ever overwritten: output files and
folders must not exist yet. `analyze` and `combine` also write a `report.txt`.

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
