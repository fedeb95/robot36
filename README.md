# Spoletta

*Spoletta* is Italian for the shuttle of a loom, which carries the thread
back and forth and weaves the cloth line after line, the way an SSTV image is
built, and the way this program weaves together the lines of several
receptions of the same image.

A command-line **SSTV Robot36** decoder built for weak satellite recordings:
noisy signal, damaged or missing header (VIS), several transmissions in one
file.

It was written for passes of amateur satellites received with a handheld
radio and a whip antenna, where the signal fades in and out.

**By default it only decodes.** Every pixel comes from the received signal:
nothing is repaired, interpolated or smoothed, and a line that was not
received stays black. Cleanups are opt-in, and the program measures and
reports what they do.

## Install

Needs Python 3.9+ and, for formats other than WAV, `ffmpeg`.

```
pipx install git+https://github.com/fedeb95/spoletta
```

or, in a virtual environment, `pip install git+https://github.com/fedeb95/spoletta`.

For the optional window (`spoletta gui`), install the `gui` extra, which adds
matplotlib:

```
pipx install "spoletta[gui] @ git+https://github.com/fedeb95/spoletta"
```

Nothing to install? `spoletta.py` is a single file: with `numpy`, `scipy` and
`Pillow` available you can also run `python3 spoletta.py ...` directly.

## Usage

```
# A whole recorded pass: finds the transmissions by itself, decodes, and
# combines receptions of the same image.
spoletta analyze pass.wav -o results/ [--format jpg] [--cleanup]

# Several separate recordings (or excerpts): align and combine.
spoletta combine rec1.wav rec2.wav -o results/ [--cleanup] [--noise pass.wav:50-110]

# A single recording.
spoletta decode rec.wav -o image.png [--cleanup] [--start-line N]

# Measure the decoder on a known image with real noise from a recording.
spoletta bench --noise pass.wav:50-110 [--image test.png] [-o bench/]

# Window: spectrogram of the recording with the decoded images aligned to it.
spoletta gui pass.wav [--cleanup]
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

## The window (`spoletta gui`)

It decodes the recording as `analyze` does (nothing is saved) and shows:

- the spectrogram of the whole recording, with the transmissions found;
- a strip with one mark per decoded line, coloured by the noise measured on
  its sync pulse: green = good, red = lost, grey = not placed in any image;
- the demodulated frequency of the selected line against the Robot36
  reference tones (sync, luminance, separator, colour);
- the decoded images.

Click the spectrogram or the strip to see which image line that moment
became; click an image to see where its line is in the audio (all the
receptions of that line are highlighted). Keys: left/right = previous/next
line, Home = whole recording, m = mask of modified pixels (with `--cleanup`).
The matplotlib toolbar zooms and pans.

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

## License

MIT, see [LICENSE](LICENSE).
