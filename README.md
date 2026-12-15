# robot36

A command-line **SSTV Robot36** decoder built for weak satellite recordings:
noisy signal, damaged or missing header (VIS), several transmissions in one
file.

It was written for passes of amateur satellites received with a handheld
radio and a whip antenna, where the signal fades in and out.

## Install

Needs Python 3.9+ and, for formats other than WAV, `ffmpeg`.

```
pipx install git+https://github.com/fedeb95/robot36
```

or, in a virtual environment, `pip install git+https://github.com/fedeb95/robot36`.

Nothing to install? `robot36.py` is a single file: with `numpy`, `scipy` and
`Pillow` available you can also run `python3 robot36.py ...` directly.

## Usage

```
# A whole recorded pass: finds the transmissions and the noise-only stretches
# by itself, decodes, and combines receptions of the same image.
robot36 analyze pass.wav -o results/ [--format jpg]

# Several separate recordings (or excerpts): align and combine.
robot36 combine rec1.wav rec2.wav -o results/ [--noise pass.wav:50-110]

# A single recording.
robot36 decode rec.wav -o image.png [--noise FILE:START-END] [--start-line N]
```

Common options:

- `--noise FILE:START-END`: a stretch (in seconds) with noise only, no
  transmission, used as the profile to subtract. `analyze` finds it by itself.
- `--no-cleanup`: raw decoding, no cleanup at all.
- `--scale N`: pixel upscaling (e.g. 3 gives 960×720).
- `--start-line N` (`decode` only): when the header is missing, the image line
  the recording starts at.

Input files are only read. Nothing is ever overwritten: output files and
folders must not exist yet.

## What it does

1. **FM demodulation** of the audio, with **click removal** (the short spikes
   a weak FM signal produces).
2. **Noise subtraction** (spectral) when a noise profile is available: each
   transmission is decoded with and without it, and the version with more clean
   lines is kept.
3. **Sync pulses**: finds the line pulses, corrects the sound card clock error
   (slanted images) and detects cuts in the audio.
4. **Vertical position**: from the header, cross-checked with each line's
   separator tone (1500 Hz on even lines) so colours come out right; without a
   header, by matching other receptions of the same image or from the sharp
   start/end of the transmission.
5. **Combining**: line-by-line average weighted by the noise measured on the
   sync pulse, only when the similarity between receptions has a sharp peak.
   Different images of the same series (same title and overlay, different
   picture) are kept apart.
6. **Image cleanup** scaled to each line's noise; colour is cleaned separately
   (it is sent at half resolution).

## Limits

- Robot36 only (the VIS is read and reported if it is another mode).
- Where the signal was lost there is nothing to recover: those lines stay noise.
- Without a header the vertical position is an estimate: check it by eye.

## License

MIT, see [LICENSE](LICENSE).
