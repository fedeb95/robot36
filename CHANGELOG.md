# Changelog

## 0.5.0 (unreleased)

- **Weak transmissions without a header** are no longer left out: with too
  few good lines to compare with the other images (from 10 good lines) they
  become an image of their own, with the vertical position estimated and
  said so in the report.
- Recording: choose the sound card input (`--input`, *Input* in the window;
  on a stereo input 1 is left, 2 is right). An input that records silence
  (nothing plugged in) is reported in the window, the status and the notes.
  The scrolling spectrogram mixes the recorded channels, as the decoder does.
- `spoletta decode` on a file with sync-like pulses but no Robot36 line says
  so instead of failing.
- **Recording from the sound card**: `spoletta record` and *Recording →
  Record from the sound card* (Ctrl+R). The recorder is a process of its own,
  so closing or crashing the window never stops it; the window can be opened
  again and shows the recording going on.
- Bounded memory (a ring buffer allocated once), a file readable at any
  moment (header and fsync every 2 s; an interrupted recording is repaired at
  the next start), files named with the UTC time of the first sample, which
  also goes into the `bext` chunk and the reception notes.
- Lost samples (sound card overflow, a jump in its clock, a disk that could
  not keep up) are filled with silence of the same length, so later times
  stay right, and listed in the notes and in the window.
- Free space watched (warning, then a clean stop); a sound card that goes
  away closes the file and a new one starts when it comes back; a new file
  past 4 GiB, without a gap.
- The window shows level, clipping, losses, free space, clock
  synchronisation and a scrolling spectrogram of the last minute.
- `spoletta record` starts without loading the decoder (under a second).
- New dependency in the `gui` extra (and a `record` extra): `sounddevice`
  (PortAudio).

## 0.4.0 (2026-12-18)

- **Time and pass geometry**: the start of the recording is read from the
  file name (ISO 8601 in UTC), the WAV's `bext` chunk, the notes or
  `--start`; times are shown in UTC. With the receiving location and the
  satellite's orbital elements (TLE from a file or from CelesTrak), every
  line gets the satellite's elevation, azimuth and range.
- The application draws the elevation under the line strip and has a *Pass
  geometry* page: sky plot with every decoded line coloured by its quality,
  and the SNR of every line against the elevation. The selected line is
  circled on both plots; clicking a point selects its line. The plots are
  saved with the images (`pass_geometry.png`, also by `analyze` when
  matplotlib is installed) or on their own, as shown, as PNG, SVG or PDF.
- **Reception notes** (`REC.wav.spoletta.json` next to the recording, never
  modifying it) and **station profiles**: *Recording* menu, `spoletta notes`
  and `spoletta station`.
  In the application the start of the recording is picked with a calendar
  and a clock, in UTC or in the computer's local time (converted with that
  day's daylight saving).
- Report and saved images carry the notes, the time and the geometry (PNG
  text chunks, JPEG comment); the location only as a 4-character locator
  unless asked for.
- New options for `decode` and `analyze`: `--start`, `--location`,
  `--station`, `--satellite`, `--tle`, `--download-tle`, `--exact-location`.
- `orbit` extra (`skyfield`); included in the `gui` extra and the installers.
- WAV files with extra chunks (bext, LIST) are read without warnings.

### Faster, less memory

- The application keeps each decoding in the user's cache folder and reopens
  the same recording in a second or two (an 11-minute pass: 1 s instead of
  65 s). It is used only when the file's contents, the version and the
  cleanups are the same; images are kept exactly, so saving from a kept
  decoding writes the same files. Stored as numbers and JSON, without
  pickle. F5 decodes again; *Decoding → Remove kept decodings*; oldest
  removed above 1 GB.

- Decoding a whole pass is many times faster (an 11-minute pass: about 1
  minute instead of 13): the pixels of each line were taken from a running
  sum recomputed over the whole transmission for every line; now it is
  computed once. The decoded images are identical, pixel by pixel.
- Less memory: the WAV file is mapped instead of copied, the spectrogram is
  computed in blocks during decoding and the audio is then released, large
  temporary arrays are freed earlier (peak about 640 MB instead of 720 MB,
  and 250 MB instead of 360 MB kept after decoding, on that pass).

### Fixed

- The mouse wheel no longer zooms the image, which could not easily be put
  back as it was: the image is always shown whole. The spectrogram still
  zooms (Home shows the whole recording).
- A transmission whose signal fades out was cut at the last sync pulse found,
  so the bottom of its image was lost when that pulse fell at the end of an
  analysis window. It is now kept up to one image length past the last pulse
  (never into the next transmission), as when the same audio is decoded on
  its own.

## 0.3.0 (2026-12-17)

- Renamed from robot36 to **Spoletta**.
- Desktop application (`spoletta-gui`, installers for Windows and Linux): open a recording, decoding in the background, timeline with the
  spectrogram, line-quality strip, line detail and images, save the images
  into a folder of your choice.
- Package layout (`spoletta.core`, `cli`, `bench`, `view`, `app`); audio read
  with soundfile (WAV, FLAC, OGG, MP3) without ffmpeg.
- Header: the end of the leader tone is followed through the break, so the
  VIS is read where a longer leader made it unreadable; a header-like tone
  after image lines is ignored instead of misplacing the image.
- Measures: SNR of the picture, longest stretch of good lines, tone offset,
  per-image good lines and SNR; shown next to the image and in the report.
- The application shows one image at a time, with its measures on the right
  and the list of images on the left, and an overview of all the images with
  the full table of measures. The mouse wheel zooms.

- Tests and continuous integration on Windows and Linux.

### Fixed

- Two transmissions a few seconds apart were joined into one, and the second
  image was placed wrongly.

## 0.2.0

- Decode only by default; cleanups opt-in (`--cleanup`), measured and masked.
- Quality report from the reference tones; `bench` command.

## 0.1.0

- First version: `decode`, `combine`, `analyze`.
