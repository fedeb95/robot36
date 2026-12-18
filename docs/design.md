# Spoletta: design and roadmap

*Spoletta* is Italian for the shuttle of a loom: it weaves the cloth line
after line, the way an SSTV image is built.

This document describes the program we are building towards, the decisions
already taken, and the order in which we implement them. It is a living
document: update it when a decision changes.

## 1. Purpose

Decode SSTV images from **noisy recordings of weak satellite passes**, where
the signal fades in and out and the header is often damaged or missing.
Combining several receptions of the same image is an optional extra.

Existing decoders (MMSSTV, QSSTV, slowrx, the Robot36 app) are built for
strong, continuous signals and live use. Spoletta's niche is the recording
of a whole pass, analysed afterwards, with results that can be trusted.

## 2. Principles

These hold for every version and every feature.

1. **Decode, don't invent.** By default every pixel comes from the received
   signal. Nothing is repaired, interpolated or smoothed; a line that was not
   received stays black.
2. **Cleanups are opt-in, measured and visible.** Each cleanup is a
   parameter. Its effect is measured on the reference tones of every line
   (noise, edge width), reported next to the values without cleanup, and
   shown in a mask of the pixels it changed.
3. **Estimates are labelled as estimates.** When a position or alignment is
   inferred rather than read from the signal (no header, manual alignment),
   the report says so.
4. **Only images actually received.** Different images are never merged into
   a collage. Receptions are combined only when they are measurably the same
   image.
5. **Inputs are never modified; outputs never overwrite anything.**
6. **Every exported image comes with its report**: the parameters used and
   the quality measures, so a result can be understood and reproduced.
7. **Same program on Windows, macOS and Linux.**

## 3. Users and distribution

| Users | Channel | Notes |
|---|---|---|
| Python users, scripts, servers | PyPI: `pipx install spoletta` | command line; the GUI with the `gui` extra |
| Everyone else | installers on the GitHub Releases page | double click, no Python, no terminal |

Installers, built by GitHub Actions on each release:

- **Windows**: `.exe` installer (and a portable `.zip`).
- **Linux**: AppImage; Flathub later.

**Code signing**: the first releases are **unsigned**. The README explains
how to open the program the first time (Windows SmartScreen: "More info" →
"Run anyway"). Signing is an open decision (section 9).

## 4. Architecture

### 4.1 Package layout

```
spoletta/
  __init__.py      version
  core.py          audio, demodulation, sync, header, lines, placement,
                   grouping, images, metrics, cleanups, saving
  entry.py         the `spoletta` command (record starts without the decoder)
  cli.py           command line (decode, combine, analyze, bench, gui, notes,
                   station, record)
  record.py        the recorder: sound card → ring buffer → WAV, losses,
                   status file; `spoletta record`
  live.py          recording window: starts and watches the recorder,
                   scrolling spectrogram
  bench.py         known-image test bench
  result.py        a decoded pass: lines, images, times and geometry
  orbit.py         start time, orbital elements, pass geometry
  notes.py         reception notes, station profiles, locator
  cache.py         decodings kept between sessions (npz + JSON, no pickle)
  view.py          the pass view (spectrogram, line strip, line detail,
                   images), drawn on a matplotlib Figure
  app.py           desktop application (PySide6): window, menus, dialogs,
                   background decoding
tests/             pytest, synthetic signals only
packaging/         PyInstaller spec, icons, installer scripts
docs/              this document, README screenshots
```

`core.py` will be split further (audio, demod, geometry, image, metrics)
when the staged pipeline of section 4.3 is introduced; until then one module
keeps the code easy to follow.

### 4.2 Dependencies

- Core: `numpy`, `scipy`, `Pillow`, `soundfile` (reads WAV, FLAC, OGG and
  MP3 with no external program; ffmpeg stays as a fallback for other formats).
- GUI extra: `PySide6-Essentials`, `matplotlib`.
- Orbit extra (time and pass geometry): `skyfield` (SGP4 propagation and
  topocentric coordinates, MIT license).
- Recording (in the GUI extra, or the `record` extra): `sounddevice`
  (PortAudio, MIT license). Qt's own audio module is not in
  PySide6-Essentials.
- Later, if the spectrogram needs to be faster with long recordings:
  `pyqtgraph`.

PySide6 (Qt, LGPL) is compatible with the MIT license of Spoletta, also in
the bundled installers.

### 4.3 Decoding pipeline

```
recording ─► transmissions ─► demodulation ─► sync pulses / line period
          ─► segments ─► header & parity ─► lines (Y, C, noise, time)
          ─► placement & grouping ─► images (+ optional cleanups) ─► export
```

Today the whole pipeline runs at once (about 2 minutes for a 7-minute pass).
To change geometry in real time (kept for later, section 8), the stages become cached
objects: demodulation and sync run once; changing a vertical offset, the
line period or a horizontal shift only re-runs the stages after it, in a
fraction of a second.

### 4.4 Data model

- **Pass**: the recording (samples, sample rate, source file).
- **Transmission**: a stretch of the pass with Robot36 activity; offset in the
  pass; demodulated frequency.
- **Segment**: phase-consistent run of lines inside a transmission (a cut in
  the audio starts a new one); line period; parity; placement (`base`) and
  whether it was read from the header or estimated.
- **Line**: luminance, chroma, separator tone, sync-pulse noise, time in the
  pass, reconstructed fraction.
- **Image**: the segments that form it, the planes, the mask, the statistics.

Every line knows where it is in the audio and where it is in the image: the
GUI's two-way linking rests on this.

### 4.5 Application

- The decoding runs in a background thread, with progress and cancel; the
  window never freezes.
- Settings (last folder, cleanups, window layout) are stored with Qt's
  `QSettings` in the standard place of each operating system.
- The command line stays complete and scriptable: every result the GUI
  produces can be produced from the command line.
- Layout: the whole recording (spectrogram and line strip) across the top;
  below it, one image at a time: the list of images on the left (thumbnails
  with good lines and SNR), the image in the middle, its measures and the
  detail of the selected line on the right. The image being worked on is
  chosen from the list, with PgUp/PgDn, or by clicking a line of the
  recording that belongs to another image. An overview page shows all the
  images in a grid with the full table of measures; clicking an image there
  opens it. This scales to any number of images, and the tools of later
  milestones (geometry, post-processing) act on the current image.

## 5. Features

### 5.1 Decided

**Timeline** (exists in the matplotlib prototype)
- Spectrogram of the whole pass with the transmissions found.
- Strip with one mark per decoded line, coloured by measured noise.
- Demodulated frequency of the selected line against the reference tones.
- Decoded images; two-way linking between audio time and image line;
  keyboard navigation.

**Files**
- Open a recording from a dialog (and by drag and drop).
- Save the images found into a folder chosen by the user, with masks and
  report; never overwriting.

**Interactive decoding parameters**
- Geometry, judged by eye with the result updated live: vertical position of
  each segment, line period (slant), horizontal shift, segment boundaries.
- Noise-only stretch picked on the spectrogram for the noise cleanup.
- Cleanups switched on and off, with the measures and the mask always shown
  next to the image.
- Manual combining of two receptions, with the measured similarity shown.

**Post-processing** (all recorded in the report)
- Levels and contrast; colour saturation.
- Mark damaged lines as missing.
- Upscaling (pixel and smooth).

**Time and pass geometry**
- Absolute time of every line: the start of the recording is read from the
  file name (ISO 8601 in UTC, e.g. `UMKA-1_20261215T202807Z.wav`, as written
  by the recording command in the README), from the WAV's Broadcast Wave
  `bext` chunk when present, or typed in by the user; the timeline, the
  measures and the report then show real times in UTC.
- Satellite position for every line, from the satellite's orbital elements
  (TLE) and the station's position: elevation, azimuth and range.
- Correlation of the measures with the geometry:
  - SNR and good/lost lines against elevation and against time, with the
    predicted elevation curve drawn under the line strip;
  - a sky plot (polar azimuth/elevation) of the pass, coloured by the
    quality of each line: obstructions (buildings, trees) and the antenna's
    pattern show up as directions where lines are lost;
  - per transmission and per image: elevation and azimuth range, minimum
    range.
- Receiving location of each recording, needed for the pass geometry as much
  as the time: a Maidenhead locator or latitude/longitude, and altitude. It
  is part of the recording's notes (below), because the same user may
  receive from different places (home, portable); by default it comes from
  the chosen station profile. It stays on the user's computer and is never
  sent anywhere.
- TLE: downloaded from CelesTrak on request (only the satellite name or
  NORAD number is sent), or loaded from a file. For old recordings the TLE
  nearest to the date is needed: CelesTrak serves only current elements, so a
  file from the user (e.g. from Space-Track) is accepted.
- Doppler is not measured: on FM the carrier shift does not reach the audio
  tones.

**Reception notes**
- Notes attached to a recording: satellite, downlink frequency, date and
  start time, receiving location (locator or latitude/longitude, altitude),
  station (radio, antenna, sound card, cable or interface, settings such as
  volume and squelch), callsign, conditions, free text.
- Station profiles: equipment and usual location described once and picked
  from a list, so that results from different set-ups and places can be
  compared.
- Stored in a small text file next to the recording
  (`pass.wav.spoletta.json`): the recording itself is never modified. The
  satellite, start time and location fields feed the pass geometry
  (orbital elements, time base, observer position).
- When shared, the location can be left out or rounded to the 4-character
  locator: images and reports exported for others do not carry the exact
  position unless the user chooses so.
- Copied into the report and into the saved images (PNG text chunks, JPEG
  comment), so an image carries its context when it is shared.

**Live reception** from the sound card during a pass, with the spectrogram
scrolling and images forming line by line.

**Localisation**: English interface, Italian translation.

### 5.2 Excluded

- AI upscaling or any generative "enhancement": it invents detail.
- Collages of different images.

### 5.3 Candidates (not decided)

- Other SSTV modes (PD120 and PD180 used by the ISS, Martin, Scottie).
- Doppler correction from orbital elements.
- Automatic recording of scheduled passes.
- Opening Audacity projects (`.aup3`, an SQLite database) directly: trims in
  Audacity hide audio without deleting it, so the whole original recording
  can be recovered from the project.

## 6. Quality and testing

- **Unit tests** on synthetic signals: header and VIS, line period, parity,
  placement, overwrite protection.
- **Regression test** built on the bench: a known test pattern is encoded,
  noise is added at fixed levels, and the decoded image must stay within a
  PSNR threshold. Any change that degrades decoding on any operating system
  fails the build.
- **Pixel-identity check** when refactoring: the outputs of the previous
  version and the new one are compared pixel by pixel.
- Real recordings are not stored in the repository.

## 7. Release process

1. Versions follow semantic versioning; each release has a changelog entry.
2. A tag `vX.Y.Z` on `main` starts GitHub Actions:
   - tests on Windows and Linux;
   - wheel and source package → PyPI (Trusted Publishing, no stored password);
   - PyInstaller builds on each operating system → installers attached to the
     GitHub Release.
3. Development happens on branches; `main` always holds the last release.

## 8. Roadmap

### Milestone 1: first release (v0.3.0)

Goal: a program anyone can install, that does what the matplotlib prototype
does, and saves the images.

- [x] Package layout of section 4.1; `soundfile` for audio.
- [x] Desktop application (PySide6) embedding the current pass view:
      open a recording, decoding in the background with progress,
      the timeline, the images.
- [x] Save the images found (with masks with cleanups, and `report.txt`) into
      a folder chosen by the user.
- [x] Cleanups selectable before decoding, as on the command line.
- [x] Command line unchanged (`spoletta decode | combine | analyze | bench | gui`).
- [x] One image at a time with its measures; overview of all the images.
- [x] Measures: SNR, longest good stretch, tone offset; per image and per
      transmission.
- [x] Tests and CI on the three operating systems.
- [x] PyPI publishing; installers for Windows and Linux on GitHub Releases.
- [x] README: installation per operating system, first launch of unsigned
      installers, screenshots.

### Milestone 2: time and pass geometry (v0.4.0)

- [x] Start time from the file name, the `bext` chunk or typed in; UTC times
      in the timeline, measures and report (`--start` on the command line).
- [x] Receiving location per recording (from the notes or the station
      profile); TLE from CelesTrak or from a file.
- [x] Elevation, azimuth and range for every line; elevation curve under the
      line strip; SNR against elevation; sky plot coloured by line quality.
- [x] Report: time, elevation and azimuth range of each transmission.
- [x] Reception notes and station profiles (section 5.1); the satellite, start
      time and location in the notes select the orbital elements, the time
      base and the observer position.
- [x] Notes, time and geometry in the saved images (PNG text, JPEG comment);
      the location rounded to the 4-character locator unless asked for.

Implementation notes: `orbit.py` (start time, TLE, geometry, context),
`notes.py` (notes file, station profiles in the user's configuration folder,
locator), `result.py` (the decoded pass with times and geometry, shared by
the command line and the window, no graphics library). The geometry is
computed after decoding and can change (new notes) without decoding again.
Line times use the nominal sample rate: the sound card clock error (around
100 ppm) shifts them by less than 0.1 s over a 10-minute pass.

### Milestone 3: recording from the sound card (v0.5)

Decided on 2026-12-18. Not losing audio comes before everything else in this
milestone: stability and bounded memory.

- [x] The recorder is a process of its own (`spoletta record`, or started by
      the window and left running): nothing in the window (drawing,
      decoding, a crash) can take samples away from it. The window can be
      closed and opened again while it records.
- [x] Sound card → ring buffer allocated once (60 s) → writer thread → WAV.
      Nothing is allocated per block while recording; memory is flat over
      hours (tested on an hour of audio).
- [x] The file is readable at any moment: header sizes and fsync every 2 s;
      the header of an interrupted recording is repaired at the next start.
      A new file past 4 GiB, without a gap.
- [x] UTC time of the first sample (from the sound card's own clock where it
      gives one) in the file name, the `bext` chunk and the notes; whether
      the computer clock is synchronised (NTP) is noted.
- [x] Losses noted **and filled with silence** of the same length, so later
      times stay right: overflows the sound card reports (length from the
      jump of its clock), jumps of its clock without the flag (> 0.5 s), a
      writer that could not keep up (ring full). An overflow of unknown
      length is noted without silence. All in the notes and the status.
- [x] Free space: warning under 1 GiB, clean stop under 200 MiB. A sound card
      that goes silent for 3 s is taken as gone: the file is closed, and a
      new one starts when it comes back.
- [x] Window: device, rate, channels, satellite, station profile, folder,
      optional duration; level, clipping, losses, free space, a scrolling
      spectrogram of the last minute read from the file in bounded slices.
- [x] Tests with a made-up sound card: losses and silence, a stalled writer,
      the card going away, a full disk, `kill -9` of the recorder, a stop
      from another process, flat memory; the installers' smoke test records
      with it too.

Later (decided to wait):

- Starting and stopping by itself from the predicted passes (station profile
  and TLE: a few minutes before the rise, after the set).
- Live preview: images forming line by line, with a decoder working on
  bounded slices; the final decoding stays the normal one on the recorded
  file, so the result is the same as opening it.

### Kept for later: interactive geometry

Decided on 2026-12-18: not implemented while the automatic placement works
on real passes. It corrects misplaced lines; it does not recover signal.

- Staged, cached pipeline (section 4.3).
- Live controls for vertical position, slant, horizontal shift, segment
  boundaries.
- Noise stretch picked on the spectrogram; cleanups toggled live with
  measures and mask.

### Milestone 4: post-processing and combining (v0.6)

- Levels, contrast, saturation, missing lines, upscaling; all in the report.
- Manual combining with the similarity measure.

### Milestone 5: polish (v0.7 → 1.0)

- Italian translation; signing; Flathub; performance work; documentation.

## 9. Open decisions

- **macOS**: supported, but its installer and its CI are switched off for now
  (GitHub's macOS runners kept the builds waiting), so the README does not
  offer a macOS download. On a Mac, Spoletta is installed with pipx. The build
  steps for a `.dmg` stay in the workflow; to bring them back, add
  `macos-latest` to the test and installer matrices, test it, and list the
  download in the README.
- **Code signing**: Apple Developer Program (about 99 USD a year) for macOS;
  a free open-source signing service (e.g. SignPath) or a paid certificate
  for Windows.
- **PyPI account**: the project owner creates it and enables Trusted
  Publishing for the GitHub repository.
- **Icon and logo**: a stylised shuttle crossing coloured scan lines.
