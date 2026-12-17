# Changelog

## 0.3.0 (unreleased)

- Renamed from robot36 to **Spoletta**.
- Desktop application (`spoletta-gui`, installers for Windows, macOS and
  Linux): open a recording, decoding in the background, timeline with the
  spectrogram, line-quality strip, line detail and images, save the images
  into a folder of your choice.
- Package layout (`spoletta.core`, `cli`, `bench`, `view`, `app`); audio read
  with soundfile (WAV, FLAC, OGG, MP3) without ffmpeg.
- Header: the end of the leader tone is followed through the break, so the
  VIS is read where a longer leader made it unreadable; a header-like tone
  after image lines is ignored instead of misplacing the image.
- Measures: SNR of the picture, longest stretch of good lines, tone offset,
  per-image good lines and SNR; shown in a Measures panel and in the report.
- Tests and continuous integration on Windows, macOS and Linux.

## 0.2.0

- Decode only by default; cleanups opt-in (`--cleanup`), measured and masked.
- Quality report from the reference tones; `bench` command.

## 0.1.0

- First version: `decode`, `combine`, `analyze`.
