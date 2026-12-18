"""Write a synthetic Robot36 recording (test pattern) for smoke tests, with
reception notes (a public ISS element set and a generic location), so that
the packaged application also computes the pass geometry."""
import sys

import numpy as np
from scipy.io import wavfile

from spoletta import bench, notes

ISS = """ISS (ZARYA)
1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9005
2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49815361432490"""

fs = 44100
clean, _ = bench.encode(bench.test_pattern(), fs)
x = np.concatenate([np.zeros(fs, np.float32), clean, np.zeros(fs, np.float32)])
wavfile.write(sys.argv[1], fs, (x / np.max(np.abs(x)) * 32000).astype(np.int16))
notes.save_notes(sys.argv[1], {"satellite": "ISS", "start": "2024-01-01T12:00:00Z",
                               "locator": "JN61fv", "tle": ISS})
