"""Write a synthetic Robot36 recording (test pattern) for smoke tests."""
import sys

import numpy as np
from scipy.io import wavfile

from spoletta import bench

fs = 44100
clean, _ = bench.encode(bench.test_pattern(), fs)
x = np.concatenate([np.zeros(fs, np.float32), clean, np.zeros(fs, np.float32)])
wavfile.write(sys.argv[1], fs, (x / np.max(np.abs(x)) * 32000).astype(np.int16))
