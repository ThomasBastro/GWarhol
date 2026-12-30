"""Writes input.wav: two bars of synthetic drums (kick, snare, hi-hat), 4.2 s."""
import os
import numpy as np
from scipy.io import wavfile

RATE, STEP = 22050, 0.25                                               # Hz, s
rng, t = np.random.default_rng(1), np.arange(int(0.3 * RATE)) / RATE
kick = np.sin(2 * np.pi * np.cumsum(50 + 120 * np.exp(-t / 0.03)) / RATE) * np.exp(-t / 0.09)
snare = (0.35 * rng.normal(size=len(t)) + 0.5 * np.sin(2 * np.pi * 190 * t)) * np.exp(-t / 0.05)
hat = 0.15 * np.diff(rng.normal(size=len(t) + 1)) * np.exp(-t / 0.02)

out = np.zeros(int(4.2 * RATE))
for k in range(16):
    for y, on in ((hat, True), (kick, k % 4 == 0 or k == 10), (snare, k % 4 == 2)):
        if on:
            i = int(k * STEP * RATE)
            out[i:i + len(y)] += y[:len(out) - i]
wavfile.write(os.path.join(os.path.dirname(os.path.abspath(__file__)), "input.wav"), RATE, (out / np.abs(out).max() * 0.8 * 32767).astype(np.int16))
