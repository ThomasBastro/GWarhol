"""Writes input.wav: the first bars of the Ode to Joy (Beethoven, public domain) on a synthetic plucked instrument."""
import os
import numpy as np
from scipy.io import wavfile

RATE, BEAT = 22050, 0.4                                                # Hz, s
NOTES = [(64, 1), (64, 1), (65, 1), (67, 1), (67, 1), (65, 1), (64, 1), (62, 1), (60, 1), (60, 1), (62, 1), (64, 1), (64, 1.5), (62, 0.5), (62, 2)]   # MIDI, beats

out, at = np.zeros(int((sum(b for _, b in NOTES) * BEAT + 0.5) * RATE)), 0.0
for midi, beats in NOTES:
    t = np.arange(int((beats * BEAT + 0.05) * RATE)) / RATE
    f = 440 * 2 ** ((midi - 69) / 12)
    y = sum(np.sin(2 * np.pi * k * f * t) * np.exp(-1.2 * k * t) / k ** 1.3 for k in range(1, 7))
    y *= np.minimum(t / 0.01, 1) * np.minimum((t[-1] - t) / 0.05, 1)
    i = int(at * RATE)
    out[i:i + len(y)] += y
    at += beats * BEAT
wavfile.write(os.path.join(os.path.dirname(os.path.abspath(__file__)), "input.wav"), RATE, (out / np.abs(out).max() * 0.8 * 32767).astype(np.int16))
