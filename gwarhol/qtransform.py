"""Q-transform colour map (Chatterji et al. 2004, via gwpy): the strain is whitened by an ASD estimated over the whole series read
(WHITEN_FFT s FFTs, half overlap), Q-transformed at fixed Q on a log frequency axis over cfg["frange"], computed on a fine grid of
FINE pixels per output pixel and max-pooled (mean pooling washes out a thin chirp track); colour = sqrt(clip(E / emax, 0, 1)),
the normalised amplitude. Output (pixels, n_cols), row 0 = lowest frequency, columns of DT s."""
import numpy as np

WHITEN_FFT = 8          # s: FFT length of the whitening ASD
DT = 0.25               # s: duration of one output pixel (128 pixels = 32 s)
FINE = (4, 5)           # fine pixels per output pixel (frequency, time)


def colour_map(ts, gps0, gps1, cfg):
    n, cols = cfg["pixels"], round((gps1 - gps0) / DT)
    w = ts.whiten(fftlength=WHITEN_FFT, overlap=WHITEN_FFT / 2)
    q = w.q_transform(outseg=(gps0, gps1), frange=tuple(cfg["frange"]), qrange=(cfg["q"], cfg["q"]), logf=True,
                      fres=n * FINE[0], tres=DT / FINE[1], whiten=False)
    e = np.asarray(q.value).T[:n * FINE[0], :cols * FINE[1]]
    e = e.reshape(n, FINE[0], cols, FINE[1]).max((1, 3))
    return np.sqrt(np.clip(e / cfg["emax"], 0, 1)).astype(np.float32)



def equalise(c):
    """Histogram equalisation per detector (rows of c): every colour replaced by its rank, uniform on (0, 1). Monotone, so the
    rearrangement problem is unchanged; the same colour distribution in every channel (no cast from a detector with a loud glitch)
    and the full range used (with the raw energy scale most noise sits near one grey and the image's colours are lost). An empty
    channel (fewer than three detectors) stays empty."""
    out = c.copy()
    for k, x in enumerate(c):
        if x.max() > x.min():
            out[k] = ((np.argsort(np.argsort(x.ravel(), kind="stable"), kind="stable") + 0.5) / x.size).reshape(x.shape)
    return out
