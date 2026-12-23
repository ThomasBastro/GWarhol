"""The GWarhol approximant: waveforms whose spectrogram track is a piece of the image's contours.

Nodes: a contour cut into overlapping pieces, each resampled to the same number of points (t in s from the piece's centroid, ln f).
Along one contour the pieces are numbered by lam; between two of them the points are interpolated by a cubic spline in lam, which
goes exactly through the nodes. Two more parameters deform a piece: dlnf (shift in ln f) and stretch (of the time axis).

A track becomes a waveform as a chain of Gaussian wave packets (width sigma_t = q / (4 pi f), as a Q-transform tile; q fixed, or
adapted to the piece, see tile_q), the phase
advancing by 2 pi f dt along the track. This holds for any shape: flat (a tone), vertical (a click), turning back, closed. The
packet amplitudes are iterated so that the track is evenly bright. The waveform is built in the whitened domain, then multiplied by
the detector's ASD, so that it is the whitened data that show the contour."""
import numpy as np
from scipy.interpolate import CubicSpline

NAME = "GWarhol"
ENV = "GWARHOL_NODES"   # environment variable: npz with the nodes, q (0: adapted) and the detector's ASD (written by modelled.search)
FS = 2048               # Hz
EVEN_ITER = 8           # iterations that even out the brightness along the track


def track(nodes, lam, dlnf=0.0, stretch=1.0):
    """nodes (k, m, 2) of one contour -> track (m, 2) (t from the centroid, f in Hz) at lam in [0, k - 1]."""
    i = int(round(lam))
    p = nodes[i] if abs(lam - i) < 1e-6 or len(nodes) == 1 else CubicSpline(np.arange(len(nodes)), nodes)(lam)
    return np.c_[p[:, 0] * stretch, np.exp(p[:, 1] + dlnf)]


def tile_q(f, tr, dt, rows, stretch_max):
    """Q at the frequencies f for the track tr (dt: s per column, rows: rows per unit of ln f). A tile of sigma_t = q / 4 pi f and sigma_f =
    f / q covers sigma_col x sigma_row = rows / (4 pi f dt) pixels^2 whatever q: q only sets its shape. It is made round in the image, then
    drawn out along the piece (at most stretch_max times each way): a flat piece at a low q is a tone cut into dozens of tiles,
    its SNR spread too thin to be seen."""
    x, y = np.ptp(tr[:, 0]) / dt, np.ptp(np.log(tr[:, 1])) * rows
    e = np.clip(np.sqrt((x + 1) / (y + 1)), 1 / stretch_max, stretch_max)
    return e * np.sqrt(4 * np.pi * np.asarray(f) * dt * rows)


def whitened(tr, q, fs=FS):
    """Unit-norm whitened waveform of a track -> (samples, time of the first sample from the centroid)."""
    t, f = tr[:, 0], tr[:, 1]
    sig = q / (4 * np.pi * f)
    a, b = np.floor((t - 4 * sig).min() * fs), np.ceil((t + 4 * sig).max() * fs)
    x = np.arange(a, b + 1) / fs
    phase = 2 * np.pi * np.r_[0, np.cumsum(np.diff(t) * (f[1:] + f[:-1]) / 2)]
    d = x[None] - t[:, None]
    g = np.exp(-d ** 2 / (4 * sig[:, None] ** 2) + 1j * (2 * np.pi * f[:, None] * d + phase[:, None]))
    g /= np.sqrt((np.abs(g) ** 2).sum(1, keepdims=True))
    w = np.ones(len(t))
    for _ in range(EVEN_ITER):                                        # brightness seen by each packet -> the same everywhere
        c = np.abs(g.conj() @ (w @ g))
        w = w * np.sqrt(c.mean() / np.maximum(c, 0.1 * c.mean()))
    h = (w @ g).real
    return h / np.sqrt((h ** 2).sum()), a / fs


_cache = {}


def _load():
    import os
    p = os.environ[ENV]
    if p not in _cache:
        with np.load(p) as z:
            _cache[p] = {k: z[k] for k in z.files}
    return _cache[p]


def _q_of(tr, z):
    q = float(z["q"])
    return q if q > 0 else tile_q(tr[:, 1], tr, float(z["dt"]), float(z["rows"]), float(z["stretch_max"]))


def _track_of(k):
    z = _load()
    return track(z[f"nodes{int(round(float(k['curve'])))}"], float(k["lam"]), float(k["dlnf"]), float(k["stretch"]))


def fd(**k):
    """PyCBC frequency-domain waveform; t = 0 is the centroid of the track. Only the shape matters to the SNR."""
    from pycbc.types import FrequencySeries
    z, df = _load(), k["delta_f"]
    n = int(round(FS / df))
    tr = _track_of(k)
    x, t0 = whitened(tr, _q_of(tr, z))
    y = np.zeros(n)
    y[(np.arange(len(x)) + int(round(t0 * FS))) % n] = x
    fr = np.arange(n // 2 + 1) * df
    h = np.fft.rfft(y) * np.interp(fr, z["asd_f"], z["asd"])
    h[(fr < k["f_lower"]) | (fr > 0.45 * FS)] = 0
    h = FrequencySeries((h / np.abs(h).max()).astype(np.complex128), delta_f=df, epoch=0)
    return h, h * 1j


def length(**k):
    tr = _track_of(k)
    return float(np.ptp(tr[:, 0]) + 2 * np.max(_q_of(tr, _load()) / (np.pi * tr[:, 1])))


def register():
    from pycbc.waveform.plugin import add_custom_waveform, add_length_estimator
    add_custom_waveform(NAME, fd, "frequency", force=True)
    add_length_estimator(NAME, length)


if __name__ == "__main__":                                            # pycbc_inspiral that knows the approximant, same arguments
    import runpy
    import os
    import sys
    from gwarhol import approximant
    approximant.register()
    exe = os.path.join(os.path.dirname(sys.executable), "pycbc_inspiral")
    sys.argv[0] = exe
    runpy.run_path(exe, run_name="__main__")
