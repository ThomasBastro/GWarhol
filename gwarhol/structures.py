"""Structures of a Q-transform window that move as rigid blocks (structures mode, spec 2026-12-22-gwarhol-structures-design.md).
Chirp: the compact-binary track f = A tau^(-3/8), tau = t_c - t (leading-order inspiral; A = 134 Hz s^3/8 (1.21 Msun / Mc)^(5/8)),
the (t_c, A) maximising the mean colour along it; kept if its significance z exceeds chirp_z (a matched filter: the ridge filters below
break the faint chirp into pieces). Blobs (glitches): Sato ridge filter (Sato et al. 1998, scikit-image) with a hysteresis threshold
at median + ridge_low / ridge_high MAD of the filter output, connected components of at least `min_pixels`, outside the chirp. Placement: per structure, the rotation, scale (>= 1: a
permutation cannot shrink a structure) and translation minimising the mean squared colour difference with the target, by FFT
cross-correlation (one transform for all channels)."""
import numpy as np
from scipy import ndimage
from skimage.filters import apply_hysteresis_threshold, sato
from scipy.signal import correlate
from gwarhol.qtransform import DT

TAU_MIN = 0.05          # s: track stops this close to t_c
TC_GRID = (0, 4, DT)    # s: t_c from the window start to 4 s after its end, step one column
A_GRID = (30, 600, 120) # Hz s^3/8: log grid of A
SUB = 8                 # time samples per column along a track (steep end near t_c)
HALF_WIDTH = 1          # rows on each side of the track included in the chirp structure
RIDGE_SIGMAS = (1, 2)   # px: Sato filter scales (glitch widths of 2-4 px)
MAD_GAUSS = 1.4826      # MAD -> standard deviation for Gaussian noise
OVERLAP = 1e3           # cost per pixel overlapping an already placed structure


def track(tc, a, n, frange):
    """Unique (rows, cols) of the track f = a (tc - t)^(-3/8) on the log frequency axis of n rows over frange."""
    t = (np.arange(n * SUB) + 0.5) * DT / SUB
    tau = tc - t
    ok = tau > TAU_MIN
    f = a * tau[ok] ** (-3 / 8)
    inside = (f >= frange[0]) & (f <= frange[1])
    rows = np.round((n - 1) * np.log(f[inside] / frange[0]) / np.log(frange[1] / frange[0])).astype(int)
    cols = (np.flatnonzero(ok)[inside] // SUB)
    rc = np.unique(np.stack([rows, cols], 1), axis=0)
    return rc[:, 0], rc[:, 1]


def chirp_track(src, frange):
    n = src.shape[1]
    m = src.max(0)
    mu, sd = m.mean(), m.std()
    best = (-np.inf,)
    for tc in np.arange(TC_GRID[2], n * DT + TC_GRID[1], TC_GRID[2]):
        for a in np.geomspace(*A_GRID):
            rows, cols = track(tc, a, n, frange)
            uc, ci = np.unique(cols, return_inverse=True)
            if len(uc) >= 20:                                        # columns weighted equally: a short vertical glitch is no chirp
                col_mean = np.bincount(ci, m[rows, cols]) / np.bincount(ci)
                z = (col_mean.mean() - mu) / sd * np.sqrt(len(uc))
                if z > best[0]:
                    best = (z, tc, a, rows, cols)
    return best


def find_structures(src, cfg_s, frange):
    """labels (n, n): 0 noise, 1 chirp (if found), 2... blobs; info: one dict per structure."""
    n = src.shape[1]
    labels, info = np.zeros((n, n), int), []
    z, tc, a, rows, cols = chirp_track(src, frange)
    if z > cfg_s["chirp_z"]:
        for dr in range(-HALF_WIDTH, HALF_WIDTH + 1):
            ok = (rows + dr >= 0) & (rows + dr < n)
            labels[rows[ok] + dr, cols[ok]] = 1
        info.append({"label": 1, "kind": "chirp", "t_c_s": round(float(tc), 2), "A_Hz_s38": round(float(a), 1), "z": round(float(z), 1),
                     "pixels": int((labels == 1).sum())})
    r = sato(src.max(0), sigmas=RIDGE_SIGMAS, black_ridges=False)
    med = np.median(r)
    mad = MAD_GAUSS * np.median(np.abs(r - med))
    ridge = apply_hysteresis_threshold(r, med + cfg_s["ridge_low"] * mad, med + cfg_s["ridge_high"] * mad)
    blob, k = ndimage.label(ridge & (labels == 0))
    sizes = np.bincount(blob.ravel())
    for c in np.argsort(sizes[1:])[::-1] + 1:
        if sizes[c] >= cfg_s["min_pixels"]:
            lab = labels.max() + 1 if labels.max() >= 1 else 2
            labels[blob == c] = lab
            info.append({"label": int(lab), "kind": "blob", "pixels": int(sizes[c])})
    return labels, info


def place(src, tgt, labels, cfg_s):
    """anchors (n^2, 2): where every source pixel should go (structure pixels: their transformed position, noise: in place);
    transforms: one dict per structure, largest first."""
    n = src.shape[1]
    anchors = np.stack(np.divmod(np.arange(n * n), n), 1).astype(float)
    occupied, transforms = np.zeros((n, n)), []
    t2 = (tgt ** 2).sum(0)
    for k in sorted(set(labels.ravel()) - {0}, key=lambda k: -(labels == k).sum()):
        idx = np.flatnonzero(labels.ravel() == k)
        p = anchors[idx].copy()
        cen = p.mean(0)
        v = src.reshape(len(src), -1)[:, idx]
        best = (np.inf,)
        for ang in range(0, 360, cfg_s["angle_step"]):
            th = np.deg2rad(ang)
            rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            for s in cfg_s["scales"]:
                c = s * (p - cen) @ rot.T
                lo = np.floor(c.min(0))
                cell = np.round(c - lo).astype(int)
                h, w = cell.max(0) + 1
                if h > n or w > n:
                    continue
                mask = np.zeros((h, w)); np.add.at(mask, (cell[:, 0], cell[:, 1]), 1)
                stamp = np.zeros((len(src), h, w))
                for ch in range(len(src)):
                    np.add.at(stamp[ch], (cell[:, 0], cell[:, 1]), v[ch])
                stamp = np.divide(stamp, mask, out=np.zeros_like(stamp), where=mask > 0)
                m1 = (mask > 0).astype(float)
                e = correlate(t2, m1, mode="valid", method="fft") - 2 * sum(correlate(tgt[ch], stamp[ch], mode="valid", method="fft")
                                                                            for ch in range(len(src)))
                e = e / m1.sum() + OVERLAP * correlate(occupied, m1, mode="valid", method="fft")
                i, j = np.unravel_index(np.argmin(e), e.shape)
                if e[i, j] < best[0]:
                    best = (e[i, j], ang, s, c - lo + (i, j), m1, (i, j))
        _, ang, s, a, m1, (i, j) = best
        anchors[idx] = a
        occupied[i:i + m1.shape[0], j:j + m1.shape[1]] += ndimage.binary_dilation(m1 > 0)
        transforms.append({"label": int(k), "angle_deg": int(ang), "scale": float(s), "centre_px": [round(float(x), 2) for x in cen],
                           "shift_px": [round(float(x), 2) for x in a.mean(0) - cen]})
    return anchors, transforms
