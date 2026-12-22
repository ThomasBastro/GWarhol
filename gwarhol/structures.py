"""Structures of a Q-transform window that move as rigid blocks (structures mode, spec 2026-12-22-gwarhol-structures-design.md).
Chirp: the compact-binary track f = A tau^(-3/8), tau = t_c - t (leading-order inspiral; A = 134 Hz s^3/8 (1.21 Msun / Mc)^(5/8)),
the (t_c, A) maximising the mean colour along it; kept if its significance z exceeds chirp_z (a matched filter: the ridge filters below
break the faint chirp into pieces). Blobs (glitches): Sato ridge filter (Sato et al. 1998, scikit-image) with a hysteresis threshold
at median + ridge_low / ridge_high MAD of the filter output, connected components of at least `min_pixels`, outside the chirp. Placement: per structure, the rotation, scale (>= 1: a
permutation cannot shrink a structure) and translation minimising the mean squared colour difference with the target, by FFT
cross-correlation (one transform for all channels). Deformed (the `deform` largest structures): bent along the target's main contour
(longest iso-line of its luminance, skimage find_contours): each pixel keeps its arc length along the structure's centre line (longest
path through its skeleton) and its signed distance to it, so the structure bends without stretching or breaking; start point and
direction along the contour chosen by the same colour cost."""
import itertools
import numpy as np
from scipy import ndimage
from skimage.filters import apply_hysteresis_threshold, sato
from scipy.signal import correlate
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from gwarhol.contours import _longest_path, iso_curves
from gwarhol.qtransform import DT

TAU_MIN = 0.05          # s: track stops this close to t_c
TC_GRID = (0, 4, DT)    # s: t_c from the window start to 4 s after its end, step one column
A_GRID = (30, 600, 120) # Hz s^3/8: log grid of A
SUB = 8                 # time samples per column along a track (steep end near t_c)
HALF_WIDTH = 1          # rows on each side of the track included in the chirp structure
RIDGE_SIGMAS = (1, 2)   # px: Sato filter scales (glitch widths of 2-4 px)
MAD_GAUSS = 1.4826      # MAD -> standard deviation for Gaussian noise
OVERLAP = 1e3           # cost per pixel overlapping an already placed structure
CONTOUR_STEP = 0.5      # px: resampling of the centre line and of the main contour
CURVE_SMOOTH = 2        # px: Gaussian smoothing of the curves along their length
START_STEP = 2          # px: start points tried along the contour
MIN_SQUEEZE = 0.5       # a structure may be squeezed along a curve down to this share of its length (and widened)
OFFSET_MAX = 3          # px: shifts across the contour tried (to sit on its bright or dark side)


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


def chirp_track(src, frange, taken=None):
    """Best inspiral track; pixels in taken (chirps already found) count as mean noise, so the next search finds another track."""
    n = src.shape[1]
    m = src.max(0)
    if taken is not None:
        m = np.where(taken, m[~taken].mean(), m)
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
    """labels (n, n): 0 noise, 1..k chirps (up to cfg_s["chirps"], loudest first), then blobs; info: one dict per structure."""
    n = src.shape[1]
    labels, info = np.zeros((n, n), int), []
    for lab in range(1, cfg_s["chirps"] + 1):                          # several CBC tracks: one search per chirp
        z, tc, a, rows, cols = chirp_track(src, frange, labels > 0)
        if z <= cfg_s["chirp_z"]:
            break
        for dr in range(-HALF_WIDTH, HALF_WIDTH + 1):
            ok = (rows + dr >= 0) & (rows + dr < n) & (labels[np.clip(rows + dr, 0, n - 1), cols] == 0)
            labels[rows[ok] + dr, cols[ok]] = lab
        info.append({"label": lab, "kind": "chirp", "t_c_s": round(float(tc), 2), "A_Hz_s38": round(float(a), 1), "z": round(float(z), 1),
                     "pixels": int((labels == lab).sum())})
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


def _curve(pts, closed=False):
    """Resample a polyline at CONTOUR_STEP, smoothed over CURVE_SMOOTH (pixel staircases make noisy normals): points (m, 2), unit
    normals (m, 2), arc length of each point."""
    cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    a = np.arange(0, cum[-1], CONTOUR_STEP)
    c = np.stack([np.interp(a, cum, pts[:, 0]), np.interp(a, cum, pts[:, 1])], 1)
    c = ndimage.gaussian_filter1d(c, CURVE_SMOOTH / CONTOUR_STEP, axis=0, mode="wrap" if closed else "nearest")
    tan = np.gradient(c, axis=0)
    tan /= np.maximum(np.hypot(*tan.T), 1e-9)[:, None]
    return c, np.stack([-tan[:, 1], tan[:, 0]], 1), a


def _deform(p, v, tgt, occupied, curves):
    """Anchors bending the structure (pixels p (k, 2), colours v (3, k)) along the best of the curves (contours.py); curve index,
    start along it, direction, offset across it."""
    n = tgt.shape[1]
    mask = np.zeros((n, n), bool)
    mask[p[:, 0].astype(int), p[:, 1].astype(int)] = True
    line, normal, arc = _curve(_longest_path(np.argwhere(skeletonize(mask))))
    i = cKDTree(line).query(p)[1]
    s_p = arc[i] + ((p - line[i]) * normal[i][:, ::-1] * (1, -1)).sum(1)   # arc length along the centre line (tangent part
    s_p -= s_p.min()                                                  # included: pixels past the skeleton's ends keep their order)
    d_p = ((p - line[i]) * normal[i]).sum(1)                          # its signed distance to the centre line
    best = (np.inf,)
    for ci, (cont, closed) in enumerate(curves):
        best = min(best, _along(cont, closed, ci, s_p, d_p, v, tgt, occupied), key=lambda b: b[0])
    return best[1:]


def _along(cont, closed, ci, s_p, d_p, v, tgt, occupied):
    """Best placement of the structure (arc lengths s_p, signed distances d_p, colours v) along one curve."""
    n = tgt.shape[1]
    c, nrm, ca = _curve(cont, closed)
    length = ca[-1] + CONTOUR_STEP
    best = (np.inf,)
    squeeze = min(1.0, (length if closed else ca[-1]) / max(s_p.max(), 1e-9))   # longer than the curve: squeezed along it, wider
    if squeeze < MIN_SQUEEZE:
        return best
    s_p, d_p = s_p * squeeze, d_p / squeeze
    for s0, direction, off in itertools.product(np.arange(0, length, START_STEP), (1, -1), range(-OFFSET_MAX, OFFSET_MAX + 1)):
        a = s0 + direction * s_p
        if closed:
            a = a % length
        elif a.min() < 0 or a.max() > ca[-1]:
            continue
        j = np.minimum(np.round(a / CONTOUR_STEP).astype(int), len(c) - 1)
        anchors = c[j] + (direction * d_p + off)[:, None] * nrm[j]
        q = np.clip(np.round(anchors).astype(int), 0, n - 1)
        e = ((tgt[:, q[:, 0], q[:, 1]] - v) ** 2).sum(0).mean() + OVERLAP * occupied[q[:, 0], q[:, 1]].mean()
        if e < best[0]:
            best = (e, anchors, ci, float(s0), direction, off)
    return best


def place(src, tgt, labels, cfg_s, curves=None):
    """anchors (n^2, 2): where every source pixel should go (structure pixels: their transformed position, noise: in place);
    transforms: one dict per structure, largest first. curves: where deformed structures may go (contours.py; default the target's
    iso-line)."""
    curves = iso_curves(tgt) if curves is None else curves
    n = src.shape[1]
    anchors = np.stack(np.divmod(np.arange(n * n), n), 1).astype(float)
    occupied, transforms = np.zeros((n, n)), []
    t2 = (tgt ** 2).sum(0)
    for rank, k in enumerate(sorted(set(labels.ravel()) - {0}, key=lambda k: -(labels == k).sum())):
        idx = np.flatnonzero(labels.ravel() == k)
        p = anchors[idx].copy()
        cen = p.mean(0)
        v = src.reshape(len(src), -1)[:, idx]
        bent = _deform(p, v, tgt, occupied, curves) if rank < cfg_s["deform"] else ()
        if bent:                                                       # () when no curve is long enough: rigid instead
            a, ci, s0, direction, off = bent
            anchors[idx] = a
            q = np.clip(np.round(a).astype(int), 0, n - 1)
            hit = np.zeros((n, n), bool); hit[q[:, 0], q[:, 1]] = True
            occupied += ndimage.binary_dilation(hit)
            transforms.append({"label": int(k), "move": "deformed", "curve": ci, "contour_start_px": s0, "direction": direction,
                               "offset_px": off})
            continue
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
        transforms.append({"label": int(k), "move": "rigid", "angle_deg": int(ang), "scale": float(s), "centre_px": [round(float(x), 2) for x in cen],
                           "shift_px": [round(float(x), 2) for x in a.mean(0) - cen]})
    return anchors, transforms
