"""Unmodelled mode, contours: adaptive (the default for photos): what to rebuild, chosen per image.
- curves: U^2-Net's subject is a weight, not a filter (a frame where it finds a 2 % "subject" kept almost nothing); every DexiNed line is
  ranked by edge strength x (SAL_FLOOR + (1 - SAL_FLOOR) x subject) x a texture penalty (dense edges: grass, fur), then kept up to a
  budget of BUDGET px of contour, so that every image gets about the same amount of structure.
- pieces: cut at the corners; straight runs in LONG px pieces (long tracks, seen at high Q), the rest in SHORT px pieces."""
import numpy as np
from scipy import ndimage
from gwarhol.contours import ML_PX, _ml_maps, _separate, trace
from gwarhol.modelled import cut as cut_fixed

SAL_FLOOR = 0.3          # weight of a line outside the subject
BUDGET = 1500.0          # px of contour kept per image (128 px side), at most
POWER_FLOOR = 0.1        # lines weaker than this share of the strongest one are left out
MIN_LINE = 8.0           # px: shorter lines are left out (texture)
MAX_LINES = 400
TEXTURE_PX, TEXTURE_DENSITY, TEXTURE_PENALTY = 8, 0.25, 0.3   # window (output px), share of edge pixels above which, and the factor
LONG, SHORT = 16, 6      # px of arc per piece on straight runs and elsewhere
CORNER = 0.5             # rad of turn over SHORT px that marks a corner


def curves(path, kind, n, fill, s, crop=None):
    """The image's lines, in the target's frame, chosen as the module says: [(points (k, 2) (row from the bottom, col), closed)]."""
    edge, sal = _ml_maps(path, kind, fill, crop)
    f = ML_PX / n
    lines = trace(edge, s["edge_level"])
    if not lines:
        return []
    w = int(TEXTURE_PX * f)
    dense = ndimage.uniform_filter((edge > s["edge_level"]).astype(float), w)
    power = []
    for c, _ in lines:
        i = tuple(c.astype(int).T)
        tex = np.where(dense[i].mean() > TEXTURE_DENSITY, TEXTURE_PENALTY, 1.0)
        power.append(edge[i].sum() * (SAL_FLOOR + (1 - SAL_FLOOR) * sal[i].mean()) * tex)
    strong = [j for j, p in enumerate(power) if p >= POWER_FLOOR * max(power)]
    kept = _separate([(np.c_[n - (lines[j][0][:, 0] + 0.5) / f - 0.5, (lines[j][0][:, 1] + 0.5) / f - 0.5], lines[j][1]) for j in strong],
                     [power[j] for j in strong], dict(s, max_curves=MAX_LINES, min_curve=MIN_LINE))
    out, total = [], 0.0
    for c, closed in kept:                                            # strongest first, up to the budget
        length = np.hypot(*np.diff(c, axis=0).T).sum()
        if total + length > BUDGET and out:
            break
        out.append((c, closed)); total += length
    return out


def split(c):
    """A curve -> its runs between corners, each with its piece length: [(points, piece_px)]."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    p = np.c_[np.interp(np.arange(0, s[-1] + 1e-9), s, c[:, 0]), np.interp(np.arange(0, s[-1] + 1e-9), s, c[:, 1])]
    if len(p) < 2 * SHORT:
        return [(p, SHORT)]
    th = np.unwrap(np.arctan2(*np.diff(ndimage.gaussian_filter1d(p, 1.0, axis=0), axis=0).T))
    turn = np.abs(th[SHORT:] - th[:-SHORT])
    corner = np.flatnonzero(turn > CORNER) + SHORT // 2
    cuts = [0] + [int(i) for i in corner if i > 0] + [len(p) - 1]
    runs, start = [], 0
    for i in cuts[1:]:
        if i - start >= SHORT or i == len(p) - 1:
            runs.append(p[start:i + 1]); start = i
    return [(r, LONG if len(r) > LONG else SHORT) for r in runs]      # no corner inside a run: a long one is straight enough


def cut(curves_, m, n, frange):
    """gwarhol.modelled.cut for adaptive contours: the runs of every curve cut with their own piece length."""
    out = []
    for c, closed in curves_:
        for run, px in split(c):
            if len(run) >= 3:
                out += [p for p in cut_fixed([(run, False)], dict(m, piece_px=px), n, frange) if len(p[0])]
    return out

