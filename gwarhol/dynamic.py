"""Contours chosen frame by frame (modelled GWarhol video, contours: dynamic) between two methods:
- subject: the DexiNed lines on U^2-Net's subject, then the strongest ones of the scenery up to scenery_px of line in all. The subject
  alone is often a few pixels or nothing; all the lines together hide it.
- silhouette: the borders between dark and light, for title cards and flat black and white images.
Every method is scored against the image itself (scores), never by the search: run.json's score compares the result with the contours that
were asked for, right or wrong. Subtitles are taken out of the lines of both. Subject is the default; silhouette is taken where it is better by MARGIN for long enough (smooth)."""
import json
import os
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from gwarhol.contours import ML_PX, _ml_maps, map_curves, silhouette_curves

METHODS = ("subject", "silhouette")
MARGIN = 0.15            # silhouette's score must exceed subject's by this much
SWITCH = 0.3             # cost of a change of method, in units of score summed over frames
GRID = 128               # px: side of the grid the scores are computed on, whatever the output's
NEAR = 2                 # px of GRID: a line this close to an edge is on it
EDGE = 0.3               # level of an edge, in both edge maps
ALONG = 0.7              # |cos| of the angle between a line and the image's gradient above which the line crosses the edge
TITLE = 0.35             # share of the edges outside the text below which the text is the image (title card)
SHEET = 24               # frames shown in contours.png


def length(c):
    return float(np.hypot(*np.diff(c, axis=0).T).sum())


def subject_curves(edge, sal, n, m):
    """Lines of the subject, all of them, then those of the scenery by decreasing strength, without their parts closer than
    m["separation"] px to the subject's, as long as the total stays within m["scenery_px"]."""
    out = map_curves(edge, sal, n, {**m, "subject_only": True}) if (sal > 0.5).any() else []
    near = cKDTree(np.concatenate([c for c, _ in out])) if out else None
    total = sum(length(c) for c, _ in out)
    for c, closed in map_curves(edge, sal, n, {**m, "subject_only": False}):
        free = np.ones(len(c), bool) if near is None else near.query(c)[0] > m["separation"]
        for p in np.split(np.arange(len(c)), np.flatnonzero(np.diff(free.astype(int))) + 1):
            size = length(c[p])
            if free[p[0]] and size >= m["min_curve"] and total + size <= m["scenery_px"] and len(out) < m["max_curves"]:
                out.append((c[p], closed and len(p) == len(c)))
                total += size
    return out


def text_mask(grey):
    """Lines of text of a (ML_PX, ML_PX) image: at least 5 small bright marks of the same height, on one baseline, close together."""
    top = grey - ndimage.grey_opening(grey, size=(17, 17))
    boxes = [(r.start, r.stop, c.start, c.stop) for r, c in ndimage.find_objects(ndimage.label(top > 0.25, np.ones((3, 3)))[0])]
    b = np.array([x for x in boxes if 5 <= x[1] - x[0] <= 28 and 2 <= x[3] - x[2] <= 60]).reshape(-1, 4)
    mask, used, high = np.zeros(grey.shape, bool), np.zeros(len(b), bool), b[:, 1] - b[:, 0]
    for i in np.argsort(-high):
        if used[i]:
            continue
        row = np.flatnonzero((np.abs(b[:, 1] - b[i, 1]) <= 3) & (high >= 0.6 * high[i]) & (high <= 1.3 * high[i]) & ~used)
        row = row[np.argsort(b[row, 2])]
        for run in np.split(row, np.flatnonzero(b[row[1:], 2] - b[row[:-1], 3] > 1.6 * high[i]) + 1):
            if len(run) >= 5:
                used[run] = True
                mask[max(b[run, 0].min() - 4, 0):b[run, 1].max() + 4, max(b[run, 2].min() - 4, 0):b[run, 3].max() + 4] = True
    return mask


def subtitles(big, edge):
    """Mask of the text laid over the picture big (3, ML_PX, ML_PX), row 0 at the top like edge (DexiNed's map). Empty if the text holds most
    of the edges: a title card, whose text is what to draw."""
    mask, on = text_mask(big.mean(0)), edge * (edge > EDGE)
    return mask if (on * ~mask).sum() > TITLE * on.sum() else np.zeros_like(mask)


def outside(curves, mask, n, m):
    """The parts of the curves (target's frame, n px) that are not in mask (ML_PX, ML_PX), row 0 at the top, nor within 1 px of it."""
    if not mask.any():
        return curves
    f, out = ML_PX / n, []
    mask = ndimage.binary_dilation(mask, iterations=int(np.ceil(f)))
    for c, closed in curves:
        at = np.clip(np.c_[(n - 0.5 - c[:, 0]) * f, (c[:, 1] + 0.5) * f].astype(int), 0, ML_PX - 1)
        free = ~mask[tuple(at.T)]
        for p in np.split(np.arange(len(c)), np.flatnonzero(np.diff(free.astype(int))) + 1):
            if free[p[0]] and (len(p) == len(c) or length(c[p]) >= m["min_curve"]):
                out.append((c[p], closed and len(p) == len(c)))
    return out


def _agreement(curves, weight, on, angle):
    """F-score of the lines and the edges on (weight: how much each edge pixel counts); angle: direction of the image's gradient. A point of a
    line that crosses the edge, instead of following it, is a wrong one."""
    if not curves or not on.any():
        return 0.0
    q, good = [], []
    for c, _ in curves:
        t = np.gradient(ndimage.gaussian_filter1d(c, 1.5, axis=0), axis=0) if len(c) > 2 else np.zeros_like(c)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        i = np.clip(c.round().astype(int), 0, GRID - 1)
        a = angle[tuple(i.T)]
        q.append(i); good.append(np.abs(t[:, 0] * np.sin(a) + t[:, 1] * np.cos(a)) < ALONG)
    q, good = np.concatenate(q), np.concatenate(good)
    if not good.any():
        return 0.0
    free = np.ones(on.shape, bool)
    free[tuple(q[good].T)] = False
    found = (weight * (ndimage.distance_transform_edt(free) <= NEAR)).sum() / weight.sum()
    right = ((ndimage.distance_transform_edt(~on)[tuple(q.T)] <= NEAR) & good).mean()
    return float(2 * found * right / max(found + right, 1e-9))


def scores(big, edge, sal, curves, n, text):
    """Score in [0, 1] of every set of curves (dict; target's frame, n px) on the image big (3, ML_PX, ML_PX), row 0 at the top like edge and
    sal: the lower of its agreements with two edge maps, DexiNed's (the subject counts more, if its mask is a plausible one) and the
    colour contrast once the texture is smoothed out. text: mask of the subtitles, whose edges are
    not to be followed."""
    from skimage.color import rgb2lab
    from skimage.restoration import denoise_tv_chambolle
    f = ML_PX // GRID
    down = lambda x, how: how(x.reshape(GRID, f, GRID, f), axis=(1, 3))[::-1]
    lab = rgb2lab(denoise_tv_chambolle(big.transpose(1, 2, 0), 0.15, channel_axis=2))
    contrast = down(np.sqrt(sum(ndimage.gaussian_gradient_magnitude(lab[..., i], 2.0) ** 2 for i in range(3))), np.max)
    contrast = np.minimum(contrast / max(np.quantile(contrast, 0.995), 1e-9), 1)
    edge, sal, text = down(edge, np.max), down(sal, np.mean), down(text, np.max)
    grey = down(big.mean(0), np.mean)
    gy, gx = (ndimage.gaussian_filter(grey, 1, order=o) for o in ((1, 0), (0, 1)))
    yy, xx, xy = (ndimage.gaussian_filter(v, 1) for v in (gy * gy, gx * gx, gx * gy))
    angle = 0.5 * np.arctan2(2 * xy, xx - yy)
    lines, borders = edge > EDGE, contrast > EDGE
    lines, borders = lines & ~text, borders & ~text
    subject = 0.3 + 0.7 * sal if 0.02 < (sal > 0.5).mean() < 0.9 else 1.0
    scaled = {k: [((c + 0.5) * GRID / n - 0.5, closed) for c, closed in v] for k, v in curves.items()}
    return {k: min(_agreement(v, edge * lines * subject, lines, angle), _agreement(v, contrast * borders, borders, angle)) for k, v in scaled.items()}


def smooth(rows):
    """Scores of every frame ({method: score}) -> the method of every frame: the best sum over the clip of the scores, silhouette's less
    MARGIN, each change of method costing SWITCH."""
    gain = np.array([[r["subject"], r["silhouette"] - MARGIN] for r in rows]).reshape(-1, 2)
    total, back = np.zeros(2), []
    for g in gain:
        stay = total >= total[::-1] - SWITCH                           # on a tie, no change
        back.append(np.where(stay, [0, 1], [1, 0]))
        total = np.where(stay, total, total[::-1] - SWITCH) + g
    k, out = int(total[1] > total[0]), []
    for b in back[::-1]:
        out.append(METHODS[k]); k = int(b[k])
    return out[::-1]


def put(path, x):
    """x as JSON in path, whole or not at all, whenever the run stops."""
    with open(path + ".tmp", "w") as f:
        json.dump(x, f)
    os.replace(path + ".tmp", path)


def plain(curves):
    return [[c.tolist(), bool(closed)] for c, closed in curves]


def _path(work, k):
    return f"{work}/contours_{k + 1:05d}.json"


def measure(cfg, png, work, k):
    """Curves of frame k by every method, and their scores, kept in work."""
    from gwarhol.image import load_target
    inp, n, m = cfg["input"], cfg["transform"]["pixels"], cfg["rearrange"]["modelled"]
    kind, fill, crop = inp["kind"], inp.get("fill", "white"), inp.get("crop")
    edge, sal = _ml_maps(png, kind, fill, crop)
    big = np.nan_to_num(load_target(png, kind, ML_PX, fill, crop)[:, ::-1])               # a uniform frame is not a number
    text = subtitles(big, edge)
    curves = {"subject": subject_curves(np.where(text, 0, edge), sal, n, m), "silhouette": silhouette_curves(png, kind, n, fill, m, crop)}
    curves = {h: outside(c, text, n, m) for h, c in curves.items()}
    put(_path(work, k), {"scores": scores(big, edge, sal, curves, n, text), "curves": {h: plain(v) for h, v in curves.items()}})


def _threads(k):
    import torch
    torch.set_num_threads(k)


def each(cfg, work_on, jobs, what):
    """work_on(*job) for every job, video.searches at a time."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    workers = int(cfg["video"]["searches"])
    if jobs:
        print(f"{what} of {len(jobs)} frames", flush=True)
        work_on(*jobs[0])                                              # alone: it downloads the networks' weights on first use
        with ProcessPoolExecutor(workers, get_context("spawn"), _threads, (max((os.cpu_count() or 2) // workers, 1),)) as pool:
            for j in [pool.submit(work_on, *x) for x in jobs[1:]]:
                j.result()


def choose(cfg, pngs, work):
    """-> for every frame {"contours": its method, "contour_scores"}. The frames already in work are not measured again; all of them are
    known before the choice, so a run that goes on makes the same."""
    each(cfg, measure, [(cfg, pngs[k], work, k) for k in range(len(pngs)) if not os.path.exists(_path(work, k))], "contours")
    rows = [json.load(open(_path(work, k))) for k in range(len(pngs))]
    out = []
    for r, how in zip(rows, smooth([r["scores"] for r in rows])):
        if not r["curves"][how]:                                       # nothing to look for: the other method, if it has lines
            how = next((h for h in METHODS if r["curves"][h]), how)
        out.append({"contours": how, "contour_scores": r["scores"]})
    return out


def curves(work, k, how):
    """The curves of frame k by the method how, as measure left them."""
    return [(np.array(c), closed) for c, closed in json.load(open(_path(work, k)))["curves"][how]]


def sheet(cfg, pngs, work, chosen, path):
    """Quality check before the search: up to SHEET frames of the clip with the lines chosen, their method and both scores."""
    from gwarhol.image import load_target
    from gwarhol.report import plt
    inp, n = cfg["input"], cfg["transform"]["pixels"]
    ks = np.unique(np.linspace(0, len(pngs) - 1, SHEET).round().astype(int))
    rows = -(-len(ks) // 6)
    fig, ax = plt.subplots(rows, 6, figsize=(15, 2.8 * rows), layout="constrained", squeeze=False)
    for a in ax.flat:
        a.axis("off")
    for a, k in zip(ax.flat, ks):
        tgt = np.nan_to_num(load_target(pngs[k], inp["kind"], n, inp.get("fill", "white"), inp.get("crop")))
        a.imshow(0.5 * tgt.transpose(1, 2, 0), origin="lower")
        for c, closed in curves(work, k, chosen[k]["contours"]):
            c = np.concatenate([c, c[:1]]) if closed else c
            a.plot(c[:, 1], c[:, 0], lw=1.2)
        a.set_title(f"{k + 1}: {chosen[k]['contours']}\n" + ", ".join(f"{h} {x:.2f}" for h, x in chosen[k]["contour_scores"].items()), fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)
