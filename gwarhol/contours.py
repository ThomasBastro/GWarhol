"""Curves of the input image along which the largest structures are bent (structures mode). Each curve: (points (m, 2) float in the
target's frame, row 0 at the bottom; closed). Drawings: the longest iso-line of the target's luminance. ML (photos by default): the
subject's outline from U^2-Net salient-object segmentation (Qin et al. 2020; the u2net.onnx weights published with rembg, run with
onnxruntime; class-agnostic, unlike DeepLabV3 which found nothing on a flat silhouette or a line drawing), stretches on the image border
removed; then the lines of the DexiNed edge map (Soria et al. 2020, kornia, BIPED weights), skeletonised and chained into curves
(longest path, removed, repeated)."""
import hashlib
import os
import urllib.request
from functools import lru_cache
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree
from skimage.measure import find_contours
from skimage.morphology import skeletonize
from gwarhol.image import _square, load_target, open_image

ML_PX = 512             # px: side of the image given to the networks (128 x 128 is too coarse for them)
EDGE_LEVEL = 0.3        # DexiNed edge probability above which a pixel is an edge
MIN_CURVE = 15          # px: shortest curve kept
MAX_CURVES = 8          # curves taken from the edge map
MIN_CONTRAST = 0.1      # silhouettes: an image whose grey levels span less than this is uniform (compression noise), without lines
GAP = 2                 # px: band removed around a chained curve (and around the outline) before the next one
BGR_MEAN = (103.939, 116.779, 123.68)     # DexiNed input: BGR in [0, 255] minus this mean (its training preprocessing)
RGB_MEAN, RGB_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # ImageNet normalisation of U^2-Net
U2NET_PX = 320          # px: U^2-Net input side
U2NET_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"
U2NET_MD5 = "60024c5c889badc19c04ad937298a77b"    # trust boundary: the downloaded weights must match
U2NET_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "models", "u2net.onnx")


def _longest_path(pts):
    """Order the 8-connected pixels pts (k, 2) along the longest shortest path between two of them (two sweeps)."""
    pairs = cKDTree(pts).query_pairs(1.5, output_type="ndarray")
    w = np.hypot(*(pts[pairs[:, 0]] - pts[pairs[:, 1]]).T)
    g = coo_matrix((w, (pairs[:, 0], pairs[:, 1])), shape=(len(pts), len(pts))).tocsr()
    far = lambda d: int(np.argmax(np.where(np.isfinite(d), d, -1)))
    a = far(shortest_path(g, directed=False, indices=0))
    d, pred = shortest_path(g, directed=False, indices=a, return_predecessors=True)
    path = [far(d)]
    while path[-1] != a:
        path.append(pred[path[-1]])
    return pts[path[::-1]].astype(float)


def iso_curves(tgt):
    """Drawings: the longest iso-line of the luminance at mid-range."""
    lum = tgt.mean(0)
    c = max(find_contours(lum, 0.5 * (lum.min() + lum.max())), key=len)
    return [(c, bool(np.hypot(*(c[0] - c[-1])) < 1.5))]


def _outline(fg):
    """Subject outline: closed contour of the mask padded by one pixel; if it runs along the image border, every stretch inside the
    image of at least MIN_CURVE points, as open curves."""
    n = fg.shape[0]
    c = max(find_contours(np.pad(fg.astype(float), 1), 0.5), key=len) - 1
    inside = (c.min(1) > 0.5) & (c.max(1) < n - 1.5)
    if inside.all():
        return [(c, True)]
    if inside[0] and inside[-1]:                                       # the closed contour starts inside: join its two ends
        k = np.argmin(inside)
        c, inside = np.roll(c, -k, 0), np.roll(inside, -k)
    pieces = np.split(np.arange(len(c)), np.flatnonzero(np.diff(inside.astype(int))) + 1)
    return [(c[p], False) for p in pieces if inside[p[0]] and len(p) >= MIN_CURVE]


@lru_cache(1)
def _dexined(dev):
    from kornia.models.dexined import DexiNed
    return DexiNed(pretrained=True).eval().to(dev)


@lru_cache(1)
def _u2net_session():
    import onnxruntime
    return onnxruntime.InferenceSession(U2NET_PATH, providers=["CPUExecutionProvider"])


def _u2net(big):
    """Salient-object probability (U2NET_PX, U2NET_PX) of an image (3, h, w) in [0, 1], row 0 at the top."""
    from PIL import Image
    if not os.path.exists(U2NET_PATH):
        os.makedirs(os.path.dirname(U2NET_PATH), exist_ok=True)
        urllib.request.urlretrieve(U2NET_URL, U2NET_PATH + ".part")
        if hashlib.md5(open(U2NET_PATH + ".part", "rb").read()).hexdigest() != U2NET_MD5:
            os.remove(U2NET_PATH + ".part")
            raise ValueError(f"{U2NET_URL}: checksum mismatch, weights not used")
        os.replace(U2NET_PATH + ".part", U2NET_PATH)
    x = np.stack([np.asarray(Image.fromarray((ch * 255).astype(np.uint8)).resize((U2NET_PX, U2NET_PX), Image.BILINEAR)) / 255
                  for ch in big])
    x = ((x - np.array(RGB_MEAN)[:, None, None]) / np.array(RGB_STD)[:, None, None])[None].astype(np.float32)
    sess = _u2net_session()
    p = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    return (p - p.min()) / max(p.max() - p.min(), 1e-9)


def _close_loop(c, pts):
    """A longest path on a closed loop is only half of it: if the other pixels of the loop (pts minus the path) join its two ends,
    append them -> (curve, closed)."""
    on = {tuple(x) for x in c.astype(int)}
    other = np.array([x for x in pts if tuple(x) not in on] + [c[-1].astype(int), c[0].astype(int)])
    pairs = cKDTree(other).query_pairs(1.5, output_type="ndarray")
    if len(pairs) == 0:
        return c, False
    g = coo_matrix((np.hypot(*(other[pairs[:, 0]] - other[pairs[:, 1]]).T), (pairs[:, 0], pairs[:, 1])),
                   shape=(len(other), len(other))).tocsr()
    d, pred = shortest_path(g, directed=False, indices=len(other) - 2, return_predecessors=True)
    if not np.isfinite(d[-1]) or d[-1] < MIN_CURVE:
        return c, False
    back, k = [], pred[len(other) - 1]
    while k != len(other) - 2:
        back.append(other[k]); k = pred[k]
    return np.concatenate([c, np.array(back[::-1], float)]), True


def _ml_maps(path, kind, fill, crop=None):
    """DexiNed edge probability and U^2-Net subject probability, both (ML_PX, ML_PX), row 0 at the top."""
    import torch                                                      # heavy: only when ML contours are asked for
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from PIL import Image
    big = load_target(path, kind, ML_PX, fill, crop)[:, ::-1].copy()       # row 0 at the top for the networks
    x = torch.tensor(big[None] * 255, dtype=torch.float32, device=dev)
    c3 = lambda v: torch.tensor(v, device=dev)[None, :, None, None]
    with torch.no_grad():
        edge = torch.sigmoid(_dexined(dev)(x[:, [2, 1, 0]] - c3(BGR_MEAN)))[0, 0].cpu().numpy()
    sal = np.asarray(Image.fromarray((_u2net(big) * 255).astype(np.uint8)).resize((ML_PX, ML_PX), Image.BILINEAR)) / 255
    return edge, sal


def ml_curves(path, kind, n, fill):
    from PIL import Image
    edge, sal = _ml_maps(path, kind, fill)
    f = ML_PX // n
    edge = edge.reshape(n, f, n, f).max((1, 3))[::-1]                   # back to the target's frame
    fg = np.asarray(Image.fromarray((sal * 255).astype(np.uint8)).resize((n, n), Image.BILINEAR))[::-1] / 255 > 0.5
    curves, taken = (_outline(fg) if fg.any() and not fg.all() else []), np.zeros((n, n), bool)
    for c, _ in curves:
        taken[np.clip(np.round(c[:, 0]).astype(int), 0, n - 1), np.clip(np.round(c[:, 1]).astype(int), 0, n - 1)] = True
    return curves + chain(skeletonize(edge > EDGE_LEVEL) & ~ndimage.binary_dilation(taken, iterations=GAP))


def trace(edge, level, turn=50):
    """Edge map -> all its lines, at the map's resolution: the skeleton is cut at its junctions into branches, and two branches that
    meet are joined again when the line goes through (turn < turn deg), the straightest pairs first. [(points (k, 2), closed)]."""
    sk = skeletonize(edge > level)
    eight = np.ones((3, 3), int)
    cross = sk & (ndimage.convolve(sk.astype(int), eight, mode="constant") > 3)          # itself and more than two neighbours
    lab, k = ndimage.label(sk & ~cross, structure=eight)
    curves, lines = [], []
    for i, box in enumerate(ndimage.find_objects(lab)):
        pts = np.argwhere(lab[box] == i + 1)
        if len(pts) >= 3:
            c, closed = _close_loop(_longest_path(pts), pts)           # a loop without junction is a line of its own
            (lines if closed else curves).append((c + [box[0].start, box[1].start], True) if closed else c + [box[0].start, box[1].start])
    if not curves:
        return lines
    tip = lambda c: (c[0], c[0] - c[min(8, len(c) - 1)])               # end and outward direction
    ends = [tip(c[::o]) for c in curves for o in (1, -1)]              # end 2 i: start of curve i, 2 i + 1: its end
    pos, out = np.array([e[0] for e in ends]), np.array([e[1] for e in ends])
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    pairs = cKDTree(pos).query_pairs(6.0, output_type="ndarray")
    cost = -(out[pairs[:, 0]] * out[pairs[:, 1]]).sum(1) if len(pairs) else np.zeros(0)  # 1: straight on
    link = {}
    for j in np.argsort(-cost):
        a, b = map(int, pairs[j])
        if cost[j] > np.cos(np.radians(turn)) and a not in link and b not in link:
            link[a], link[b] = b, a
    done = set()
    for start in [e for e in range(len(ends)) if e not in link] + list(range(len(ends))):    # open lines first, then loops
        if start // 2 in done:
            continue
        e, parts = start, []
        while e // 2 not in done:
            done.add(e // 2)
            parts.append(curves[e // 2][::1 if e % 2 == 0 else -1])
            if e ^ 1 not in link:
                break
            e = link[e ^ 1]
        c = np.concatenate(parts)
        lines.append((c, bool(len(c) > 20 and np.hypot(*(c[0] - c[-1])) < 6)))
    return lines


def feature_curves(path, kind, n, fill, m, crop=None, maps=None):
    """Main lines of a photo, for the modelled mode, in the target's frame: traced on the full resolution edge map (eyes, mouth and nose
    vanish at 128 pixels), then taken by decreasing strength (sum of the edge probability along the line); the parts of a line closer
    than m["separation"] px to those already taken are dropped, and the lines outside the subject if m["subject_only"]. maps: a dict that receives the networks' edge and subject maps."""
    edge, sal = _ml_maps(path, kind, fill, crop)
    if maps is not None:
        maps.update(edge=edge, subject=sal)
    return map_curves(edge, sal, n, m)


def map_curves(edge, sal, n, m):
    """The lines of feature_curves, from the networks' maps."""
    f = ML_PX / n
    if m["subject_only"] and (sal > 0.5).any():
        edge = edge * ndimage.binary_dilation(sal > 0.5, iterations=int(2 * f))
    lines = trace(edge, m["edge_level"])
    power = [edge[tuple(c.astype(int).T)].sum() for c, _ in lines]
    return _separate([(np.c_[n - (c[:, 0] + 0.5) / f - 0.5, (c[:, 1] + 0.5) / f - 0.5], closed) for c, closed in lines], power, m)


def silhouette_curves(path, kind, n, fill, m, crop=None):
    """Black and white images: the borders between dark and light (iso-lines of the grey level at mid-range), in the target's frame, the
    longest first. Traced on the image before its padding: neither the bands of a padded drawing nor the image's own sides are lines, and
    a silhouette cut by a side gives an open curve. A uniform image has none."""
    im = open_image(path, fill, crop)
    if kind == "photo":
        im = _square(im)
    grey, (w, h) = np.asarray(im, float).mean(2) / 255, im.size
    side = max(w, h)
    grey = ndimage.gaussian_filter(grey, 0.5 * side / n)               # details below the output's pixel
    if np.ptp(grey) < MIN_CONTRAST:
        return []
    lines = []
    for c in find_contours(grey, 0.5 * (grey.min() + grey.max())):
        closed = bool((c[0] == c[-1]).all())
        c = (c + [(side - h) // 2, (side - w) // 2] + 0.5) * n / side - 0.5
        c[:, 0] = n - 1 - c[:, 0]
        lines.append((c[:-1] if closed else c, closed))
    return _separate(lines, [np.hypot(*np.diff(c, axis=0).T).sum() for c, _ in lines], m)


def _separate(lines, power, m):
    """Lines by decreasing power, without their parts closer than m["separation"] px to those already taken."""
    kept, taken = [], np.zeros((0, 2))
    for j in np.argsort(power)[::-1]:
        c, closed = lines[j]
        free = np.ones(len(c), bool) if len(taken) == 0 else cKDTree(taken).query(c)[0] > m["separation"]
        for p in np.split(np.arange(len(c)), np.flatnonzero(np.diff(free.astype(int))) + 1):
            if free[p[0]] and np.hypot(*np.diff(c[p], axis=0).T).sum() >= m["min_curve"] and len(kept) < m["max_curves"]:
                kept.append((c[p], closed and len(p) == len(c)))
        taken = np.concatenate([taken] + [c[free]])
    return kept


def chain(rest, max_curves=MAX_CURVES, min_curve=MIN_CURVE):
    """Skeleton pixels -> up to max_curves curves: the longest path of the largest remaining piece, removed with a GAP band, repeated."""
    curves, rest = [], rest.copy()
    while len(curves) < max_curves:
        lab, k = ndimage.label(rest, structure=np.ones((3, 3)))
        if k == 0:
            break
        sizes = np.bincount(lab.ravel())[1:]
        if sizes.max() < min_curve:
            break
        pts = np.argwhere(lab == np.argmax(sizes) + 1)
        c = _longest_path(pts)
        if len(c) >= min_curve:
            curves.append(_close_loop(c, pts))
            band = np.zeros_like(rest); band[c[:, 0].astype(int), c[:, 1].astype(int)] = True
            rest &= ~ndimage.binary_dilation(band, iterations=GAP)
        else:
            rest &= lab != np.argmax(sizes) + 1
    return curves
