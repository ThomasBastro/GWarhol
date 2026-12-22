"""Curves of the input image along which the largest structures are bent (structures mode). Each curve: (points (m, 2) float in the
target's frame, row 0 at the bottom; closed). Drawings: the longest iso-line of the target's luminance. Photos (ML): the subject's
outline from DeepLabV3 (Chen et al. 2017, torchvision, COCO/VOC classes) first, image-border stretches removed; then the lines of the
DexiNed edge map (Soria et al. 2020, kornia, BIPED weights), skeletonised and chained into curves (longest path, removed, repeated).
No subject found (no COCO class, e.g. a flat silhouette): the edge-map curves only."""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree
from skimage.measure import find_contours
from skimage.morphology import skeletonize
from gwarhol.image import load_target

ML_PX = 512             # px: side of the image given to the networks (128 x 128 is too coarse for them)
EDGE_LEVEL = 0.3        # DexiNed edge probability above which a pixel is an edge
MIN_CURVE = 15          # px: shortest curve kept
MAX_CURVES = 8          # curves taken from the edge map
GAP = 2                 # px: band removed around a chained curve (and around the outline) before the next one
BGR_MEAN = (103.939, 116.779, 123.68)     # DexiNed input: BGR in [0, 255] minus this mean (its training preprocessing)
RGB_MEAN, RGB_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # ImageNet normalisation of DeepLabV3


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
    """Subject outline: closed contour of the mask padded by one pixel, stretches on the image border removed; longest piece."""
    n = fg.shape[0]
    c = max(find_contours(np.pad(fg.astype(float), 1), 0.5), key=len) - 1
    inside = (c.min(1) > 0.5) & (c.max(1) < n - 1.5)
    if inside.all():
        return c, True
    pieces = np.split(np.arange(len(c)), np.flatnonzero(np.diff(inside.astype(int))) + 1)
    best = max((p for p in pieces if inside[p[0]]), key=len)
    return c[best], False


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


def ml_curves(path, kind, n, fill):
    import torch                                                      # heavy: only when ML contours are asked for
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from kornia.models.dexined import DexiNed
    from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights, deeplabv3_resnet101
    big = load_target(path, kind, ML_PX, fill)[:, ::-1].copy()       # row 0 at the top for the networks
    x = torch.tensor(big[None] * 255, dtype=torch.float32, device=dev)
    c3 = lambda v: torch.tensor(v, device=dev)[None, :, None, None]
    with torch.no_grad():
        edge = torch.sigmoid(DexiNed(pretrained=True).eval().to(dev)(x[:, [2, 1, 0]] - c3(BGR_MEAN)))[0, 0].cpu().numpy()
        seg = deeplabv3_resnet101(weights=DeepLabV3_ResNet101_Weights.DEFAULT).eval().to(dev)
        fg = seg((x / 255 - c3(RGB_MEAN)) / c3(RGB_STD))["out"][0].argmax(0).cpu().numpy() > 0
    f = ML_PX // n
    edge = edge.reshape(n, f, n, f).max((1, 3))[::-1]                   # back to the target's frame
    fg = fg.reshape(n, f, n, f).mean((1, 3))[::-1] > 0.5
    curves, taken = [], np.zeros((n, n), bool)
    if fg.any():
        c, closed = _outline(fg)
        curves.append((c, closed))
        taken[np.clip(np.round(c[:, 0]).astype(int), 0, n - 1), np.clip(np.round(c[:, 1]).astype(int), 0, n - 1)] = True
    return curves + chain(skeletonize(edge > EDGE_LEVEL) & ~ndimage.binary_dilation(taken, iterations=GAP))


def chain(rest):
    """Skeleton pixels -> up to MAX_CURVES curves: the longest path of the largest remaining piece, removed with a GAP band, repeated."""
    curves, rest = [], rest.copy()
    while len(curves) < MAX_CURVES:
        lab, k = ndimage.label(rest, structure=np.ones((3, 3)))
        if k == 0:
            break
        sizes = np.bincount(lab.ravel())[1:]
        if sizes.max() < MIN_CURVE:
            break
        pts = np.argwhere(lab == np.argmax(sizes) + 1)
        c = _longest_path(pts)
        if len(c) >= MIN_CURVE:
            curves.append(_close_loop(c, pts))
            band = np.zeros_like(rest); band[c[:, 0].astype(int), c[:, 1].astype(int)] = True
            rest &= ~ndimage.binary_dilation(band, iterations=GAP)
        else:
            rest &= lab != np.argmax(sizes) + 1
    return curves
