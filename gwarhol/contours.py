"""Curves of the input image along which the largest structures are bent (structures mode). Each curve: (points (m, 2) float in the
target's frame, row 0 at the bottom; closed). Drawings: the longest iso-line of the target's luminance. ML (photos by default): the
subject's outline from U^2-Net salient-object segmentation (Qin et al. 2020; the u2net.onnx weights published with rembg, run with
onnxruntime; class-agnostic, unlike DeepLabV3 which found nothing on a flat silhouette or a line drawing), stretches on the image border
removed; then the lines of the DexiNed edge map (Soria et al. 2020, kornia, BIPED weights), skeletonised and chained into curves
(longest path, removed, repeated)."""
import hashlib
import os
import urllib.request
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


def _u2net(big):
    """Salient-object probability (U2NET_PX, U2NET_PX) of an image (3, h, w) in [0, 1], row 0 at the top."""
    import onnxruntime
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
    sess = onnxruntime.InferenceSession(U2NET_PATH, providers=["CPUExecutionProvider"])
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


def ml_curves(path, kind, n, fill):
    import torch                                                      # heavy: only when ML contours are asked for
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from kornia.models.dexined import DexiNed
    from PIL import Image
    big = load_target(path, kind, ML_PX, fill)[:, ::-1].copy()       # row 0 at the top for the networks
    x = torch.tensor(big[None] * 255, dtype=torch.float32, device=dev)
    c3 = lambda v: torch.tensor(v, device=dev)[None, :, None, None]
    with torch.no_grad():
        edge = torch.sigmoid(DexiNed(pretrained=True).eval().to(dev)(x[:, [2, 1, 0]] - c3(BGR_MEAN)))[0, 0].cpu().numpy()
    f = ML_PX // n
    edge = edge.reshape(n, f, n, f).max((1, 3))[::-1]                   # back to the target's frame
    sal = np.asarray(Image.fromarray((_u2net(big) * 255).astype(np.uint8)).resize((n, n), Image.BILINEAR)) / 255
    fg = sal[::-1] > 0.5
    curves, taken = (_outline(fg) if fg.any() and not fg.all() else []), np.zeros((n, n), bool)
    for c, _ in curves:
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
