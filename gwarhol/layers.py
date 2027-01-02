"""The subject and the scenery of a clip searched apart (modelled GWarhol video, contours: layers). A person is a few dozen pixels of a
frame, less than the spectrograms can show: the main subject gets a search of its own, on the square around it, and is put back in its
place over the scenery, searched without it.
- shots: the clip is cut where the picture changes at once. The square around the subject (box) and the part of the frame shown (window,
  closer when the subject is small) are the same for a whole shot, or the image would shake.
- a shot without a clear subject, or filled by it, is searched in one piece, as with contours: dynamic.
- assemble: each layer weighs most near its own lines, as in modelled.mosaic. The two layers have their own scales of time and
  frequency: the image is no longer one spectrogram's axes from side to side."""
import json
import os
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from gwarhol import dynamic
from gwarhol.contours import ML_PX, _ml_maps, map_curves
from gwarhol.dynamic import outside, put, subject_curves, subtitles

CUT = 0.6                # correlation of two neighbouring frames (THUMB px) below which the shot changes
THUMB = 32
BRIEF = 0.5              # s: a shorter shot (a flash, a blow) is searched in one piece, or the image would jump from box to box
AREA, SHARE = 0.008, 0.6       # a frame has a clear subject: its largest part covers this share of the frame, and of all that is salient
CLEAR = 0.7              # share of a shot's frames that must have one
AROUND = 1.25            # side of the box, in units of the subject's
LARGE = 0.9              # largest box, as a share of the frame; a larger subject gets no search of its own
SMALL = 0.6              # share of the window a box fills at least: a smaller subject is brought closer
FADE = 0.12              # share of the box over which it fades out at its sides


def square(cfg, png):
    """The part of a frame that is used, a square PIL image."""
    from gwarhol.image import _square, open_image
    return _square(open_image(png, cfg["input"].get("fill", "white"), cfg["input"].get("crop")))


def look(cfg, png, work, k):
    """The frame's main subject: area and share of its largest part, its box [left, top, right, bottom] (fractions of the square); a thumbnail."""
    from PIL import Image
    im = square(cfg, png)
    path = f"{work}/view_{k + 1:05d}.png"
    im.save(path)                                                     # shots, below, may bring it closer
    lab = ndimage.label(_ml_maps(path, "photo", "white")[1] > 0.5)[0]
    size, x = np.bincount(lab.ravel())[1:], {"area": 0.0, "share": 0.0, "box": None}
    if len(size):
        r, c = ndimage.find_objects(lab)[size.argmax()]
        x = {"area": size.max() / lab.size, "share": size.max() / size.sum(), "box": [v / ML_PX for v in (c.start, r.start, c.stop, r.stop)]}
    put(f"{work}/look_{k + 1:05d}.json", {**x, "thumb": np.asarray(im.resize((THUMB, THUMB), Image.LANCZOS)).ravel().tolist()})


def _within(centre, side):
    """The square of this side (at most 1) around centre (x, y), moved to lie in the frame -> [left, top, right, bottom]."""
    side = min(side, 1.0)
    a = [min(max(c - side / 2, 0.0), 1 - side) for c in centre]
    return [a[0], a[1], a[0] + side, a[1] + side]


def shots(looks, shortest=1):
    """look's results, frame by frame -> per frame None (searched in one piece) or {"window": part of the frame shown, "box": the subject's
    square, as fractions of the window}, both [left, top, right, bottom] and constant over a shot. shortest: frames a shot needs to have one."""
    t = [np.asarray(x["thumb"], float) for x in looks]
    flat = lambda a: a - a.mean()
    same = [float((flat(a) * flat(b)).sum() / max(np.linalg.norm(flat(a)) * np.linalg.norm(flat(b)), 1e-9)) for a, b in zip(t, t[1:])]
    first = [0] + [k + 1 for k, c in enumerate(same) if c < CUT] + [len(looks)]
    out = []
    for a, b in zip(first, first[1:]):
        clear = [x["box"] for x in looks[a:b] if x["area"] >= AREA and x["share"] >= SHARE]
        found = None
        if clear and b - a >= shortest and len(clear) >= CLEAR * (b - a):
            lo, hi = np.quantile(clear, 0.1, axis=0)[:2], np.quantile(clear, 0.9, axis=0)[2:]                 # one odd mask changes nothing
            size = float(max(hi - lo))
            side = min(AROUND * size, LARGE)                          # less room around a large subject
            if size <= LARGE:
                box = _within((lo + hi) / 2, side)
                w = _within((lo + hi) / 2, side / SMALL)
                s = w[2] - w[0]
                found = {"window": w, "box": [(box[0] - w[0]) / s, (box[1] - w[1]) / s, (box[2] - w[0]) / s, (box[3] - w[1]) / s]}
        out += [found] * (b - a)
    return out


def _part(im, f):
    w, h = im.size
    return im.crop((round(f[0] * w), round(f[1] * h), round(f[2] * w), round(f[3] * h)))


def _resized(mask, size):
    from PIL import Image
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.BILINEAR)) > 127


def lines(cfg, view, inset, box, n):
    """Curves of the two layers, each in its own frame (n px): the subject's in the inset, the scenery's in the view, without the subject."""
    from gwarhol.image import load_target
    m = cfg["rearrange"]["modelled"]
    edge, sal = _ml_maps(view, "photo", "white")
    text = subtitles(np.nan_to_num(load_target(view, "photo", ML_PX)[:, ::-1]), edge)
    x0, y0, x1, y1 = (round(v * ML_PX) for v in box)
    near, seen = _ml_maps(inset, "photo", "white")
    over = _resized(text[y0:y1, x0:x1], (ML_PX, ML_PX))
    subject = outside(map_curves(np.where(over, 0, near), seen, n, {**m, "subject_only": True}), over, n, m)
    mask = np.zeros((ML_PX, ML_PX), bool)
    mask[y0:y1, x0:x1] = _resized(seen > 0.5, (x1 - x0, y1 - y0)) if (seen > 0.5).any() else True
    mask = ndimage.binary_dilation(mask, iterations=10)
    return {"inset": subject, "scenery": outside(subject_curves(np.where(mask | text, 0, edge), 0 * sal, n, m), text | mask, n, m)}


def placed(curves, box, n, size):
    """Curves of the inset (n px) where they lie in the window, size px on a side."""
    side = (box[2] - box[0]) * size
    return [((c + 0.5) * side / n + [(1 - box[3]) * size, box[0] * size] - 0.5, closed) for c, closed in curves]


def measure(cfg, work, k, box):
    """dynamic.measure's file for frame k, with the curves of the layers added."""
    n = cfg["transform"]["pixels"]
    view, inset = f"{work}/view_{k + 1:05d}.png", f"{work}/inset_{k + 1:05d}.png"
    x = lines(cfg, view, inset, box, n)
    old = json.load(open(dynamic._path(work, k)))
    both = {**x, "layers": x["scenery"] + placed(x["inset"], box, n, n)}
    put(dynamic._path(work, k), {**old, "box": box, "curves": {**old["curves"], **{h: dynamic.plain(c) for h, c in both.items()}}})


def choose(cfg, pngs, work):
    """As dynamic.choose, "contours" being layers in the shots with a clear subject. The frames shown are the PNGs view_* of work, the
    subjects' inset_*; frames measured by an earlier run are not measured again."""
    from PIL import Image
    path = lambda what, k, ext: f"{work}/{what}_{k + 1:05d}.{ext}"
    every, plan = range(len(pngs)), f"{work}/shots.json"
    if not os.path.exists(plan):
        dynamic.each(cfg, look, [(cfg, pngs[k], work, k) for k in every if not os.path.exists(path("look", k, "json"))], "subject")
        found = shots([json.load(open(path("look", k, "json"))) for k in every], BRIEF * cfg["video"]["fps"])
        for k, s in enumerate(found):
            if s:
                view = _part(square(cfg, pngs[k]), s["window"])
                view.save(path("view", k, "png")); _part(view, s["box"]).save(path("inset", k, "png"))
        put(plan, found)
    found = json.load(open(plan))
    shown = {**cfg, "input": {**cfg["input"], "crop": None}}
    out = dynamic.choose(shown, [path("view", k, "png") for k in every], work)
    has = lambda k: "layers" in json.load(open(dynamic._path(work, k)))["curves"]
    dynamic.each(cfg, measure, [(shown, work, k, found[k]["box"]) for k in every if found[k] and not has(k)], "layers")
    for k, s in enumerate(found):
        if s and dynamic.curves(work, k, "inset"):
            out[k] = {**out[k], "contours": "layers", **s}
    return out


def _enlarged(image, size):
    from PIL import Image
    return np.stack([np.asarray(Image.fromarray(x.astype(np.float32)).resize((size, size), Image.BICUBIC)) for x in image]).clip(0, 1)


def assemble(inset, scenery, curves_inset, curves_scenery, box, n, level, blend):
    """The two images (3, n, n) in [0, 1], row 0 at the bottom, in one of (3, 2 n, 2 n): weights exp(-d^2 / 2 blend^2) of the distance to
    each layer's own lines; the scenery is multiplied by level. Either image may be None: nothing was found for it."""
    size = 2 * n
    back = np.zeros((3, size, size)) if scenery is None else level * _enlarged(scenery, size)
    if inset is None:
        return back
    side = min(max(round((box[2] - box[0]) * size), 1), size)
    r, c = (min(max(round(v * size), 0), size - side) for v in (1 - box[3], box[0]))
    front, fade = np.zeros((3, size, size)), np.zeros((size, size))
    front[:, r:r + side, c:c + side] = _enlarged(inset, side)
    inside = np.zeros((size, size), bool)
    inside[r:r + side, c:c + side] = True
    fade = np.clip(ndimage.distance_transform_edt(np.pad(inside, 1, mode="edge"))[1:-1, 1:-1] / (FADE * side), 0, 1) if side < size else np.ones((size, size))
    grid = np.argwhere(np.ones((size, size), bool))
    far = lambda cs: cKDTree(np.concatenate([x for x, _ in cs])).query(grid)[0].reshape(size, size) if cs else np.full((size, size), 1e6)
    d = np.array([far(placed(curves_inset, box, n, size)), far([(2 * x + 0.5, z) for x, z in curves_scenery])])
    w = np.exp(-(d ** 2 - (d ** 2).min(0)) / (2 * (2 * blend) ** 2)) * [fade, np.ones_like(fade)]
    share = w[0] / np.maximum(w.sum(0), 1e-9)
    return share * front + (1 - share) * back
