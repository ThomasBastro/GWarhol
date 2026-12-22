"""Input image -> target (3, n, n) in [0, 1], row 0 at the bottom (lowest frequency).
photo: RGB, centre square crop, resized, one 1-99 % stretch over all channels (keeps the colour balance).
drawing: grey distance to the background (median of the border), so strokes are bright whatever their colour, in all three channels."""
import numpy as np
from PIL import Image, ImageOps

STRETCH_Q = (1, 99)     # %: percentiles of the photo mapped to 0 and 1


def _square(im):
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def load_target(path, kind, n):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")       # phone photos: EXIF orientation
    im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im).convert("RGB")   # transparent = white
    a = np.asarray(_square(im).resize((n, n), Image.LANCZOS), np.float32).transpose(2, 0, 1)[:, ::-1]
    if kind == "photo":
        lo, hi = np.percentile(a, STRETCH_Q)
        return np.clip((a - lo) / (hi - lo), 0, 1).astype(np.float32).copy()
    grey = a.mean(0)
    v = np.abs(grey - np.median(np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]])))
    return np.repeat((v / v.max())[None], 3, 0).astype(np.float32)
