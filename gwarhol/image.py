"""Input image -> target (3, n, n) in [0, 1], row 0 at the bottom (lowest frequency).
photo: RGB, centre square crop, resized, one 1-99 % stretch over all channels (keeps the colour balance).
drawing: padded to a square, grey distance to the background (median of the border), so strokes are bright whatever their
colour, in all three channels."""
import numpy as np
from PIL import Image, ImageOps

STRETCH_Q = (1, 99)     # %: percentiles of the photo mapped to 0 and 1
DRAWING_FLOOR = 0.05    # drawing values below this share of the strongest stroke are background


def _square(im):
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def _pad(im, colour):
    w, h = im.size
    s = max(w, h)
    out = Image.new("RGB", (s, s), colour)
    out.paste(im, ((s - w) // 2, (s - h) // 2))
    return out


def open_image(path, fill="white", crop=None):
    """RGB image: EXIF orientation applied, transparent pixels filled, then cropped."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")       # phone photos: EXIF orientation
    im = Image.alpha_composite(Image.new("RGBA", im.size, fill), im).convert("RGB")
    if crop:
        w, h = im.size
        im = im.crop((round(crop[0] * w), round(crop[1] * h), round(crop[2] * w), round(crop[3] * h)))
    return im


def load_target(path, kind, n, fill="white", crop=None):
    """crop: part of the image used, [left, top, right, bottom] as fractions. fill: colour of transparent pixels (white or black). Photos are centre-cropped to a square, drawings padded (whole drawing kept)."""
    im = open_image(path, fill, crop)
    im = _square(im) if kind == "photo" else _pad(im, fill)
    a = np.asarray(im.resize((n, n), Image.LANCZOS), np.float32).transpose(2, 0, 1)[:, ::-1]
    if kind == "photo":
        lo, hi = np.percentile(a, STRETCH_Q)
        return np.clip((a - lo) / (hi - lo), 0, 1).astype(np.float32).copy()
    grey = a.mean(0)
    v = np.abs(grey - np.median(np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]])))
    v = v / v.max()
    v[v < DRAWING_FLOOR] = 0                                          # resampling ringing: a ghost line beside every stroke otherwise
    return np.repeat(v[None], 3, 0).astype(np.float32)
