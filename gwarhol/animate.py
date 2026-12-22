"""Animation of a per-channel permutation: every pixel of every channel flies from its place in the Q-transform to its place in the
output (obamify's morph, Spu7Nix, MIT; here straight smoothstep paths with random start delays), holds, and flies back. RGB = channels;
row 0 (lowest frequency) at the bottom."""
import numpy as np
from PIL import Image

SCALE = 4               # screen px per pixel
FLIGHT = 60             # frames of the flight
STAGGER = 0.35          # share of the flight over which start times are spread
HOLD = 20               # frames held on the source and on the output
MS = 40                 # ms per frame
SEED = 0


def frames(src, perms):
    """uint8 (FLIGHT + 1, n SCALE, n SCALE, 3): frame 0 = source, last = output."""
    c_n, n = src.shape[0], src.shape[1]
    q = np.arange(n * n)
    rng = np.random.default_rng(SEED)
    per = []
    for c, perm in enumerate(perms):
        per.append((perm // n, perm % n, q // n, q % n, (src[c].ravel()[perm] * 255).round().astype(np.uint8), rng.random(n * n) * STAGGER))
    out = []
    for f in range(FLIGHT + 1):
        img = np.zeros((n, n, 3), np.uint8)
        for c, (y0, x0, y1, x1, col, delay) in enumerate(per):
            u = np.clip((f / FLIGHT - delay) / (1 - STAGGER), 0, 1)
            u = u * u * (3 - 2 * u)
            o = np.argsort(u, kind="stable")                      # movers drawn on top of resting pixels
            img[np.rint(y0 + u * (y1 - y0)).astype(int)[o], np.rint(x0 + u * (x1 - x0)).astype(int)[o], c] = col[o]
        out.append(np.repeat(np.repeat(img[::-1], SCALE, 0), SCALE, 1))
    return np.stack(out)


def save_gif(src, perms, path):
    f = list(frames(src, perms))
    seq = [f[0]] * HOLD + f + [f[-1]] * HOLD + f[::-1]
    Image.fromarray(seq[0]).save(path, save_all=True, append_images=[Image.fromarray(x) for x in seq[1:]], duration=MS, loop=0)
