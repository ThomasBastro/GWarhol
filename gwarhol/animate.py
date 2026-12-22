"""Animation of a per-channel permutation: every pixel of every channel flies from its place in the Q-transform to its place in the
output (obamify's morph, Spu7Nix, MIT; here straight smoothstep paths with random start delays), holds, and flies back. RGB = channels;
row 0 (lowest frequency) at the bottom. Structures mode: the noise flies first, then each structure in turn as one rigid block
(rotating, scaling and translating along the way, the same in every channel)."""
import numpy as np
from PIL import Image

SCALE = 4               # screen px per pixel
FLIGHT = 60             # frames of the noise flight
BLOCK_FLIGHT = 24       # frames of each structure's flight
STAGGER = 0.35          # share of the noise flight over which start times are spread
HOLD = 20               # frames held on the source and on the output
MS = 40                 # ms per frame
SEED = 0


def _smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def positions(perm, n, blocks, u, label):
    """(n^2, 2) float (row, col) of every source pixel: in place, except those of structure `label`, at progress u (0-1) of their
    rigid flight: centre + u shift + (1 + u (scale - 1)) R(u angle) (p - centre), plus u times their offset from the rigid anchor."""
    p = np.arange(n * n)
    pos = np.stack(np.divmod(p, n), 1).astype(float)
    where = np.empty(n * n, int); where[perm] = p
    tr = next(t for t in blocks[1] if t["label"] == label)
    idx = np.flatnonzero(blocks[0] == label)
    c, sh = np.array(tr["centre_px"]), np.array(tr["shift_px"])
    th = np.deg2rad((tr["angle_deg"] + 180) % 360 - 180)               # shortest way round
    rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    rigid_end = c + sh + tr["scale"] * (pos[idx] - c) @ rot(th).T
    final = np.stack(np.divmod(where[idx], n), 1)
    pos[idx] = c + u * sh + (1 + u * (tr["scale"] - 1)) * (pos[idx] - c) @ rot(u * th).T + u * (final - rigid_end)
    return pos


def frames(src, perms, blocks=None):
    """uint8 (frames, n SCALE, n SCALE, 3): frame 0 = source, last = output. blocks = (labels (n^2,) of the source pixels, 0 = noise;
    transforms from structures.place) or None (every pixel on its own)."""
    n = src.shape[1]
    p = np.arange(n * n)
    rng = np.random.default_rng(SEED)
    lab = np.zeros(n * n, int) if blocks is None else blocks[0]
    order = [] if blocks is None else [t["label"] for t in blocks[1]]
    per = []
    for c, perm in enumerate(perms):
        where = np.empty(n * n, int); where[perm] = p
        per.append((where, (src[c].ravel() * 255).round().astype(np.uint8), rng.random(n * n) * STAGGER))
    out = []
    for f in range(FLIGHT + len(order) * BLOCK_FLIGHT + 1):
        img = np.zeros((n, n, 3), np.uint8)
        for c, (where, col, delay) in enumerate(per):
            u = _smooth((min(f, FLIGHT) / FLIGHT - delay) / (1 - STAGGER))
            pos = np.stack(np.divmod(p, n), 1) * (1 - u[:, None]) + np.stack(np.divmod(where, n), 1) * u[:, None]
            draw = list(np.argsort(np.where(lab == 0, u, -1), kind="stable"))        # noise movers on top of resting noise
            for k, l in enumerate(order):
                ub = _smooth((f - FLIGHT - k * BLOCK_FLIGHT) / BLOCK_FLIGHT)
                idx = np.flatnonzero(lab == l)
                pos[idx] = positions(perms[c], n, blocks, ub, l)[idx]
            draw = [d for d in draw if lab[d] == 0] + list(np.flatnonzero(lab > 0))  # structures drawn last
            yx = np.clip(np.rint(pos[draw]).astype(int), 0, n - 1)
            img[yx[:, 0], yx[:, 1], c] = col[draw]
        out.append(np.repeat(np.repeat(img[::-1], SCALE, 0), SCALE, 1))
    return np.stack(out)


def save_gif(src, perms, path, blocks=None):
    f = list(frames(src, perms, blocks))
    seq = [f[0]] * HOLD + f + [f[-1]] * HOLD + f[::-1]
    Image.fromarray(seq[0]).save(path, save_all=True, append_images=[Image.fromarray(x) for x in seq[1:]], duration=MS, loop=0)
