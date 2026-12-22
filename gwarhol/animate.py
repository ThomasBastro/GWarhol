"""Animation of a per-channel permutation: every pixel of every channel flies from its place in the Q-transform to its place in the
output (obamify's morph, Spu7Nix, MIT; here straight smoothstep paths with random start delays), holds, and flies back. RGB = channels;
row 0 (lowest frequency) at the bottom. Structures mode: the noise and the structures fly together; each structure starts a little after
the previous one and moves whole along a curved path: rigid ones rotate and scale on the way, deformed ones bend continuously from
their shape in the Q-transform to the contour (a blend of two unbroken curves stays unbroken)."""
import numpy as np
from PIL import Image

SCALE = 4               # screen px per pixel
FLIGHT = 60             # frames of the flight (noise and structures)
BLOCK_SHARE = 0.6       # share of the flight taken by each structure's own flight
BLOCK_GAP = 0.15        # share of the flight between the starts of successive structures (at most; overlapping flights)
SWOOP = 0.3             # sideways bulge of a structure's path, as a share of its travel
STAGGER = 0.35          # share of the noise flight over which start times are spread
HOLD = 20               # frames held on the source and on the output
MS = 40                 # ms per frame
SEED = 0


def _smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def block_times(m):
    """(start, end) of each of m structure flights, as shares of the flight: staggered, overlapping."""
    gap = min(BLOCK_GAP, (1 - BLOCK_SHARE) / max(m - 1, 1))
    return [(k * gap, k * gap + BLOCK_SHARE) for k in range(m)]


def positions(perm, n, blocks, u, label):
    """(n^2, 2) float (row, col) of every source pixel: in place, except those of structure `label`, at progress u (0-1) of their
    flight. Rigid: centre + u shift + (1 + u (scale - 1)) R(u angle) (p - centre), plus u times their offset from the rigid anchor.
    Deformed: (1 - u) p + u final. Both plus the same sideways bulge for the whole structure."""
    p = np.arange(n * n)
    pos = np.stack(np.divmod(p, n), 1).astype(float)
    where = np.empty(n * n, int); where[perm] = p
    tr = next(t for t in blocks[1] if t["label"] == label)
    idx = np.flatnonzero(blocks[0] == label)
    final = np.stack(np.divmod(where[idx], n), 1)
    travel = final.mean(0) - pos[idx].mean(0)
    bulge = np.sin(np.pi * u) * SWOOP * (1 if label % 2 else -1) * np.array([-travel[1], travel[0]])
    if tr["move"] == "deformed":
        pos[idx] = (1 - u) * pos[idx] + u * final + bulge
        return pos
    c, sh = np.array(tr["centre_px"]), np.array(tr["shift_px"])
    th = np.deg2rad((tr["angle_deg"] + 180) % 360 - 180)               # shortest way round
    rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    rigid_end = c + sh + tr["scale"] * (pos[idx] - c) @ rot(th).T
    pos[idx] = bulge + c + u * sh + (1 + u * (tr["scale"] - 1)) * (pos[idx] - c) @ rot(u * th).T + u * (final - rigid_end)
    return pos


def frames(src, perms, blocks=None):
    """uint8 (frames, n SCALE, n SCALE, 3): frame 0 = source, last = output. blocks = (labels (n^2,) of the source pixels, 0 = noise;
    transforms from structures.place) or None (every pixel on its own)."""
    n = src.shape[1]
    p = np.arange(n * n)
    rng = np.random.default_rng(SEED)
    lab = np.zeros(n * n, int) if blocks is None else blocks[0]
    order = [] if blocks is None else [t["label"] for t in blocks[1]]
    times = block_times(len(order))
    per = []
    for c, perm in enumerate(perms):
        where = np.empty(n * n, int); where[perm] = p
        per.append((where, (src[c].ravel() * 255).round().astype(np.uint8), rng.random(n * n) * STAGGER))
    out = []
    for f in range(FLIGHT + 1):
        img = np.zeros((n, n, 3), np.uint8)
        for c, (where, col, delay) in enumerate(per):
            u = _smooth((f / FLIGHT - delay) / (1 - STAGGER))
            pos = np.stack(np.divmod(p, n), 1) * (1 - u[:, None]) + np.stack(np.divmod(where, n), 1) * u[:, None]
            draw = list(np.argsort(np.where(lab == 0, u, -1), kind="stable"))        # noise movers on top of resting noise
            for k, l in enumerate(order):
                ub = _smooth((f / FLIGHT - times[k][0]) / (times[k][1] - times[k][0]))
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
