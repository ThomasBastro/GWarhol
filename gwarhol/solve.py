"""Per-channel pixel permutation (obamify, Spu7Nix, MIT, `heuristic()` in src/app/calculate/mod.rs, one channel at a time): moving
source pixel s_p (grid position p) to target pixel q costs (s_p - t_q)^2 + (lam |p - q|^2)^2. Exact solution restricted to
|p - q| <= radius: sparse minimum-weight full bipartite matching (scipy LAPJVsp, Crouse 2016) on integer costs (float ties made it
hang). lam = 0: the exact optimum is the sort (rearrangement inequality)."""
from multiprocessing import Pool
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

COST_UNIT = 1e-6        # (colour units)^2: costs rounded to integers of this size
RADIUS_REF, LAMBDA_REF = 24, 0.003   # px: exact to 0.1 % at lambda 0.003 (largest move 17.7 px, archived tune_radius.log)
TIE_SEED = 0            # seed of the random tie-breaking of the lambda = 0 sort
CANDIDATES_K = 128      # candidates kept per source and per target before the sparse matching (_match)
RADIUS_MAX = 40         # px: cap of the radius, reached for lambda < 0.0011; shortcut: moves limited to 40 px (share of pixels at
                        # the cap in run.json: 0, 0, 0.3 % at lambda 0.001, 0.0005, 0.0002 on the GW170817 portrait)


def radius_for(lam):
    return int(min(RADIUS_MAX, max(8, np.ceil(RADIUS_REF * np.sqrt(LAMBDA_REF / lam)))))


def solve_one(s, t, lam):
    """s, t (n, n), or (k, n, n) to move k channels together -> perm (n^2,): perm[q] = source pixel placed at target pixel q."""
    n = s.shape[-1]
    s, t = s.reshape(-1, n * n).T.astype(np.float64), t.reshape(-1, n * n).T.astype(np.float64)     # (n^2, k)
    if lam == 0:                                                     # one channel only (joint mode needs lam > 0, config.py)
        s, t = s[:, 0], t[:, 0]
        perm = np.empty(n * n, np.int64)
        tie = np.random.default_rng(TIE_SEED).random(n * n)              # random order among equal target values (else a smooth gradient)
        perm[np.lexsort((tie, t))] = np.argsort(s, kind="stable")
        return perm
    r = radius_for(lam)
    yy, xx = np.divmod(np.arange(n * n), n)
    rows, cols, data = [], [], []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r * r:
                q = np.flatnonzero((yy + dy >= 0) & (yy + dy < n) & (xx + dx >= 0) & (xx + dx < n))
                p = q + dy * n + dx
                rows.append(q), cols.append(p)
                data.append(((s[p] - t[q]) ** 2).sum(1) + (lam * (dy * dy + dx * dx)) ** 2 + 1)     # +1: explicit zeros are dropped
    q, p = np.concatenate(rows), np.concatenate(cols)
    return _match(q, p, np.round(np.concatenate(data) / COST_UNIT).astype(np.int64), n * n, base=q == p)


def solve_channels(src, tgt, lam):
    """One permutation per channel, the channels solved in parallel."""
    with Pool(len(src)) as p:
        return p.starmap(solve_one, [(src[c], tgt[c], lam) for c in range(len(src))])


def solve_joint(src, tgt, lam):
    """Joint mode: every pixel moves as a (H1, L1, V1) triple (3D colour distance), one permutation shared by all channels."""
    perm = solve_one(src, tgt, lam)
    return [perm] * len(src)


def apply(src, perms):
    return np.stack([src[c].ravel()[p].reshape(src[c].shape) for c, p in enumerate(perms)])


def moves(perm, n):
    """Distance travelled by every pixel (px)."""
    q = np.arange(n * n)
    return np.sqrt((perm // n - q // n) ** 2 + (perm % n - q % n) ** 2)


SIGMA_FAR = 2           # px: Gaussian blur before the fidelity (view from afar)


def fidelity(out, tgt):
    """Pearson r over all channels after a Gaussian blur of SIGMA_FAR px; 0 if either side is constant."""
    from scipy.ndimage import gaussian_filter
    a, t = (np.stack([gaussian_filter(x[c], SIGMA_FAR, mode="reflect") for c in range(len(x))]).ravel() for x in (out, tgt))
    a, t = a - a.mean(), t - t.mean()
    den = np.linalg.norm(a) * np.linalg.norm(t)
    return float(a @ t / den) if den > 1e-12 else 0.0


def _match(q, p, w, size, k=None, base=None):
    """Min-cost perfect matching (rows q = targets, columns p = sources, integer costs w) on the k cheapest candidates per source and
    per target (k = CANDIDATES_K: 5x faster at 128 x 128, lambda = 0.001, cost 3e-5 above the optimum on GW170817 L1 -> jhon_rod;
    3.6 % on iid random colours, the worst case); the full list if the pruned one
    has no perfect matching. base: candidates always kept (each pixel at its anchor: without them the pruned matching can take far
    longer than the full one on noise-like inputs). -> perm (size,): perm[q] = p."""
    k = CANDIDATES_K if k is None else k
    keep = np.zeros(len(w), bool) if base is None else base.copy()
    for key in (q, p):
        o = np.lexsort((w, key))
        first = np.searchsorted(key[o], np.arange(size))
        rank = np.arange(len(w)) - np.repeat(first, np.diff(np.append(first, len(w))))
        keep[o[rank < k]] = True
    try:
        return min_weight_full_bipartite_matching(csr_matrix((w[keep], (q[keep], p[keep])), shape=(size, size)))[1]
    except ValueError:
        return min_weight_full_bipartite_matching(csr_matrix((w, (q, p)), shape=(size, size)))[1]


def _disc(r):
    return [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy * dy + dx * dx <= r * r]


def solve_anchored(s, t, anchors, stiff, lam, lam_obj, r_obj):
    """Structures mode, one channel: s, t (n, n); anchors (n^2, 2) where each source pixel should land; stiff (n^2,) bool marks
    structure pixels (penalty lam_obj, within r_obj px of their anchor), the others are noise (penalty lam, within radius_for(lam))
    -> perm (n^2,): perm[q] = source p. Cost (s_p - t_q)^2 + (lam_p |a_p - q|^2)^2, as solve_one with a_p in place of p.
    lam = 0: structure pixels matched first among the places near their anchors, then the noise sorted into the free places (exact
    for the noise; fast, where lam > 0 needs long chains of noise moves when a structure travels far)."""
    n = s.shape[-1]
    s, t = s.ravel().astype(np.float64), t.ravel().astype(np.float64)
    if lam == 0:
        for r in range(r_obj, n):                                     # tight bends crowd the anchors: widen until all are matched
            q, p, w = _pairs(s, t, anchors, stiff, lam_obj, r, n)
            q_all, qi = np.unique(q, return_inverse=True)
            p_all, pi = np.unique(p, return_inverse=True)
            try:
                qm, pm = min_weight_full_bipartite_matching(csr_matrix((w, (qi, pi)), shape=(len(q_all), len(p_all))))
            except ValueError:
                continue
            if len(pm) == stiff.sum():
                break
        perm = np.full(n * n, -1, np.int64)
        perm[q_all[qm]] = p_all[pm]
        free, noise = np.flatnonzero(perm < 0), np.flatnonzero(~stiff)
        tie = np.random.default_rng(TIE_SEED).random(len(free))
        perm[free[np.lexsort((tie, t[free]))]] = noise[np.argsort(s[noise], kind="stable")]
        return perm
    q, p, w = (np.concatenate(x) for x in zip(_pairs(s, t, anchors, stiff, lam_obj, r_obj, n),
                                               _pairs(s, t, anchors, ~stiff, lam, radius_for(lam), n)))
    ar = np.clip(np.round(anchors).astype(int), 0, n - 1)
    return _match(q, p, w, n * n, base=q == ar[p, 0] * n + ar[p, 1])


def _pairs(s, t, anchors, group, l, r, n):
    """Candidate (q, p, integer cost) for the source pixels in group: places within r px of their anchors."""
    rows, cols, data = [], [], []
    p = np.flatnonzero(group)
    a = anchors[p]
    c = np.round(a).astype(int)
    for dy, dx in _disc(r):
        qy, qx = c[:, 0] + dy, c[:, 1] + dx
        ok = (qy >= 0) & (qy < n) & (qx >= 0) & (qx < n)
        q = qy[ok] * n + qx[ok]
        rows.append(q), cols.append(p[ok])
        data.append((s[p[ok]] - t[q]) ** 2 + (l * ((qy[ok] - a[ok, 0]) ** 2 + (qx[ok] - a[ok, 1]) ** 2)) ** 2 + 1)
    return np.concatenate(rows), np.concatenate(cols), np.round(np.concatenate(data) / COST_UNIT).astype(np.int64)
