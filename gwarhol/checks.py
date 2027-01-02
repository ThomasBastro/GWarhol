"""Checks of gwarhol (no pytest here). Run: ~/venvs/memwb/bin/python -m gwarhol.checks [name ...]"""
import os
import sys
import tempfile
import numpy as np

TMP = tempfile.gettempdir()

GW170817 = 1187008882.43


def _photo():
    """Synthetic non-square RGBA photo: transparent top third (-> white), dark bottom, a coloured gradient between."""
    from PIL import Image
    a = np.zeros((210, 198, 4), np.uint8)
    a[..., 0] = np.linspace(0, 255, 198)[None].astype(np.uint8); a[..., 1] = np.linspace(255, 0, 210)[:, None].astype(np.uint8)
    a[..., 3] = 255; a[:70, :, 3] = 0; a[-40:, :, :3] = 10
    p = os.path.join(TMP, "gwarhol_photo.png")
    Image.fromarray(a, "RGBA").save(p)
    return p


def check_image():
    """RGBA non-square photo -> (3, 128, 128) in [0, 1], upright: its transparent (white) top is the last rows, its dark bottom row 0."""
    from gwarhol.image import load_target
    t = load_target(_photo(), "photo", 128)
    assert t.shape == (3, 128, 128) and t.min() >= 0 and t.max() <= 1
    assert t[:, -4:].mean() > 0.9 and t[:, :4].mean() < 0.1, (t[:, -4:].mean(), t[:, :4].mean())
    g = load_target("images/smiley.png", "drawing", 128)
    assert g.shape == (3, 128, 128) and (g[0] == g[2]).all()


def check_local_data():
    from gwarhol.data import strain
    for det in ("H1", "L1"):
        ts, src = strain(det, GW170817 - 300, GW170817 + 100)
        assert ts.sample_rate.value == 4096 and abs(ts.duration.value - 400) <= 1 and "local" in src, (det, src)


def check_qmap_noise():
    """White Gaussian noise: colours in [0, 1], 128 x 128, noise median near the measured 0.33 (max of 4 x 5 fine pixels)."""
    from gwpy.timeseries import TimeSeries
    from gwarhol.qtransform import colour_map
    ts = TimeSeries(np.random.default_rng(0).normal(size=600 * 4096), t0=0, sample_rate=4096)
    c = colour_map(ts, 284, 316, {"q": 64, "frange": [35, 512], "pixels": 128, "emax": 25})
    assert c.shape == (128, 128) and c.min() >= 0 and c.max() <= 1 and 0.15 < np.median(c) < 0.45, (c.shape, np.median(c))


def _src(n=128):
    return np.random.default_rng(1).random((3, n, n)).astype(np.float32)


def check_solve_identity():
    """src = tgt: every pixel stays in place in every channel (cost-0 pairs must not vanish from the sparse matrix)."""
    from gwarhol.solve import solve_channels
    s = _src()
    assert all((p == np.arange(128 ** 2)).all() for p in solve_channels(s, s, 0.001))


def check_solve_permutation():
    from gwarhol.image import load_target
    from gwarhol.solve import apply, solve_channels
    s, t = _src(), load_target(_photo(), "photo", 128)
    perms = solve_channels(s, t, 0.001)
    assert all((np.bincount(p, minlength=128 ** 2) == 1).all() for p in perms)
    assert all(np.array_equal(np.sort(apply(s, perms)[c].ravel()), np.sort(s[c].ravel())) for c in range(3))


def check_sort_optimal():
    """lambda = 0: the per-channel sort reaches the dense Hungarian optimum (32 x 32)."""
    from scipy.optimize import linear_sum_assignment
    from gwarhol.image import load_target
    from gwarhol.solve import apply, solve_channels
    s, t = _src(32), load_target(_photo(), "photo", 32)
    out = apply(s, solve_channels(s, t, 0.0))
    for c in range(3):
        cost = (s[c].ravel()[None] - t[c].ravel()[:, None]) ** 2
        r, k = linear_sum_assignment(cost)
        assert abs(((out[c] - t[c]) ** 2).sum() - cost[r, k].sum()) < 1e-4


def check_animation():
    """First frame = the source, last flight frame = the output (row 0 shown at the bottom, SCALE px per pixel)."""
    from gwarhol.animate import SCALE, frames
    from gwarhol.solve import apply
    rng = np.random.default_rng(0)
    s, perms = _src(16), [rng.permutation(256) for _ in range(3)]
    f = frames(s, perms)
    up = lambda x: np.repeat(np.repeat((x.transpose(1, 2, 0)[::-1] * 255).round().astype(np.uint8), SCALE, 0), SCALE, 1)
    assert (f[0] == up(s)).all() and (f[-1] == up(apply(s, perms))).all()


def check_outputs(out_dir=None):
    """Every saved permutation of a run is a permutation (each source pixel used exactly once, per channel)."""
    import glob
    files = glob.glob(f"{out_dir}/perms_*.npz" if out_dir else "results/*/perms_*.npz")
    assert files
    for f in files:
        z = np.load(f)
        assert all((np.bincount(z[k], minlength=z[k].size) == 1).all() for k in z.files), f


def _yaml(tmp, text):
    open(tmp, "w").write(text)
    return tmp


BASE = """
input: {image: images/smiley.png, kind: drawing}
output_dir: /tmp/x
data: {detectors: [H1], source: event, event_gps: 1.18700888243e9, window: [-28, 4]}
transform: {q: 64, frange: [35, 512], pixels: 128, emax: 2.5e1}
rearrange: {lambda: [1e-3, 0.0005]}
"""


def check_config_floats():
    """Scientific notation in the YAML gives floats (PyYAML reads 1e-3 as a string)."""
    from gwarhol.config import load_config
    c = load_config(_yaml(os.path.join(TMP, "gwarhol_c1.yaml"), BASE))
    assert c["rearrange"]["lambda"] == [0.001, 0.0005] and c["transform"]["emax"] == 25.0 and c["data"]["event_gps"] == 1187008882.43


def check_config_window():
    """An event window that is not pixels x 0.25 s, or an interval shorter than one window, is refused with a plain message."""
    from gwarhol.config import load_config
    for bad, word in ((BASE.replace("window: [-28, 4]", "window: [-60, 4]"), "window"),
                      (BASE.replace("source: event, event_gps: 1.18700888243e9, window: [-28, 4]", "source: interval, interval: [1187008800, 1187008820]"), "interval")):
        try:
            load_config(_yaml(os.path.join(TMP, "gwarhol_c2.yaml"), bad))
        except ValueError as e:
            assert word in str(e), e
        else:
            raise AssertionError(f"accepted a bad {word}")


def check_nonfinite_strain():
    from gwpy.timeseries import TimeSeries
    from gwarhol.data import finite
    x = np.ones(4096 * 4); x[100] = np.nan
    try:
        finite(TimeSeries(x, t0=0, sample_rate=4096), "V1", 0, 4)
    except ValueError as e:
        assert "V1" in str(e)
    else:
        raise AssertionError("NaN strain accepted")


def check_exif():
    """A photo stored sideways with EXIF orientation 6 (rotate 90 degrees clockwise to view) loads upright."""
    from PIL import Image
    from gwarhol.image import load_target
    a = np.zeros((64, 64, 3), np.uint8); a[:, :8] = 255                       # stored: white column on the left
    ex = Image.Exif(); ex[0x0112] = 6
    p = os.path.join(TMP, "gwarhol_exif.jpg")
    Image.fromarray(a).save(p, exif=ex)
    t = load_target(p, "photo", 64)                                            # viewed: white band on top = last rows
    assert t[:, -4:].mean() > 0.8 and t[:, :4].mean() < 0.2, (t[:, -4:].mean(), t[:, :4].mean())


def check_joint():
    """Joint mode: one permutation shared by the three channels (each output pixel is a real (H1, L1, V1) triple); src = tgt stays put;
    at 32 x 32 with a radius covering the grid it reaches the dense 3D optimum."""
    from scipy.optimize import linear_sum_assignment
    from gwarhol.image import load_target
    from gwarhol import solve
    from gwarhol.solve import apply, solve_joint
    k0, solve.CANDIDATES_K = solve.CANDIDATES_K, 10 ** 9              # exactness of the joint cost; pruning: check_pruned_match
    s, t = _src(32), load_target(_photo(), "photo", 32)
    assert (solve_joint(s, s, 0.001)[0] == np.arange(32 ** 2)).all()
    perms = solve_joint(s, t, 0.001)
    assert len(perms) == 3 and perms[0] is perms[1] and (np.bincount(perms[0], minlength=32 ** 2) == 1).all()
    yy, xx = np.divmod(np.arange(32 ** 2), 32)
    d2 = (yy[:, None] - yy[None]) ** 2 + (xx[:, None] - xx[None]) ** 2
    cost = ((t.reshape(3, -1).T[:, None] - s.reshape(3, -1).T[None]) ** 2).sum(-1) + (0.001 * d2) ** 2     # (q, p)
    r, k = linear_sum_assignment(cost)
    got = cost[np.arange(32 ** 2), perms[0]].sum()
    assert got <= cost[r, k].sum() * (1 + 1e-4), (got, cost[r, k].sum())
    solve.CANDIDATES_K = k0


def check_drawing_fill_pad():
    """Tall RGBA drawing, white strokes on transparency: with fill black the strokes are bright, and padding (not cropping) keeps the
    strokes at the very top and bottom of the drawing."""
    from PIL import Image
    from gwarhol.image import load_target
    a = np.zeros((300, 100, 4), np.uint8)
    a[:10, :, :] = 255; a[-10:, :, :] = 255                                   # white opaque bars at the top and bottom, rest transparent
    p = os.path.join(TMP, "gwarhol_tall.png")
    Image.fromarray(a, "RGBA").save(p)
    t = load_target(p, "drawing", 60, fill="black")
    rows = t[0].mean(1)
    assert rows[:3].max() > 0.3 and rows[-3:].max() > 0.3, rows.round(2)            # both bars kept (a centre crop removes them)
    assert t[0][:, :5].max() < 0.05 and t[0][:, -5:].max() < 0.05                   # padded left and right with the black fill


def check_sort_ties_random():
    """lambda = 0 on a drawing: the background (one tied target value) gets its pixels in random order, not in reading order (which
    paints a smooth bottom-to-top gradient)."""
    from gwarhol.image import load_target
    from gwarhol.solve import apply, solve_channels
    t = load_target("images/smiley.png", "drawing", 128)
    out = apply(_src(), solve_channels(_src(), t, 0.0))
    bg = t[0] < 0.01
    rows = np.broadcast_to(np.arange(128)[:, None], (128, 128))[bg]
    assert abs(np.corrcoef(rows, out[0][bg])[0, 1]) < 0.1, np.corrcoef(rows, out[0][bg])[0, 1]


S_CFG = {"chirp_z": 6.0, "ridge_low": 3.0, "ridge_high": 6.0, "min_pixels": 50, "angle_step": 15, "scales": [1.0, 1.25, 1.5], "lambda_object": 0.1,
         "object_radius": 2, "deform": 0, "chirps": 1}


def _track_image(tc=25.0, a=135.0):
    """Noise 0.3 +- 0.05 with a CBC track f = a tau^(-3/8) painted at 0.9 (log 35-512 Hz, 0.25 s columns)."""
    from gwarhol.structures import track
    src = np.clip(0.3 + 0.05 * np.random.default_rng(2).normal(size=(3, 128, 128)), 0, 1).astype(np.float32)
    rows, cols = track(tc, a, 128, [35, 512])
    src[1, rows, cols] = 0.9
    return src


def check_chirp_track():
    from gwarhol.structures import chirp_track
    z, tc, a, rows, cols = chirp_track(_track_image(), [35, 512])
    assert abs(a / 135 - 1) < 0.1 and abs(tc - 25) < 1 and z > 6, (z, tc, a)


def check_structures_quiet():
    from gwarhol.structures import find_structures
    src = np.clip(0.3 + 0.05 * np.random.default_rng(3).normal(size=(3, 128, 128)), 0, 1).astype(np.float32)
    labels, info = find_structures(src, S_CFG, [35, 512])
    assert labels.max() == 0 and info == [], info


def _object_case(angle_deg):
    """Flat 0.2 source with a bright L-shaped object near (20, 20); target: flat 0.2 with the same L, rotated by angle_deg, near (70, 60)."""
    src = np.full((3, 128, 128), 0.2, np.float32)
    tgt = src.copy()
    L = [(r, 0) for r in range(20)] + [(0, c) for c in range(1, 12)]
    th = np.deg2rad(angle_deg)
    for r, c in L:
        src[:, 20 + r, 20 + c] = 0.9
        rr, cc = np.cos(th) * r - np.sin(th) * c, np.sin(th) * r + np.cos(th) * c
        tgt[:, int(round(70 + rr)), int(round(60 + cc))] = 0.9
    labels = np.zeros((128, 128), int); labels[src[0] > 0.5] = 1
    return src, tgt, labels


def check_place_translation():
    from gwarhol.structures import place
    src, tgt, labels = _object_case(0)
    anchors, tr = place(src, tgt, labels, {**S_CFG, "angle_step": 90, "scales": [1.0]})
    obj = np.flatnonzero(labels.ravel())
    q = np.round(anchors[obj]).astype(int)
    assert (tgt[0][q[:, 0], q[:, 1]] > 0.5).mean() > 0.95, tr
    noise = np.flatnonzero(labels.ravel() == 0)
    assert (anchors[noise] == np.stack(np.divmod(noise, 128), 1)).all()


def check_place_rotation():
    from gwarhol.structures import place
    src, tgt, labels = _object_case(90)
    anchors, tr = place(src, tgt, labels, {**S_CFG, "angle_step": 90, "scales": [1.0]})
    q = np.round(anchors[np.flatnonzero(labels.ravel())]).astype(int)
    assert (tgt[0][q[:, 0], q[:, 1]] > 0.5).mean() > 0.95 and tr[0]["angle_deg"] % 360 == 90, tr


def check_anchored():
    """Anchored assignment: a permutation; structure pixels end within object_radius of their anchors; identity anchors and
    src = tgt keep everything in place."""
    from gwarhol.solve import solve_anchored
    from gwarhol.structures import place
    src, tgt, labels = _object_case(90)
    anchors, _ = place(src, tgt, labels, {**S_CFG, "angle_step": 90, "scales": [1.0]})
    stiff = labels.ravel() > 0
    perm = solve_anchored(src[0], tgt[0], anchors, stiff, 0.001, 0.1, 2)
    assert (np.bincount(perm, minlength=128 ** 2) == 1).all()
    where = np.empty(128 ** 2, int); where[perm] = np.arange(128 ** 2)          # target position of every source pixel
    d = np.hypot(where[stiff] // 128 - anchors[stiff, 0], where[stiff] % 128 - anchors[stiff, 1])
    assert d.max() <= 2 + 1e-9, d.max()
    ident = np.stack(np.divmod(np.arange(128 ** 2), 128), 1).astype(float)
    assert (solve_anchored(src[0], src[0], ident, stiff, 0.001, 0.1, 2) == np.arange(128 ** 2)).all()



def check_config_structures():
    """Structures mode: defaults filled in for the structure parameters; lambda = 0 accepted (noise sorted, solve_anchored)."""
    from gwarhol.config import load_config
    tmp = f"{TMP}/gwarhol_cfg.yaml"
    c = load_config(_yaml(tmp, BASE.replace("lambda: [1e-3, 0.0005]", "lambda: [1e-3], mode: structures")))
    assert c["rearrange"]["structures"]["chirp_z"] == 6.0 and c["rearrange"]["structures"]["scales"] == [1.0, 1.25, 1.5]
    assert load_config(_yaml(tmp, BASE.replace("lambda: [1e-3, 0.0005]", "lambda: [0], mode: structures")))["rearrange"]["lambda"] == [0]



def check_anchored_sort():
    """lambda = 0 for noise: structure pixels within object_radius of their anchors, the noise is the exact sort into the free places
    (noise values increase with target values)."""
    from gwarhol.solve import solve_anchored
    from gwarhol.structures import place
    src, tgt, labels = _object_case(90)
    src = src + np.random.default_rng(1).random(src.shape).astype(np.float32) * 0.1
    tgt = tgt + np.random.default_rng(2).random(tgt.shape).astype(np.float32) * 0.1
    anchors, _ = place(src, tgt, labels, {**S_CFG, "angle_step": 90, "scales": [1.0]})
    stiff = labels.ravel() > 0
    perm = solve_anchored(src[0], tgt[0], anchors, stiff, 0, 0.1, 2)
    assert (np.bincount(perm, minlength=128 ** 2) == 1).all()
    where = np.empty(128 ** 2, int); where[perm] = np.arange(128 ** 2)
    assert np.hypot(where[stiff] // 128 - anchors[stiff, 0], where[stiff] % 128 - anchors[stiff, 1]).max() <= 2 + 1e-9
    q = where[~stiff]
    s_, t_ = src[0].ravel()[~stiff], tgt[0].ravel()[q]
    assert (np.diff(s_[np.lexsort((s_, t_))]) >= 0).all()             # lexsort: some target values tie in float32



def check_ridge_glitch():
    """A faint thin glitch (0.5, under any plain colour threshold that the noise does not cross) is found by the Sato ridge filter."""
    from gwarhol.structures import find_structures
    src = np.clip(0.3 + 0.05 * np.random.default_rng(3).normal(size=(3, 128, 128)), 0, 1).astype(np.float32)
    src[1, 30:90, 100:102] = 0.5
    labels, info = find_structures(src, S_CFG, [35, 512])
    g = labels[30:90, 100:102]
    assert [i["kind"] for i in info] == ["blob"] and (g > 0).mean() > 0.8, info


def check_animation_blocks():
    """Structures fly as rigid blocks: half-way through a block's flight, the distances between its pixels are those of the source
    (up to the 2 px each pixel may land from its anchor, and rounding); first frame = source, last = output."""
    from gwarhol.animate import frames, positions
    from gwarhol.solve import apply, solve_anchored
    from gwarhol.structures import place
    src, tgt, labels = _object_case(90)
    anchors, tr = place(src, tgt, labels, {**S_CFG, "angle_step": 90, "scales": [1.0]})
    perms = [solve_anchored(src[k], tgt[k], anchors, labels.ravel() > 0, 0, 0.1, 2) for k in range(3)]
    blocks = (labels.ravel(), tr)
    f = frames(src, perms, blocks)
    assert (f[0][::4, ::4] == (src.transpose(1, 2, 0)[::-1] * 255).round().astype(np.uint8)).all()
    assert (f[-1][::4, ::4] == (apply(src, perms).transpose(1, 2, 0)[::-1] * 255).round().astype(np.uint8)).all()
    obj = np.flatnonzero(labels.ravel())
    pos = positions(perms[0], 128, blocks, 0.5, 1)                   # (n^2, 2) source-pixel positions half-way through block 1
    d = lambda x: np.hypot(*(x[:, None, :] - x[None, :, :]).transpose(2, 0, 1))
    orig = np.stack(np.divmod(obj, 128), 1).astype(float)
    assert np.abs(d(pos[obj]) - d(orig)).max() <= 4 + 1e-9



def check_deform_contour():
    """deform = 1: a straight bar is bent along the target's main contour (a ring), unbroken: its pixels land on the ring, and
    consecutive pixels of its centre line stay neighbours."""
    from gwarhol.structures import place
    src = np.full((3, 128, 128), 0.2, np.float32)
    src[:, 20:80, 20:23] = 0.9
    yy, xx = np.mgrid[:128, :128]
    tgt = np.where(np.abs(np.hypot(yy - 64, xx - 64) - 30) < 2, 0.9, 0.2).astype(np.float32)[None].repeat(3, 0)
    labels = (src[0] > 0.5).astype(int)
    anchors, tr = place(src, tgt, labels, {**S_CFG, "deform": 1})
    assert tr[0]["move"] == "deformed", tr
    obj = np.flatnonzero(labels.ravel())
    q = np.round(anchors[obj]).astype(int)
    assert (tgt[0][q[:, 0], q[:, 1]] > 0.5).mean() > 0.9
    mid = np.arange(20, 80) * 128 + 21                               # the bar's centre column, in order
    assert np.hypot(*np.diff(anchors[mid], axis=0).T).max() <= 2, np.hypot(*np.diff(anchors[mid], axis=0).T).max()


def check_animation_together():
    """The structures fly together (overlapping flights), not one at a time."""
    from gwarhol.animate import block_times
    t = block_times(3)
    assert all(t[k + 1][0] < t[k][1] for k in range(2)), t



def check_gwosc_cache():
    """A cached download covering the span is read back (sliced, no network) and named as the source."""
    from gwpy.timeseries import TimeSeries
    from gwarhol import data
    data.CACHE = f"{TMP}/gwarhol_cache"
    os.makedirs(data.CACHE, exist_ok=True)
    x = np.arange(100 * 4096, dtype=float)
    TimeSeries(x, t0=1000, sample_rate=4096).write(f"{data.CACHE}/X1_1000-1100.hdf5", path="strain", overwrite=True)
    ts, src = data.strain("X1", 1010.2, 1019.5)
    assert "cache" in src and ts.t0.value == 1010 and len(ts) == 10 * 4096 and ts.value[0] == 10 * 4096, (src, ts.t0)



def check_pruned_match():
    """Matching on the k cheapest candidates per source and per target: a permutation, at the full optimum when k covers every
    candidate, near it when k is small; an infeasible pruning falls back to the full candidate list."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    from gwarhol.solve import _match
    rng = np.random.default_rng(4)
    n = 24
    q = np.repeat(np.arange(n * n), 40)
    off = np.concatenate([np.r_[0, rng.choice(np.r_[-60:0, 1:61], 39, replace=False)] for _ in range(n * n)])
    p = (q + off) % (n * n)                                          # distinct candidates, identity among them: feasible
    w = rng.integers(1, 10 ** 6, q.size)
    cost = lambda perm: csr_matrix((w, (q, p)), shape=(n * n, n * n))[np.arange(n * n), perm].sum()
    full = cost(min_weight_full_bipartite_matching(csr_matrix((w, (q, p)), shape=(n * n, n * n)))[1])
    for k, tol in ((10 ** 6, 0), (16, 0.05)):
        perm = _match(q, p, w, n * n, k)
        assert (np.bincount(perm, minlength=n * n) == 1).all() and cost(perm) <= full * (1 + tol), (k, cost(perm), full)
    q2, p2 = np.array([0, 1, 1]), np.array([0, 0, 1])                 # k = 1 keeps (0, 0) and (1, 0): no perfect matching
    assert (_match(q2, p2, np.array([1, 1, 5]), 2, 1) == [0, 1]).all()



def check_equalise():
    """Histogram equalisation per detector: colours uniform on (0, 1) in every channel (no colour cast, the full colour range used),
    ranks kept (same permutation problem), an empty channel left empty."""
    from gwarhol.qtransform import equalise
    rng = np.random.default_rng(5)
    c = np.stack([0.2 + 0.1 * rng.random((128, 128)), 0.3 + 0.3 * rng.random((128, 128)) ** 3, np.zeros((128, 128))]).astype(np.float32)
    e = equalise(c)
    for k in range(2):
        assert np.allclose(np.sort(e[k].ravel()), (np.arange(128 ** 2) + 0.5) / 128 ** 2, atol=1e-6)
        assert (np.diff(e[k].ravel()[np.argsort(c[k].ravel(), kind="stable")]) >= 0).all()   # monotone (ties by position)
    assert (e[2] == 0).all()


def check_drawing_no_halo():
    """Drawing: the resampling halo around a stroke is cleared (a value just above the background would outrank the whole background
    in the lambda = 0 sort and draw a ghost line beside every stroke)."""
    from PIL import Image, ImageDraw
    from gwarhol.image import load_target
    im = Image.new("RGB", (512, 512), "black")
    ImageDraw.Draw(im).line([(256, 40), (256, 470)], fill="white", width=12)
    path = f"{TMP}/gwarhol_stroke.png"; im.save(path)
    t = load_target(path, "drawing", 128, "black")[0]
    far = np.abs(np.arange(128) - 64) > 3                             # columns more than 3 px from the stroke
    assert (t[:, far] == 0).all(), t[64, 58:71].round(3)



def check_anchored_crowded():
    """More structure pixels than places within object_radius of their anchors (a tight bend): the radius is widened until a matching
    exists, instead of failing."""
    from gwarhol.solve import solve_anchored
    src = np.random.default_rng(6).random((128, 128)).astype(np.float32)
    stiff = np.zeros(128 * 128, bool); stiff[:40] = True
    anchors = np.stack(np.divmod(np.arange(128 * 128), 128), 1).astype(float)
    anchors[:40] = (64, 64)                                           # 40 pixels, 13 places within 2 px
    perm = solve_anchored(src, src, anchors, stiff, 0, 0.1, 2)
    assert (np.bincount(perm, minlength=128 ** 2) == 1).all()



def check_ml_curves():
    """ML contours of a photo: a dark ellipse on white (no COCO class, so the edge-detector fallback): the first curve follows the
    ellipse's outline; every curve is in the target's frame (row 0 at the bottom)."""
    from PIL import Image, ImageDraw
    from gwarhol.contours import ml_curves
    im = Image.new("RGB", (512, 512), "white")
    ImageDraw.Draw(im).ellipse([96, 160, 416, 352], fill=(60, 30, 20))   # rows 160-352 from the top
    path = f"{TMP}/gwarhol_ellipse.png"; im.save(path)
    cs = ml_curves(path, "photo", 128, "white")
    assert cs, "no curve"
    pts = cs[0][0]
    yy, xx = (127 - pts[:, 0]) * 4 + 2, pts[:, 1] * 4 + 2                # back to 512 px, row 0 at the top
    d = np.abs(np.hypot((yy - 256) / 96, (xx - 256) / 160) - 1) * 96     # ~ px from the ellipse outline (at 512)
    assert np.median(d) < 12 and len(pts) > 100, (np.median(d), len(pts))



def check_deform_too_long():
    """A structure longer than every open curve cannot be bent along one: it moves rigidly instead of failing."""
    from gwarhol.structures import place
    src = np.full((3, 128, 128), 0.2, np.float32)
    src[:, 10:110, 20:23] = 0.9
    labels = (src[0] > 0.5).astype(int)
    short = (np.stack([np.full(30, 60.0), np.arange(40, 70, dtype=float)], 1), False)   # 30 px open curve
    anchors, tr = place(src, src, labels, {**S_CFG, "deform": 1, "angle_step": 90, "scales": [1.0]}, [short])
    assert tr[0]["move"] == "rigid", tr
    mid = (np.stack([np.full(70, 60.0), np.arange(30, 100, dtype=float)], 1), False)    # 70 px: the 100 px bar squeezed to fit
    anchors, tr = place(src, src, labels, {**S_CFG, "deform": 1, "angle_step": 90, "scales": [1.0]}, [mid])
    obj = np.flatnonzero(labels.ravel())
    assert tr[0]["move"] == "deformed" and 25 <= anchors[obj, 1].min() and anchors[obj, 1].max() <= 105, (tr, anchors[obj, 1].min())


def check_ml_curves_components():
    """Edge chaining goes through the largest remaining pieces first, so a small piece does not stop it."""
    from gwarhol.contours import chain
    sk = np.zeros((128, 128), bool)
    sk[5, 5:10] = True                                                # 5 px piece (first in scan order)
    sk[40, 10:100] = True; sk[80, 20:60] = True
    cs = chain(sk)
    assert sorted(len(c) for c, _ in cs) == [40, 90], [len(c) for c, _ in cs]



def check_outline_pieces():
    """A subject touching the image border (a lying figure from edge to edge) gives every inside stretch of its outline as a curve:
    here the top and the bottom edges, not only the longest."""
    from gwarhol.contours import _outline
    fg = np.zeros((128, 128), bool); fg[50:70, :] = True
    pieces = _outline(fg)
    assert len(pieces) == 2 and all(len(c) > 100 and not closed for c, closed in pieces), [len(c) for c, _ in pieces]



def check_mdc_signals():
    """ET MDC window: without signals the strain is NOISE + GLITCH as stored; a signal moved to `at` s from the event adds exactly its
    component's strain from around its MDC merger, times its amplitude factor (needs ~/MDC_ET/mdc2)."""
    from gwarhol.data import mdc_read, mdc_strain
    ev, a, b = 1000043658.99, 1000043600, 1000043700
    base = {"dir": "~/MDC_ET/mdc2", "signals": []}
    x0, src = mdc_strain("ET2", a, b, base, ev)
    assert x0.sample_rate.value == 4096 and x0.t0.value == a and x0.duration.value == b - a and "MDC" in src
    assert np.array_equal(x0.value, mdc_read(base["dir"], "NOISE", "ET2", a, b) + mdc_read(base["dir"], "GLITCH", "ET2", a, b))
    tc, at = 1000016930.3, -17.0
    x1, _ = mdc_strain("ET2", a, b, {**base, "signals": [["BNS", tc, at, 2.0]]}, ev)
    shift = round((ev + at - tc) * 4096)                     # samples
    full = mdc_read(base["dir"], "BNS", "ET2", a - 30 - int(ev + at - tc), b + 30 - int(ev + at - tc))
    s0 = a * 4096 - shift - (a - 30 - int(ev + at - tc)) * 4096
    assert np.allclose(x1.value - x0.value, 2.0 * full[s0:s0 + (b - a) * 4096], rtol=0, atol=1e-30)
    assert np.abs(x1.value - x0.value).max() > 0



def check_several_chirps():
    """Two CBC tracks (merging at 12 s and 28 s): with chirps: 2 both are found as chirps (labels 1, 2), each on its own track;
    with chirps: 1 only the louder one."""
    from gwarhol.structures import find_structures, track
    src = _track_image(28.0, 135.0)
    r2, c2 = track(12.0, 120.0, 128, [35, 512])
    src[0, r2, c2] = 0.7
    labels, info = find_structures(src, {**S_CFG, "chirps": 2}, [35, 512])
    chirps = [i for i in info if i["kind"] == "chirp"]
    assert [i["label"] for i in chirps] == [1, 2] and sorted(round(i["t_c_s"]) for i in chirps) == [12, 28], info
    assert (labels[r2, c2] > 0).mean() > 0.9 and len(set(labels[r2, c2][labels[r2, c2] > 0])) == 1, info
    labels, info = find_structures(src, {**S_CFG, "chirps": 1}, [35, 512])
    assert [round(i["t_c_s"]) for i in info if i["kind"] == "chirp"] == [28], info


def _m_cfg():
    """The modelled mode's defaults at 0.0625 s per pixel, whatever they become, and what run() adds to them."""
    from gwarhol.config import MODELLED
    return {**MODELLED, "dt": 0.0625, "piece_px": 8, "rows": 128 / np.log(512 / 35)}


def _pieces():
    """A closed circle (every slope, turning points) of radius 25 px and a slanted line."""
    from gwarhol.modelled import cut
    u = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    return cut([(np.c_[75 + 25 * np.sin(u), 64 + 25 * np.cos(u)], True), (np.c_[np.linspace(15, 40, 30), np.linspace(30, 60, 30)], False)],
               _m_cfg(), 128, [35, 512])


def check_modelled_nodes():
    """The approximant gives back every node exactly, and between two nodes stays between them (spline in lam)."""
    from gwarhol.approximant import track
    for nodes, _ in _pieces():
        for i, p in enumerate(nodes):
            assert np.array_equal(track(nodes, i), np.c_[p[:, 0], np.exp(p[:, 1])])
        near = track(nodes, 1 + 1e-5)
        assert np.abs(near - track(nodes, 1)).max() < 1e-2, "the spline does not go through its nodes"


def check_modelled_track():
    """The spectrogram of every template is bright on its contour, at fixed q and at the q adapted to the piece: 90 % of the track above
    half the mean track level, the brightest pixel within 3 px. The adapted q makes flat pieces thinner than q = 16 does."""
    from scipy.ndimage import maximum_filter
    from gwarhol.modelled import distance, picture, pixels
    m, width = _m_cfg(), {}
    for q in (16.0, 0.0):
        for c, (nodes, cols) in enumerate(_pieces()):
            for i in range(0, len(nodes), 3):
                trig = {"curve": 0, "lam": i, "dlnf": 0.0, "stretch": 1.0, "column": cols[i]}
                a, tr = picture(trig, [(nodes, cols)], m, 128, [35, 512], q)
                p = pixels(trig, [(nodes, cols)], m, 128, [35, 512])
                d = distance(p, 128)
                on = maximum_filter(a, 3)[d < 0.75]                    # the tiles can be thinner than a pixel
                assert (on > 0.5 * on.mean()).mean() > 0.9, (q, c, i, on / on.mean())
                assert d.ravel()[a.argmax()] < 3, (q, c, i, d.ravel()[a.argmax()])
                if np.ptp(p[:, 0]) < 2:
                    width[q] = np.sqrt((a ** 2 * d ** 2).sum() / (a ** 2).sum())
    assert width[0.0] < 0.6 * width[16.0], width


def check_modelled_noise():
    """White noise has the same level at every frequency, with the median at 1, whatever the q."""
    from gwarhol.approximant import track
    from gwarhol.modelled import amplitude, tiles
    m, (nodes, _) = _m_cfg(), _pieces()[0]
    y = np.random.default_rng(0).normal(size=40 * 4096)
    for i in (0, 5, 10):
        a = amplitude((y, 0.0, 4096.0), 12.0, m, 128, [35, 512], tiles(track(nodes, i), m, 128, [35, 512], 0.0))
        assert a.shape == (128, 128) and np.isfinite(a).all() and 0.8 < np.median(a) < 1.3, np.median(a)
        assert np.ptp(np.median(a.reshape(8, 16 * 128), 1)) < 0.35, np.median(a.reshape(8, 16 * 128), 1)


def check_trace_lines():
    """Two lines that cross and a circle: three curves, each whole (the crossing does not cut the lines), the circle closed."""
    from skimage.draw import circle_perimeter, line
    from scipy.ndimage import binary_dilation
    from gwarhol.contours import trace
    e = np.zeros((256, 256))
    e[line(20, 20, 140, 150)] = 1; e[line(140, 30, 30, 160)] = 1; e[circle_perimeter(190, 190, 40)] = 1
    lines = sorted(trace(binary_dilation(e > 0, iterations=1).astype(float), 0.5), key=lambda x: -len(x[0]))
    big = [(c, closed) for c, closed in lines if len(c) > 30]
    assert len(big) == 3, [len(c) for c, _ in lines]
    assert sorted(closed for _, closed in big) == [False, False, True]
    for c, closed in big:
        if not closed:
            assert np.hypot(*(c[0] - c[-1])) > 160, (c[0], c[-1])


def check_silhouette():
    """Black on white, 4:3: a disc gives a closed curve on its border, a bar cut by the bottom an open one; neither the padding nor the
    image's sides are lines, whatever the polarity. A uniform image with noise has no line."""
    from PIL import Image
    from gwarhol.contours import silhouette_curves
    p, (y, x) = os.path.join(TMP, "gwarhol_silhouette.png"), np.mgrid[:360, :480]
    dark = (np.hypot(y - 120, x - 130) < 60) | ((abs(x - 350) < 40) & (y > 150))
    for a in (dark, ~dark):
        Image.fromarray(np.where(a, 0, 255).astype(np.uint8)).save(p)
        curves = silhouette_curves(p, "drawing", 128, "black", _m_cfg())
        assert [closed for _, closed in curves] == [False, True], [(len(c), closed) for c, closed in curves]
        bar, disc = curves[0][0], curves[1][0]
        r = np.hypot(disc[:, 0] - (127.5 - 180.5 * 128 / 480), disc[:, 1] - (130.5 * 128 / 480 - 0.5))      # 60 px of padding above
        assert np.abs(r - 16).max() < 0.5, (r.min(), r.max())
        assert abs(bar[:, 0].min() - 16) < 1 and abs(np.ptp(bar[:, 1]) - 80 * 128 / 480) < 0.5, (bar.min(0), bar.max(0))
    Image.fromarray(np.random.default_rng(0).integers(0, 8, (360, 480), np.uint8)).save(p)
    assert silhouette_curves(p, "drawing", 128, "black", _m_cfg()) == []


def check_reconstruction_gif():
    """One frame per trigger; the last one is the final mosaic, the first one the first trigger's spectrogram everywhere."""
    from PIL import Image
    from gwarhol.modelled import mosaic
    from gwarhol.modelled_figures import PANEL, reconstruction
    rng, n = np.random.default_rng(0), 32
    maps, yy = [rng.random((n, n)) for _ in range(5)], np.mgrid[:n, :n][0]
    dists = [np.abs(yy - 6.0 * k) for k in range(5)]
    trig = [{"detector": "H1", "gps": 1.0, "snr": 5.0, "likeness": 0.1 * k} for k in range(5)]
    res = {"triggers": trig, "maps": maps, "dists": dists, "tracks": [np.array([[6.0 * k, 3.0]]) for k in range(5)],
           "image": mosaic(maps, dists, [0] * 5, 4.0, n)}
    cfg = {"rearrange": {"modelled": {"blend_px": 4.0}}, "transform": {"pixels": n}, "data": {"detectors": ["H1", "L1", "V1"]}}
    p = os.path.join(TMP, "gwarhol_rec.gif")
    reconstruction(cfg, res, p)
    g = Image.open(p)
    assert g.n_frames == 5
    for frame, want in ((0, maps[0]), (4, res["image"][0])):
        g.seek(frame)
        red = np.asarray(g.convert("RGB"))[44:44 + PANEL, 32 + PANEL:32 + 2 * PANEL, 0]
        red = red.reshape(n, PANEL // n, n, PANEL // n).mean((1, 3))[::-1] / 255
        assert np.corrcoef(red.ravel(), np.clip(want / np.quantile(res["image"].max(0), 0.995), 0, 1).ravel())[0, 1] > 0.98


def check_modelled_search():
    """pycbc_inspiral end to end: a node's waveform injected at SNR 20 in coloured Gaussian noise is the loudest trigger, on that node (or a
    neighbour, half the same contour), at its time, and the chi-squared accepts it."""
    from gwpy.timeseries import TimeSeries
    from gwarhol.approximant import tile_q, track, whitened
    from gwarhol.modelled import candidates, search, triggers, write_bank
    m, fs, T, tc, node = _m_cfg(), 4096, 256, 131.3, 7
    pieces = _pieces()
    tr = track(pieces[0][0], node)
    x, t0 = whitened(tr, tile_q(tr[:, 1], tr, m["dt"], m["rows"], m["tile_stretch"]), fs)
    y = np.random.default_rng(0).normal(size=T * fs)
    k = int(round((tc + t0) * fs)); y[k:k + len(x)] += 20 * x          # unit-variance noise, unit-norm x: optimal SNR 20
    f = np.fft.rfftfreq(len(y), 1 / fs)
    y = np.fft.irfft(np.fft.rfft(y) * (1 + (60 / np.maximum(f, 10)) ** 4), len(y)) * 1e-23
    with tempfile.TemporaryDirectory() as d:
        bank = write_bank(f"{d}/bank.hdf", pieces, m, 128, [35, 512])
        proc, out = search("X", TimeSeries(y, t0=1000, sample_rate=fs), 1008, 1000 + T - 8, pieces, f"{d}/bank.hdf", m, 0.0, d)
        assert proc.wait() == 0, open(f"{d}/X.log").read()[-1500:]
        t = triggers(out)
    top = max((c for n in candidates([(0, t)], bank, pieces, 3) for c in n), key=lambda c: c["rank"])
    assert abs(top["snr"] - 20) < 3 and abs(top["node"] - node) <= 1 and abs(top["gps"] - 1000 - tc) < 0.1 and top["chisq"] < 3, top


def check_fast_fft():
    """The inverse FFT of the search (Accelerate on a Mac, else PyCBC's own) is numpy's, unnormalised, also when not a power of two."""
    from pycbc.fft import npfft
    from pycbc.types import Array
    from gwarhol.approximant import fast_fft
    old = npfft.numpy, npfft.IFFT.execute
    fast_fft()
    try:
        for n in (2 ** 12, 2 ** 18, 3000):
            x = np.random.default_rng(0).normal(size=(2, n))
            x, out = Array((x[0] + 1j * x[1]).astype(np.complex64)), Array(np.zeros(n, np.complex64))
            npfft.IFFT(x, out).execute()
            want = np.fft.ifft(x.numpy().astype(complex)) * n
            assert np.abs(out.numpy() - want).max() < 1e-5 * np.abs(want).max(), n
    finally:
        npfft.numpy, npfft.IFFT.execute = old


def check_modelled_scan():
    """Two images searched together get the triggers and the bank each has when searched alone."""
    from unittest.mock import patch
    from gwpy.timeseries import TimeSeries
    from gwarhol.modelled import scan
    ts = TimeSeries(np.random.default_rng(0).normal(size=256 * 4096) * 1e-23, t0=1000, sample_rate=4096)
    a, b = _pieces()[:1], _pieces()[1:]
    with tempfile.TemporaryDirectory() as d, patch("gwarhol.data.strain", lambda *x: (ts, "noise")), \
            patch("gwarhol.data.valid_segments", lambda *x: [(1000, 1256)]):
        cfg = {"rearrange": {"modelled": _m_cfg()}, "transform": {"pixels": 128, "frange": [35, 512], "q": 0.0},
               "data": {"detectors": ["H1"]}, "output_dir": d}
        both = scan(cfg, [a, b], 1016, 1240)[0]
        for image, (bank, trigs) in zip((a, b), both):
            alone, t = scan(cfg, [image], 1016, 1240)[0][0]
            assert np.array_equal(bank, alone) and len(t[0][1]["time"]) > 0
            assert all(np.array_equal(trigs[0][1][k], v) for k, v in t[0][1].items()), "not the triggers of the image alone"


def check_modelled_matches():
    """Match: 1 with itself delayed and phase-shifted, 0 between far frequencies, in between for a small frequency offset."""
    from gwarhol.modelled_figures import matches
    t = np.arange(1024) / 2048
    w = lambda f, ph, t0: (lambda x: x / np.sqrt((x ** 2).sum()))(np.exp(-((t - t0) / 0.05) ** 2) * np.cos(2 * np.pi * f * t + ph))
    z = matches([w(100, 0, 0.25), w(100, 1.3, 0.3), w(250, 0, 0.25), w(103, 0, 0.25)])
    assert z[0, 1] > 0.99 and z[0, 2] < 0.01 and 0.5 < z[0, 3] < 0.97 and np.allclose(z, z.T), z
    assert abs(z[0, 3] - np.exp(-(np.pi * 3 * 0.05) ** 2 / 2)) < 0.02, z[0, 3]       # two Gaussian packets


def check_gaussian_quantiles():
    """The SNR of Gaussian noise (two phases) above the threshold lies on the expected quantiles."""
    from gwarhol.modelled_figures import gaussian_quantiles
    r = np.hypot(*np.random.default_rng(0).normal(size=(2, 10 ** 7)))
    r = np.sort(r[r > 3.5])
    e = gaussian_quantiles(len(r), 3.5)
    assert np.abs(r - e)[:-20].max() < 0.05, np.abs(r - e)[:-20].max()


def check_modelled_fit():
    """The fit drawn in fits.png: a template of SNR 30 added to white noise, upside down, is found again: the fit is the injected waveform,
    sign included, and the residual is at the noise level."""
    from gwarhol.approximant import tile_q, track, whitened
    from gwarhol.modelled_figures import fit
    m, fs, pieces = _m_cfg(), 4096, _pieces()
    tr = track(pieces[0][0], 3)
    x, t0 = whitened(tr, tile_q(tr[:, 1], tr, m["dt"], m["rows"], m["tile_stretch"]), fs)
    y = np.random.default_rng(0).normal(size=20 * fs)
    k = int(round((10 + t0) * fs)); y[k:k + len(x)] -= 30 * x
    res = {"pieces": pieces, "stretches": [("H1", 0.0, 20.0, (y, 0.0, float(fs)))]}
    cfg = {"rearrange": {"modelled": m}, "transform": {"q": 0.0}}
    tt, d, h = fit({"curve": 0, "lam": 3.0, "dlnf": 0.0, "stretch": 1.0, "stretch_index": 0, "gps": 10.0}, res, cfg)
    truth = -30 * np.interp(tt, t0 + np.arange(len(x)) / fs, x)
    assert np.corrcoef(h, truth)[0, 1] > 0.98, np.corrcoef(h, truth)[0, 1]
    assert 0.7 < (d - h).std() < 1.3, (d - h).std()


def check_modelled_rows():
    """Some rows of a spectrogram computed alone are those of the whole."""
    from gwarhol.modelled import amplitude
    m, w = _m_cfg(), (np.random.default_rng(0).normal(size=30 * 4096), 0.0, 4096.0)
    q = np.linspace(20, 90, 128)
    full = amplitude(w, 12.0, m, 128, [35, 512], q)
    assert np.allclose(full[30:50], amplitude(w, 12.0, m, 128, [35, 512], q, rows=slice(30, 50)))


def check_outputs_switch():
    """outputs: all on by default, false switches one off, anything else is refused; the mode must be the command's."""
    import tempfile
    from gwarhol.config import OUTPUTS, load_config
    tmp = tempfile.mkdtemp() + "/c.yaml"
    assert load_config(_yaml(tmp, BASE))["outputs"] == dict.fromkeys(OUTPUTS["structure"], True)
    on = load_config(_yaml(tmp, BASE + "outputs: {animation: false}\n"), "structure")["outputs"]
    assert not on["animation"] and sum(on.values()) == len(on) - 1
    for text, command in ((BASE + "outputs: {templates: false}\n", None), (BASE + "outputs: {source: 3}\n", None), (BASE.replace("{lambda", "{mode: joint, lambda"), "modelled")):
        try:
            load_config(_yaml(tmp, text), command)
        except ValueError:
            continue
        raise AssertionError(f"accepted: {text[-30:]} {command}")


def check_cli():
    """GWarhol structure | modelled | unmodelled: --skip adds to the YAML's outputs, the wrong command and an unknown output are usage errors."""
    import tempfile
    from unittest import mock
    from typer.testing import CliRunner
    from gwarhol._cli import app
    tmp = _yaml(tempfile.mkdtemp() + "/c.yaml", BASE.replace("{lambda", "{mode: joint, lambda") + "outputs: {source: false}\n")
    go = lambda *a: CliRunner().invoke(app, list(a)).exit_code
    with mock.patch("gwarhol.rearrange.main") as run:
        assert go("structure", tmp, "--skip", "animation", "--skip", "target") == 0
        assert [k for k, v in run.call_args[0][0]["outputs"].items() if not v] == ["animation", "source", "target"]
        run.reset_mock()
        assert go("modelled", tmp) == go("structure", tmp, "--skip", "templates") == go("structure", "/nowhere.yaml") == 2
        assert go("structure", "examples/jhon_rod/config_series.yaml") == 2 and not run.called
    with mock.patch("gwarhol.series.main") as run:
        assert go("unmodelled", "examples/jhon_rod/config_series.yaml", "--skip", "pieces") == 0
        assert [k for k, v in run.call_args[0][0]["outputs"].items() if not v] == ["pieces"]
        assert go("unmodelled", tmp) == go("unmodelled", "examples/jhon_rod/config_series.yaml", "--skip", "animation") == 2


def check_waveforms():
    """waveforms.png draws every template of the bank once, for any bank: a single template, shifts and stretches."""
    import os, tempfile
    from unittest import mock
    from gwarhol import modelled_figures as figures
    from gwarhol.modelled import write_bank
    tmp, pieces = tempfile.mkdtemp(), _pieces()
    for extra, some in (({}, [(pieces[0][0][:1], pieces[0][1][:1])]), ({"shifts_px": [-1, 0, 1], "stretches": [0.9, 1.1]}, pieces)):
        m = {**_m_cfg(), **extra}
        bank = write_bank(tmp + "/b.hdf", some, m, 128, [35, 512])
        cfg = {"rearrange": {"modelled": m}, "transform": {"q": 0.0, "frange": [35, 512], "pixels": 128}}
        with mock.patch.object(figures, "_waveform", wraps=figures._waveform) as w:
            figures.waveforms(cfg, {"bank": bank, "pieces": some}, tmp + "/w.png")
        assert w.call_count == len(bank) and os.path.getsize(tmp + "/w.png") > 5000


def check_dry_run():
    """--dry-run contours | templates: their figures only, in dry_run/, no strain read and no search started."""
    import os, tempfile
    from unittest import mock
    from typer.testing import CliRunner
    from gwarhol._cli import app
    out = tempfile.mkdtemp()
    text = open("examples/jhon_rod/config_modelled.yaml").read().replace("examples/jhon_rod/output_modelled", out + "/o")
    tmp = _yaml(out + "/c.yaml", text)
    files = {"contours": ["contours.png"], "templates": ["bank.hdf", "contours.png", "ideal.png", "templates.png", "waveforms.png"]}
    with mock.patch("gwarhol.data.strain") as read, mock.patch("gwarhol.data.valid_segments") as ask, mock.patch("subprocess.Popen") as start:
        for stop, names in files.items():
            r = CliRunner().invoke(app, ["modelled", tmp, "--dry-run", stop, "--skip", "match"])
            assert r.exit_code == 0, r.output
            assert os.listdir(out + "/o") == ["dry_run"] and sorted(os.listdir(out + "/o/dry_run")) == names, stop
        assert not (read.called or ask.called or start.called)
    assert CliRunner().invoke(app, ["modelled", tmp, "--dry-run", "nope"]).exit_code == 2


def check_audio():
    """A gliding note with two harmonics, an octave above the band's use: exactly its three partials are followed (within 1 %), and the resynthesis from
    the templates alone, moved back up, has the sound's spectrogram. No strain is read; bad options are refused."""
    from unittest import mock
    from scipy.io import wavfile
    from gwarhol import audio
    from gwarhol.config import load_config
    out, t = tempfile.mkdtemp(), np.arange(3 * 22050) / 22050
    f = 300 * 2 ** (t / 6)                                            # half an octave in 3 s
    x = sum(np.sin(2 * np.pi * k * np.cumsum(f) / 22050) / k for k in (1, 2, 3))
    wavfile.write(out + "/in.wav", 22050, (x / np.abs(x).max() * 30000).astype(np.int16))
    text = open("examples/ode_to_joy/config_audio.yaml").read().replace("examples/ode_to_joy/output_modelled", out + "/o")
    tmp = _yaml(out + "/c.yaml", text.replace("examples/ode_to_joy/input.wav", out + "/in.wav").replace("transpose: 0 ", "transpose: -12 "))
    cfg = load_config(tmp, "modelled")
    m = {**cfg["rearrange"]["modelled"], "rows": 128 / np.log(9)}
    parts, _ = audio.partials(audio.load(out + "/in.wav"), m, [100, 900], 0.5)
    assert len(parts) == 3, len(parts)
    for k, (s, g, _) in enumerate(sorted(parts, key=lambda p: p[1].mean()), 1):
        ok = (s > 0.1) & (s < 2.9)
        assert np.abs(g[ok] / (0.5 * k * 300 * 2 ** (s[ok] / 6)) - 1).max() < 0.01, k
    with mock.patch("gwarhol.data.strain") as read, mock.patch("gwarhol.data.valid_segments") as ask:
        score = audio.dry_run(cfg, "templates")
        assert not (read.called or ask.called)
    assert score[0] > 0.9 and score[1] < 0.7, score
    assert sorted(os.listdir(out + "/o/dry_run")) == ["bank.hdf", "match.png", "partials.png", "resynthesis.wav", "source.wav", "waveforms.png"]
    for good, bad in (("start: 0 ", "kind: drawing\n  start: 0 "), ("start: 0 ", "start: -1 "), ("transpose: 0 ", "transpose: -7 "), ("start: 0 ", "loudness: loud\n  start: 0 ")):
        assert text.count(good) == 1
        _yaml(tmp, text.replace(good, bad))
        try:
            load_config(tmp)
        except ValueError:
            continue
        raise AssertionError("bad audio option accepted")


def check_audio_attacks():
    """Two clicks over a steady tone: two attacks, at their times (within 10 ms), none in the tone. Rebuilt from their templates an octave lower, they
    are clicks again, at the same times, and hold frequencies of the original band."""
    from gwarhol import audio
    from gwarhol.config import MODELLED
    from gwarhol.modelled import cut
    t, when, fr = np.arange(3 * audio.RATE) / audio.RATE, (0.9, 2.1), [100, 900]
    x = 0.3 * np.sin(2 * np.pi * 440 * t) * np.minimum(1, np.minimum(t, 3 - t) / 0.3)
    noise = np.random.default_rng(0).normal(size=int(0.02 * audio.RATE))
    for s in when:
        x[int(s * audio.RATE):][:len(noise)] += noise
    m = {**MODELLED, "rows": 128 / np.log(9)}
    lines = audio.attacks(x, m, fr, 0.5, 8)
    times = sorted({p[0][0] for p in lines})
    assert all(audio.is_attack(p) for p in lines) and len(times) == 2 and np.allclose(times, np.array(when) + 0.01, atol=0.01), times
    y = audio.resynthesis(audio.template_waves(cut(audio.curves(lines, m, fr), m, 128, fr), m, 0.0), lines, 3, 0.5)
    e = np.add.reduceat(y ** 2, np.arange(0, len(y), audio.RATE // 50))
    near = np.abs(np.arange(len(e)) / 50 - np.array([[s] for s in when])).min(0) < 0.05
    assert e[near].sum() > 0.95 * e.sum(), e[near].sum() / e.sum()
    p, f = np.abs(np.fft.rfft(y)) ** 2, np.fft.rfftfreq(len(y), 1 / audio.RATE)
    assert p[(f > 180) & (f < 1900)].sum() > 0.95 * p.sum() and p[f > 900].sum() > 0.1 * p.sum()
    assert np.isclose((y ** 2).sum(), sum((q[2] ** 2).sum() for q in lines), rtol=0.2)


def check_audio_mosaic():
    """White noise holding the template of every piece at SNR 20, each at its own time and phase: the sound rebuilt at these times is the melody, at random times
    it is not; neighbours along a partial are in phase. Two octaves up, the notes are at 4 times their frequencies, and clicks stay at their times."""
    from gwarhol import approximant, audio
    from gwarhol.config import MODELLED
    from gwarhol.modelled import cut
    from scipy.signal import hilbert
    rng, fs, fr = np.random.default_rng(0), approximant.FS, [100, 900]
    m = {**MODELLED, "rows": 128 / np.log(9)}
    cfg = {"rearrange": {"modelled": m}, "transform": {"pixels": 128, "frange": fr, "q": 0.0}}
    t = np.arange(0, 1.5, m["dt"] / 2)
    parts = [(t, np.full(len(t), 220.0), np.ones(len(t))), (t + 1.5, np.full(len(t), 330.0), np.ones(len(t)))]
    pieces = cut(audio.curves(parts, m, fr), m, 128, fr)
    x, kept, gps = rng.normal(size=600 * fs), [], 20.0
    for c, (nodes, cols) in enumerate(pieces):
        for i, col in enumerate(cols):
            tr = approximant.track(nodes, i)
            h, t0 = approximant.whitened(tr, approximant.tile_q(tr[:, 1], tr, m["dt"], m["rows"], m["tile_stretch"]))
            k = int(round((gps + t0) * fs))
            x[k:k + len(h)] += 20 * (hilbert(h) * np.exp(2j * np.pi * rng.uniform())).real
            kept.append({"curve": c, "lam": float(i), "dlnf": 0.0, "stretch": 1.0, "column": float(col), "gps": gps, "stretch_index": 0})
            gps += 20
    y = audio.mosaic(cfg, kept, pieces, [(x, 0.0, fs)], 3.0)
    ctl = audio.mosaic(cfg, kept, pieces, [(x, 0.0, fs)], 3.0, list(rng.uniform(480, 580, len(kept))))
    def share(v, f0, a, b):                                            # of the energy in [a, b] s, within 10 Hz of f0
        p, f = np.abs(np.fft.rfft(v[int(a * fs):int(b * fs)])) ** 2, np.fft.rfftfreq(int(b * fs) - int(a * fs), 1 / fs)
        return p[np.abs(f - f0) < 10].sum() / p.sum()
    good, bad = ([share(v, 220, 0.2, 1.3), share(v, 330, 1.7, 2.8)] for v in (y, ctl))
    assert min(good) > 0.7 and max(bad) < 0.3, (good, bad)
    e = np.abs(hilbert(audio.band(y, 200 * 8, 240 * 8)))[int(0.3 * fs):int(1.2 * fs)]       # band: made for RATE = 8 fs
    assert e.min() > 0.4 * e.max(), (e.min(), e.max())
    y4 = audio.mosaic(cfg, kept, pieces, [(x, 0.0, fs)], 3.0, up=4)
    assert len(y4) == 4 * len(y)
    for f0, a in ((880, 0.2), (1320, 1.7)):
        p = np.abs(np.fft.rfft(y4[int(a * 4 * fs):int((a + 1.1) * 4 * fs)])) ** 2
        f = np.arange(len(p)) / 1.1
        assert p[np.abs(f - f0) < 40].sum() > 0.7 * p.sum(), (f0, f[p.argmax()])
    when, rows = (0.5, 1.03, 2.21), np.exp(np.linspace(np.log(150), np.log(850), 100))
    pieces = cut(audio.curves([(np.full(100, s), rows, np.ones(100)) for s in when], m, fr), m, 128, fr)
    x, kept = rng.normal(size=60 * fs), []
    for c, (s, (nodes, cols)) in enumerate(zip(when, pieces)):         # one click, all its pieces at one time
        x[(10 + 15 * c) * fs] += 60
        kept += [{"curve": c, "lam": float(i), "dlnf": 0.0, "stretch": 1.0, "column": float(k), "gps": 10.0 + 15 * c, "stretch_index": 0} for i, k in enumerate(cols)]
    for up in (1, 4):
        z = np.abs(hilbert(audio.mosaic(cfg, kept, pieces, [(x, 0.0, fs)], 3.0, up=up)))
        for s in when:
            a = int((s - 0.2) * up * fs)
            assert abs((a + z[a:a + int(0.4 * up * fs)].argmax()) / (up * fs) - s) < 0.005, (up, s, z[a:a + int(0.4 * up * fs)].argmax() / (up * fs) - 0.2)


def check_audio_loudness():
    """loudness: partials: a tone of amplitude 0.3 found in the data comes out at 0.3 (within 25 %), a click of energy 128 within a factor 3, whatever the
    transposition, and nothing between them."""
    from gwarhol import approximant, audio
    from gwarhol.config import MODELLED
    from gwarhol.modelled import cut
    from scipy.signal import hilbert
    rng, fs, n, fr = np.random.default_rng(0), approximant.FS, 128, [100, 900]
    m = {**MODELLED, "rows": n / np.log(9)}
    cfg = {"rearrange": {"modelled": m}, "transform": {"pixels": n, "frange": fr, "q": 0.0}}
    t = np.arange(0, 1, m["dt"] / 2)
    parts = [(t, np.full(len(t), 300.0), np.full(len(t), 0.3)), (np.full(n, 1.7), 100 * np.exp((np.arange(n) + 0.5) / m["rows"]), np.ones(n))]
    x, kept, gps, pieces = rng.normal(size=300 * fs), [], 20.0, cut(audio.curves(parts, m, fr), m, n, fr)
    for c, (nodes, cols) in enumerate(pieces):
        for i, col in enumerate(cols):
            tr = approximant.track(nodes, i)
            h, t0 = approximant.whitened(tr, approximant.tile_q(tr[:, 1], tr, m["dt"], m["rows"], m["tile_stretch"]))
            k = int(round((gps + t0) * fs))
            x[k:k + len(h)] += 60 * h
            kept.append({"curve": c, "lam": float(i), "dlnf": 0.0, "stretch": 1.0, "column": float(col), "gps": gps, "stretch_index": 0})
            gps += 6
    for up in (1, 4):
        y, r = audio.mosaic(cfg, kept, pieces, [(x, 0.0, fs)], 2.0, up=up, parts=parts), fs * up
        tone, click = np.median(np.abs(hilbert(y))[int(0.3 * r):int(0.7 * r)]), (y[int(1.6 * r):int(1.8 * r)] ** 2).sum() * audio.RATE / r
        assert abs(tone / 0.3 - 1) < 0.25 and n / 3 < click < 3 * n, (up, tone, click)
        assert np.abs(y[int(1.2 * r):int(1.5 * r)]).max() < 1e-3, up


def check_modelled_config():
    """Defaults filled in, any window length accepted, a misspelt option or contours refused."""
    from gwarhol.config import load_config
    text = open("examples/jhon_rod/config_modelled.yaml").read()
    c = load_config("examples/jhon_rod/config_modelled.yaml")
    assert c["rearrange"]["modelled"]["chisq_bins"] == 4 and c["data"]["window"] == [-1800.0, 1800.0]
    p = os.path.join(TMP, "gwarhol_modelled.yaml")
    for bad in (text.replace("piece_px", "piece_pix"), text + "    contours: outline\n", text + "    contours: dynamic\n"):       # dynamic: clips only
        open(p, "w").write(bad)
        try:
            load_config(p)
        except ValueError:
            continue
        raise AssertionError("misspelt option accepted")


def check_ridges_scores():
    """A piece's track planted in a ridge map is found at its column: the mean of the map along the track peaks there, columns where
    the track would leave the map are excluded."""
    from gwarhol.series import track_scores
    R = np.random.default_rng(0).normal(size=(32, 500))
    rows, dx = np.array([5, 6, 7, 9, 12]), np.array([-2, -1, 0, 1, 2])
    R[rows, 200 + dx] += 10
    s = track_scores(R, rows, dx)
    assert s.shape == (500,) and s.argmax() == 200 and np.isneginf(s[:2]).all() and np.isneginf(s[-2:]).all(), (s.argmax(), s[:3])


def check_ridges_fresh():
    """A stretch of data serves one piece only: candidates within half a second of a used trigger of the same stretch are dropped."""
    from gwarhol.series import fresh
    cands = [{"stretch_index": 0, "gps": 100.2}, {"stretch_index": 1, "gps": 100.2}, {"stretch_index": 0, "gps": 101.0}]
    assert fresh(cands, [(0, 100.0)]) == cands[1:], fresh(cands, [(0, 100.0)])


def check_unmodelled_config():
    """mode: unmodelled searches a span of any length with the options under rearrange.unmodelled, run by GWarhol unmodelled only; a
    misspelt option, unknown contours and the old form (structures with method: series) are refused."""
    from gwarhol.config import load_config
    c = load_config("examples/jhon_rod/config_series.yaml", "unmodelled")
    assert c["rearrange"]["unmodelled"]["ridge"] == "ml" and c["rearrange"]["unmodelled"]["piece_px"] == 8 and c["transform"]["q"] == 0.0 and c["data"]["window"] == [-1800.0, 1800.0], c
    assert "method" not in load_config("examples/jhon_rod/config_deform.yaml", "structure")["rearrange"]["structures"]
    p = os.path.join(TMP, "gwarhol_series.yaml")
    text = open("examples/jhon_rod/config_series.yaml").read()
    old = text.replace("mode: unmodelled", "mode: structures\n  structures: {method: series}").replace("  unmodelled:", "  series:")
    for bad, command in ((text, "structure"), (text.replace("piece_px:", "piece_pix:"), "unmodelled"),
                         (text.replace("piece_px: 8", "piece_px: 8\n    contours: nope"), "unmodelled"),
                         (text.replace("piece_px: 8", "piece_px: 8\n    ridge: nope"), "unmodelled"), (old, "structure"), (old, None)):
        open(p, "w").write(bad)
        try:
            load_config(p, command)
        except ValueError:
            continue
        raise AssertionError(f"accepted a wrong unmodelled config ({command})")


def check_series_reuse():
    """A new track takes an old one's data when it lies within keep_px of it (mean nearest-point distance both ways): the same track or
    one moved by 1 px is kept at keep_px 1.5, one moved by 3 px is not; an old track serves one new track only, the closer."""
    import numpy as np
    from gwarhol.series import reuse
    t = np.c_[np.arange(8.0), np.arange(8.0) + 20]
    assert reuse([t, t + [0, 1], t + [3, 0]], [t], 1.5) == [0, None, None]
    assert reuse([t + [0, 1], t + [3, 0]], [t], 1.5) == [0, None]
    assert reuse([t + [1, 0], t + 0.2], [t, t + [40, 0]], 1.5) == [None, 0]
    assert reuse([], [t], 1.5) == [] and reuse([t], [], 1.5) == [None]


def check_video_config():
    """GWarhol video takes an unmodelled or modelled config with input.video: the video block defaults to fps 15, max_seconds 20, keep_px
    1.5, searches 2; half a search, an unknown video option, input.image with GWarhol video, input.video with another command and in structures mode are refused."""
    from gwarhol.config import load_config
    text = open("examples/jhon_rod/config_series.yaml").read().replace("  image: examples/jhon_rod/input.png", "  video: clip.mp4")
    p = os.path.join(TMP, "gwarhol_video.yaml")
    open(p, "w").write(text)
    c = load_config(p, "video")
    assert c["video"] == {"fps": 15.0, "max_seconds": 20.0, "keep_px": 1.5, "searches": 2.0, "only": None} and c["outputs"] == {"video": True, "side_by_side": True, "contours": True}, c
    m = open("examples/jhon_rod/config_modelled.yaml").read().replace("  image: examples/jhon_rod/input.png", "  video: clip.mp4")
    open(p, "w").write(m)
    c = load_config(p, "video")
    assert c["rearrange"]["mode"] == "modelled" and c["video"]["fps"] == 15.0 and c["rearrange"]["modelled"]["piece_px"] == 8, c
    for bad, command in ((text + "video: {fps: 10, speed: 2}\n", "video"), (m + "video: {searches: 0.5}\n", "video"), (open("examples/jhon_rod/config_series.yaml").read(), "video"),
                         (text, "unmodelled"), (m, "modelled"), (text.replace("mode: unmodelled", "mode: structures"), "video")):
        open(p, "w").write(bad)
        try:
            load_config(p, command)
        except ValueError:
            continue
        raise AssertionError(f"accepted a wrong video config ({command})")


def check_video_frames():
    """video.frames takes a clip at fps (a 2 s clip at 30 fps gives 30 frames at 15 fps), video.encode makes an MP4 of a folder of frames
    that ffprobe reads back with as many frames."""
    import glob, subprocess, tempfile
    from gwarhol import video
    tmp = tempfile.mkdtemp()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=2:size=64x48:rate=30", f"{tmp}/clip.mp4"], check=True)
    assert abs(video.duration(f"{tmp}/clip.mp4") - 2) < 0.1
    os.makedirs(f"{tmp}/f")
    pngs = video.frames(f"{tmp}/clip.mp4", 15, f"{tmp}/f")
    assert len(pngs) == 30 and pngs == sorted(glob.glob(f"{tmp}/f/*.png")), len(pngs)
    video.encode(f"{tmp}/f", 15, f"{tmp}/out.mp4")
    n = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
                        "-of", "csv=p=0", f"{tmp}/out.mp4"], capture_output=True, text=True, check=True).stdout
    assert int(n) == 30, n


def _clip(mode, tmp, frames=5):
    """Config of a clip whose frame k (from 1) is grey level 40 k; its PNGs stand in for ffmpeg's."""
    from PIL import Image
    from gwarhol.config import load_config
    os.makedirs(tmp, exist_ok=True)
    clip, p = f"{tmp}/clip.mp4", f"{tmp}/c.yaml"
    open(clip, "w").write("clip")
    name = {"unmodelled": "series"}.get(mode, mode)
    text = open(f"examples/jhon_rod/config_{name}.yaml").read().replace("  image: examples/jhon_rod/input.png", f"  video: {clip}")
    open(p, "w").write(text)
    cfg = {**load_config(p, "video"), "output_dir": f"{tmp}/out"}

    def pngs(path, fps, folder):
        for k in range(1, frames + 1):
            a = np.full((32, 32, 3), 40 * k, np.uint8); a[8:20, 8:20] = 0
            Image.fromarray(a).save(f"{folder}/{k:05d}.png")
        return [f"{folder}/{k:05d}.png" for k in range(1, frames + 1)]
    return cfg, pngs


def check_video_resume():
    """An unmodelled clip stopped at a frame goes on from there: the finished frames are not searched again, the next one gets the
    triggers of the last frame with lines, images and run.json are those of a run in one go, and the partial folder is removed. Other
    settings do not take these frames. A dim clip is brought to white, by one factor for all its frames."""
    import copy, glob, json, tempfile
    from unittest import mock
    from PIL import Image
    from gwarhol import video
    tmp, seen = tempfile.mkdtemp(), []

    def search(cfg, prep, tgt, keep, extras, stop=None):
        k = int(os.path.basename(cfg["input"]["image"])[:5])
        if k == stop:
            raise KeyboardInterrupt
        seen.append((k, None if keep is None else (keep[0]["gps"], np.asarray(keep[0]["track"]).tolist())))
        if k == 3:
            raise ValueError("no contour found in the image")
        x = np.zeros((3, 128, 128)); x[k % 3, 20:60, 20:60] = {4: 0.4}.get(k, 0.5)
        return {"image": x, "triggers": [{}] * k, "score": [0.1 * k, None], "reused": k - 1,
                "keep": [{"gps": 1187008882.43 + k / 3, "track": np.array([[k / 7, 1.0]])}]}

    def go(cfg, stop=None):
        shown = []
        with mock.patch.multiple(video, duration=lambda p: 1.0, frames=pngs,
                                 encode=lambda d, fps, out: shown.append([np.asarray(Image.open(f)) for f in sorted(glob.glob(d + "/*.png"))])), \
             mock.patch("gwarhol.series.prepare", lambda *a: {"sources": {"H1": "test"}}), \
             mock.patch("gwarhol.series.search", lambda *a, **k: search(*a, **k, stop=stop)):
            video.main(copy.deepcopy(cfg))
        return shown, {k: v for k, v in json.load(open(cfg["output_dir"] + "/run.json")).items() if k != "config"}

    cfg, pngs = _clip("unmodelled", tmp)
    once, info = go({**cfg, "output_dir": tmp + "/once"})
    whole, seen[:] = list(seen), []
    for stop in (4, 5):                                               # twice stopped: after the frame without lines, then one frame later
        try:
            go(cfg, stop)
        except KeyboardInterrupt:
            continue
        raise AssertionError("not stopped")
    assert len(glob.glob(tmp + "/out/partial_*/*.png")) == 3, glob.glob(tmp + "/out/partial_*/*")
    other = {**cfg, "video": {**cfg["video"], "keep_px": 3.0}}
    assert video._settings(other) != video._settings(cfg) == video._settings({**cfg, "video": {**cfg["video"], "searches": 1.0, "max_seconds": 9.0}})
    again, info2 = go(cfg)
    assert seen == whole and [k for k, _ in seen] == [1, 2, 3, 4, 5], (seen, whole)
    assert info == info2 and info["sources"] == {"H1": "test"} and [r["frame"] for r in info["frames"]] == [1, 2, 3, 4, 5], info2
    assert all(np.array_equal(a, b) for x, y in zip(once, again) for a, b in zip(x, y)) and len(again) == 2 and len(again[0]) == 5
    assert np.array_equal(again[0][2], again[0][1]) and [again[0][i].max() for i in (0, 3, 4)] == [255, 204, 255]
    assert not glob.glob(tmp + "/out/partial_*")


def check_video_batch():
    """A modelled batch: when its search fails, its frames are searched one by one; the bad one is reported, not marked finished, and the
    others kept; a frame without a contour, or where nothing is found, is one without lines. A second call searches the bad one only."""
    import json, tempfile
    from unittest import mock
    from PIL import Image
    from gwarhol import video
    tmp, calls = tempfile.mkdtemp(), []
    cfg, pngs = _clip("modelled", tmp)
    os.makedirs(tmp + "/in"); os.makedirs(tmp + "/work")
    files = pngs(None, 15, tmp + "/in")

    def main_batch(c, images, bad=2):
        ks = [int(os.path.basename(p)[:5]) for p in images]
        calls.append(ks)
        if bad in ks:
            raise RuntimeError("search failed (expected by this check)")
        if 4 in ks:
            raise ValueError("no trigger: lower snr_threshold")
        for k in set(ks) - {3}:                                       # 3: no contour
            os.makedirs(f"{c['output_dir']}/{k:05d}")
            Image.new("RGB", (8, 8), (k, 0, 0)).save(f"{c['output_dir']}/{k:05d}/output.png")
            json.dump({"triggers": [0] * k, "score": [k / 10, 0], "sources": {"H1": "test"}}, open(f"{c['output_dir']}/{k:05d}/run.json", "w"))

    with mock.patch("gwarhol.modelled.main_batch", main_batch), mock.patch("traceback.print_exc"):
        assert video._batch(cfg, files, [0, 1, 2, 3, 4], tmp + "/work", tmp) == [1]
    assert calls == [[1, 2, 3, 4, 5], [1], [2], [3], [4], [5]], calls
    rows = {k: json.load(open(f"{tmp}/work/{k:05d}.json"))["row"] for k in (1, 3, 4, 5)}
    assert [rows[k]["score"] for k in (1, 3, 4, 5)] == [0.1, None, None, 0.5] and Image.open(tmp + "/work/00005.png").getpixel((0, 0)) == (5, 0, 0)
    calls.clear()
    with mock.patch("gwarhol.modelled.main_batch", lambda c, i: main_batch(c, i, None)):
        assert video._batch(cfg, files, [0, 1, 2, 3, 4], tmp + "/work", tmp) == [] and calls == [[2]], calls


def check_dynamic_smooth():
    """The method of every frame: subject by default, even when silhouette is a little better; silhouette when it is clearly better for
    several frames; no change for one frame, whichever way; an empty clip has none."""
    from gwarhol.dynamic import smooth
    row = lambda s, l: {"subject": s, "silhouette": l}
    assert smooth([row(0.9, 0.95)] * 20) == ["subject"] * 20 and smooth([]) == []
    assert smooth([row(0.5, 0.9)] * 5) == ["silhouette"] * 5
    a, b = row(0.6, 0.4), row(0.5, 0.95)
    assert smooth([a] * 5 + [b] * 6 + [a] * 5) == ["subject"] * 5 + ["silhouette"] * 6 + ["subject"] * 5
    assert smooth([a] * 5 + [b] + [a] * 5) == ["subject"] * 11 and smooth([b] * 5 + [row(0.6, 0.6)] + [b] * 5) == ["silhouette"] * 11


def check_dynamic_subject():
    """contours: subject keeps every line of the subject, then the strongest lines of the scenery within scenery_px in all; without a
    subject, the scenery alone."""
    from gwarhol.config import MODELLED
    from gwarhol.dynamic import length, subject_curves
    edge, sal = np.zeros((512, 512)), np.zeros((512, 512))
    edge[100:103, 100:200] = 0.7                                      # the subject's line: 25 px of the output
    edge[300:303, 50:450], edge[400:403, 50:450] = 1.0, 0.8           # the scenery's: 100 px each, the first one stronger
    sal[60:140, 60:240] = 1
    rows = lambda c: sorted(round(float(x[:, 0].mean())) for x, _ in c)
    got = {px: subject_curves(edge, sal, 128, {**MODELLED, "scenery_px": px}) for px in (10, 150, 450)}
    assert [rows(got[px]) for px in (10, 150, 450)] == [[102], [52, 102], [27, 52, 102]], {k: rows(v) for k, v in got.items()}
    assert sum(length(c) for c, _ in got[150]) <= 150
    assert rows(subject_curves(edge, 0 * sal, 128, {**MODELLED, "scenery_px": 110})) == [52]


def check_dynamic_scores():
    """The borders of a dark square score near 1; a line through it, or none, near 0. Subtitles are found, without a larger mark on the same
    baseline, and following them instead of the square scores less; their lines, and the parts of lines over them, are taken out. Alone in
    the image the text is what to draw."""
    from PIL import Image, ImageDraw, ImageFont
    from gwarhol.dynamic import outside, scores, subtitles, text_mask
    side = lambda a, b, n=60: np.c_[np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)]
    box = lambda r0, r1, c0, c1: [(np.concatenate([side((r0, c0), (r0, c1)), side((r0, c1), (r1, c1)), side((r1, c1), (r1, c0)), side((r1, c0), (r0, c0))]), True)]
    im = Image.new("L", (512, 512), 0)
    ImageDraw.Draw(im).text((130, 440), "FOUL TARNISHED IN SEARCH", 255, ImageFont.load_default(20))
    text = np.asarray(im, float) / 255
    mask = text_mask(text)
    r, c = np.nonzero(text > 0.5)
    assert mask[r, c].mean() > 0.95 and mask[:400].sum() == 0 and not text_mask(np.random.default_rng(0).uniform(0, 0.2, (512, 512))).any()
    big = text.copy()
    big[r.max() - 60:r.max() + 1, 470:490] = 1                        # 61 px high: no letter
    assert not text_mask(big)[:, 470:490].any() and text_mask(big)[r, c].mean() > 0.95
    grey = np.full((512, 512), 0.6)
    grey[120:320, 160:360] = 0.1
    grey = np.maximum(grey, text)
    edge = np.zeros((512, 512))                                       # what DexiNed would give: the square and the text
    edge[118:322, 158:362] = 1; edge[122:318, 162:358] = 0
    edge[text > 0.3] = 1
    n = 128
    square, words = box(n - 1 - 80, n - 1 - 30, 40, 90), box(n - 1 - 115, n - 1 - 110, 32, 96)
    curves = {"square": square, "across": [(side((72, 20), (72, 110)), False)], "text": words, "none": []}
    big, none = np.repeat(grey[None], 3, 0), np.zeros((512, 512), bool)
    over = subtitles(big, edge)
    assert over[r, c].mean() > 0.95
    x = scores(big, edge, np.zeros((512, 512)), curves, n, over)
    assert x["square"] > 0.9 and x["across"] < 0.2 and x["text"] < 0.2 and x["none"] == 0, x
    x2 = scores(np.repeat(grey[None], 3, 0), edge, np.zeros((512, 512)), {"square": [(2 * c + 0.5, z) for c, z in square]}, 256, over)
    assert abs(x2["square"] - x["square"]) < 0.02, (x, x2)             # whatever the output's size
    m = {"min_curve": 5}
    down = side((60, 60), (2, 60))                                    # crosses the text
    kept = outside([*words, *square, (down, False)], over, n, m)
    assert len(kept) == 3 and kept[0][1] and len(kept[0][0]) == len(square[0][0]) and len(kept[1][0]) + len(kept[2][0]) < len(down), [len(c) for c, _ in kept]
    assert outside(words, none, n, m) is words
    alone = np.repeat(text[None], 3, 0), np.where(text > 0.3, 1.0, 0.0)
    assert not subtitles(*alone).any()
    title = scores(*alone, np.zeros((512, 512)), {"text": words}, n, none)
    assert title["text"] > 0.2, title


def check_video_dynamic():
    """contours: dynamic: the choice is made over the whole clip from the measures in the partial folder, a method without lines gives way
    to the other; every batch gets the chosen lines, and run.json's rows the method and both scores."""
    import json, tempfile
    from unittest import mock
    from PIL import Image
    from gwarhol import dynamic, video
    tmp, seen = tempfile.mkdtemp(), []
    cfg, pngs = _clip("modelled", tmp)
    cfg["rearrange"]["modelled"]["contours"] = "dynamic"
    os.makedirs(tmp + "/in"); os.makedirs(tmp + "/work")
    files, line = pngs(None, 15, tmp + "/in"), lambda x: [[[[x, 1.0], [x, 9.0]], False]]
    for k in range(5):                                                # frame 5: the subject has no line
        json.dump({"scores": {"subject": 0.6, "silhouette": 0.7}, "curves": {"subject": line(k) if k < 4 else [], "silhouette": line(50 + k)}},
                  open(dynamic._path(tmp + "/work", k), "w"))
    chosen = dynamic.choose(cfg, files, tmp + "/work")
    assert [c["contours"] for c in chosen] == ["subject"] * 4 + ["silhouette"], chosen

    def main_batch(c, images, curves):
        for p, x in zip(images, curves):
            k = int(os.path.basename(p)[:5])
            seen.append((k, x[0][0][0, 0]))
            os.makedirs(f"{c['output_dir']}/{k:05d}")
            Image.new("RGB", (8, 8)).save(f"{c['output_dir']}/{k:05d}/output.png")
            json.dump({"triggers": [0], "score": [0.5, 0], "sources": {}}, open(f"{c['output_dir']}/{k:05d}/run.json", "w"))

    with mock.patch("gwarhol.modelled.main_batch", main_batch):
        assert video._batch(cfg, files, [1, 4], tmp + "/work", tmp, chosen) == []
    assert seen == [(2, 1.0), (5, 54.0)], seen
    assert json.load(open(tmp + "/work/00005.json"))["row"] == {"frame": 5, "pieces": 1, "score": 0.5, **chosen[4]}
    dynamic.sheet(cfg, files, tmp + "/work", chosen, tmp + "/contours.png")
    assert os.path.getsize(tmp + "/contours.png") > 10000


def check_video_only():
    """video.only: the frames of a part are made with the choices of the whole clip, written apart and kept; the whole clip then searches
    the others only, and gives the images of a run in one go."""
    import copy, glob, json, tempfile
    from unittest import mock
    from PIL import Image
    from gwarhol import video
    from gwarhol.config import load_config
    tmp, asked = tempfile.mkdtemp(), []
    cfg, pngs = _clip("modelled", tmp)
    cfg["video"].update(fps=1.0, searches=1.0)

    class Pool:                                                       # the searches here, not in processes
        def __init__(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def shutdown(self, **k): pass
        def submit(self, f, *a):
            from concurrent.futures import Future
            j = Future(); j.set_result(f(*a)); return j

    def batch(c, files, ks, work, t, chosen):
        asked.extend(ks)
        for k in ks:
            video._save(work, k, Image.new("RGB", (8, 8), (40 * k, 0, 0)), {"pieces": k, "score": 0.1 * k}, {"H1": "test"})
        return []

    def go(out, only):
        shown, c = [], copy.deepcopy({**cfg, "output_dir": out, "video": {**cfg["video"], "only": only}})
        with mock.patch.multiple(video, duration=lambda p: 5.0, frames=pngs, _batch=batch,
                                 encode=lambda d, fps, o: shown.append([np.asarray(Image.open(f)) for f in sorted(glob.glob(d + "/*.png"))])), \
             mock.patch("concurrent.futures.ProcessPoolExecutor", Pool):
            video.main(c)
        return shown
    once = go(tmp + "/once", None); asked.clear()
    part = go(tmp + "/out", [1.0, 3.0])
    assert asked == [1, 2] and len(part[0]) == 2 and np.array_equal(part[0][0], once[0][1]), asked
    assert glob.glob(tmp + "/out/partial_*/00002.json") and not os.path.exists(tmp + "/out/run.json")
    assert [r["frame"] for r in json.load(open(tmp + "/out/run_1-3s.json"))["frames"]] == [2, 3]
    whole = go(tmp + "/out", None)
    assert sorted(asked) == [0, 1, 2, 3, 4] and all(np.array_equal(a, b) for x, y in zip(once, whole) for a, b in zip(x, y)), asked
    assert not glob.glob(tmp + "/out/partial_*") and os.path.exists(tmp + "/out/run_1-3s.json")
    for mode, bad in (("modelled", "[3, 1]"), ("series", "[1, 3]")):
        text = open(f"examples/jhon_rod/config_{mode}.yaml").read().replace("  image: examples/jhon_rod/input.png", f"  video: {tmp}/clip.mp4")
        open(tmp + "/bad.yaml", "w").write(text + f"\nvideo:\n  only: {bad}\n")
        try:
            load_config(tmp + "/bad.yaml", "video")
        except ValueError as e:
            assert "video.only" in str(e), e
        else:
            raise AssertionError((mode, bad))


def check_layers_shots():
    """layers.shots: one box and one window per shot, a small subject brought closer, one odd mask without effect; no box without a clear
    subject or when it fills the frame."""
    import numpy as np
    from gwarhol import layers
    thumb = lambda s: np.random.default_rng(s).random(layers.THUMB ** 2).tolist()
    look = lambda s, box, area=0.05: {"thumb": thumb(s), "area": area, "share": 0.9, "box": box}
    small, half = [0.45, 0.45, 0.55, 0.65], [0.3, 0.2, 0.7, 0.8]
    looks = [look(1, small)] * 9 + [look(1, [0.0, 0.9, 0.1, 1.0])] + [look(2, half)] * 3 + [look(3, half, 0.001)] * 3 + [look(4, [0, 0, 1, 1])] * 3
    s = layers.shots(looks)
    assert len(s) == len(looks) and all(x == s[0] for x in s[:10]) and all(x == s[10] for x in s[10:13]) and s[13:] == [None] * 6, s
    assert layers.shots(looks, 4) == s[:10] + [None] * 9                # a shot of 3 frames is too brief
    side = lambda x: x[2] - x[0]
    tall = layers.shots([look(5, [0.3, 0.1, 0.7, 0.9])] * 3)[0]        # room for less than AROUND: a smaller margin, not no box
    assert tall and abs(side(tall["box"]) - layers.LARGE) < 1e-6, tall
    assert side(s[0]["window"]) < 0.5 and abs(side(s[0]["box"]) - layers.SMALL) < 1e-6, s[0]
    assert np.allclose(s[10]["window"], [0, 0, 1, 1]) and abs(side(s[10]["box"]) - 0.75) < 1e-6, s[10]
    for x in (s[0], s[10]):
        assert min(x["window"] + x["box"]) >= -1e-9 and max(x["window"] + x["box"]) <= 1 + 1e-9, x


def check_layers_assemble():
    """layers.assemble: the inset lies in its box, row 0 at the bottom, over the dimmed scenery; without one, or where its lines are far,
    the scenery alone; placed puts a curve where the inset's pixels go."""
    import numpy as np
    from gwarhol import layers
    n, box = 64, [0.5, 0.0, 1.0, 0.5]                                  # the upper right quarter
    ones, line = np.ones((3, n, n)), lambda c: [(np.c_[np.full(20, c), np.linspace(10, 50, 20)], False)]
    assert np.allclose(layers.placed(line(31.5), box, n, 2 * n)[0][0][0], [95.5, 74.0])
    x = layers.assemble(ones, ones, line(31.5), line(5), box, n, 0.5, 4.0)
    assert x.shape == (3, 2 * n, 2 * n) and x[0, 95, 95] > 0.99 and np.allclose(x[:, :60], 0.5) and np.allclose(x[:, :, :60], 0.5), x[0, 95, 95]
    assert np.allclose(layers.assemble(None, ones, [], line(5), box, n, 0.5, 4.0), 0.5)
    assert layers.assemble(ones, None, line(31.5), [], box, n, 0.5, 4.0)[0, 95, 95] > 0.99


def check_video_layers():
    """contours: layers: a frame of a shot with a subject gets two searches, the scenery's and the inset's, and one finished image; the
    others get one, with the lines of dynamic."""
    import json, tempfile
    from unittest import mock
    from PIL import Image
    from gwarhol import dynamic, video
    tmp, seen = tempfile.mkdtemp(), []
    cfg, pngs = _clip("modelled", tmp)
    cfg["rearrange"]["modelled"]["contours"] = "layers"
    os.makedirs(tmp + "/in"); os.makedirs(tmp + "/work")
    files, line = pngs(None, 15, tmp + "/in"), lambda x: [[[[x, 1.0], [x, 9.0]], False]]
    json.dump({"curves": {"subject": line(1), "inset": line(2), "scenery": line(3)}}, open(dynamic._path(tmp + "/work", 0), "w"))
    json.dump({"curves": {"subject": line(4)}}, open(dynamic._path(tmp + "/work", 1), "w"))
    chosen = [{"contours": "layers", "box": [0.2, 0.2, 0.8, 0.8], "window": [0, 0, 1, 1]}, {"contours": "subject"}]

    def main_batch(c, images, curves):
        for p, x in zip(images, curves):
            name = os.path.splitext(os.path.basename(p))[0]
            seen.append((name, x[0][0][0, 0]))
            os.makedirs(f"{c['output_dir']}/{name}")
            Image.new("RGB", (8, 8), "white").save(f"{c['output_dir']}/{name}/output.png")
            json.dump({"triggers": [0], "score": [0.5, 0], "sources": {}}, open(f"{c['output_dir']}/{name}/run.json", "w"))

    with mock.patch("gwarhol.modelled.main_batch", main_batch):
        assert video._batch(cfg, files, [0, 1], tmp + "/work", tmp, chosen) == []
    assert sorted(seen) == [("00002", 4.0), ("inset_00001", 2.0), ("view_00001", 3.0)], seen
    row = json.load(open(tmp + "/work/00001.json"))["row"]
    assert row["pieces"] == 2 and row["score"] == 0.5 and row["contours"] == "layers" and row["box"] == chosen[0]["box"], row


def check_series_node_tracks():
    """node_tracks gives every piece's track where it lies in the image (absolute columns, as the triggers' tracks), so a piece that
    does not move matches its old trigger."""
    from gwarhol.series import node_tracks
    pieces = _pieces()
    tracks = node_tracks(pieces, _m_cfg(), 128, [35, 512])
    cols = [float(pieces[c][1][j]) for c, (nd, _) in enumerate(pieces) for j in range(len(nd))]
    assert len(tracks) == len(cols) and all(abs(t[:, 1].mean() - x) < 3 for t, x in zip(tracks, cols)), [t[:, 1].mean() for t in tracks[:3]]
    assert all(36 < t[:, 1].mean() < 92 for t in tracks[:len(pieces[0][0])])                 # the circle: columns 39 to 89


def check_series_carry():
    """A reused trigger keeps its data time, so the data follow the piece across columns, and its reference track moves along in time
    only: a piece drifting in frequency loses its data once it is keep_px away from where the data are."""
    import numpy as np
    from gwarhol.series import carry, reuse
    t = np.c_[np.full(8, 40.0), np.arange(8.0) + 50]                  # flat: a shift in rows is its distance
    o = {"gps": 100.0, "column": 50.0, "track": t, "stretch_index": 1, "z": 9.0, "detector": "H1", "likeness": 0.7, "curve": 4, "lam": 2.0}
    c = carry(o, 0, 3, 7, 53.0)
    assert c["gps"] == 100.0 and c["column"] == 53.0 and (c["curve"], c["lam"], c["node"], c["stretch_index"]) == (0, 3.0, 7, 1)
    assert np.array_equal(c["ref"], t + [0, 3]) and "detector" not in c and "likeness" not in c and "track" not in c
    assert reuse([t + [1, 3]], [c["ref"]], 1.5) == [0] and reuse([t + [2, 3]], [c["ref"]], 1.5) == [None]


def check_series_silhouette():
    """contours: silhouette gives the unmodelled mode the borders between dark and light, the curves of modelled mode."""
    from PIL import Image
    from gwarhol.contours import silhouette_curves
    from gwarhol.image import load_target
    from gwarhol.series import contours
    im = np.full((100, 150), 255, np.uint8)
    im[30:70, 50:100] = 0                                             # a dark square: one closed border
    path = os.path.join(TMP, "gwarhol_square.png")
    Image.fromarray(im).save(path)
    s = {"contours": "silhouette", "max_curves": 60, "min_curve": 5, "separation": 2.0}
    cfg = {"input": {"image": path, "kind": "drawing", "fill": "white"}}
    got, want = contours(cfg, load_target(path, "drawing", 128, "white"), s), silhouette_curves(path, "drawing", 128, "white", s)
    assert len(got) == len(want) == 1 and np.array_equal(got[0][0], want[0][0]) and got[0][1], (len(got), len(want))


def check_adaptive_cut():
    """contours: adaptive cuts a curve at its corners, straight runs in LONG px pieces: an L of two 40 px arms gives two runs of 4 or 5
    pieces (half overlap; piece_px = 8 would give 9), a straight 40 px line one run."""
    from gwarhol.adaptive import cut
    from gwarhol.config import UNMODELLED
    arm = np.arange(41.0)
    line = np.c_[np.full(41, 60.0), 20 + arm]
    ell = np.r_[line, np.c_[60 + arm[1:], np.full(40, 60.0)]]
    for c, runs in ((line, 1), (ell, 2)):
        got = cut([(c, False)], UNMODELLED, 128, [35.0, 300.0])
        assert len(got) == runs and all(len(nodes) in (4, 5) for nodes, _ in got), [len(x[0]) for x in got]


def check_ridge_net():
    """ridge: ml, the multi-Q network's map: the shipped weights load, the output has the rows and columns of its input, and the tiled
    pass gives what one pass over the whole map gives (away from the tiles' edges the overlap hides)."""
    from gwarhol import ridge_net
    rng = np.random.default_rng(0)
    x = np.abs(rng.standard_normal((len(ridge_net.QS) + 1, 64, 1500))).astype(np.float32)
    tiled = ridge_net.apply(x)
    old = ridge_net.TILE
    ridge_net.TILE = 4096
    whole = ridge_net.apply(x)
    ridge_net.TILE = old
    assert tiled.shape == (64, 1500) and np.isfinite(tiled).all()
    assert np.abs(tiled - whole).max() < 0.05 * np.abs(whole).max(), np.abs(tiled - whole).max()


if __name__ == "__main__":
    names = sys.argv[1:] or [k[6:] for k in list(globals()) if k.startswith("check_")]
    for n in names:
        globals()[f"check_{n}"]()
        print(f"PASS {n}", flush=True)
