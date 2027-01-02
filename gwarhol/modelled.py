"""Modelled mode: the image's contours, cut into short pieces, are the templates of a matched-filter search (pycbc_inspiral, each
detector alone). The triggers of a piece, over all detectors, are ranked by the SNR reweighted by the chi-squared; the followup best
ones are looked at in the spectrogram and the one whose track stands out most from its surroundings is kept (the chi-squared only
tests the data along the template: a burst of broadband noise passes it). The image is a mosaic of the detectors' spectrograms at
these triggers, each on its own colour scale and weighing most near its own piece. No contour is drawn and no pixel is masked: with
the same recipe at random times (control.png) no figure appears."""
import os
import subprocess
import sys
import h5py
import numpy as np
from gwarhol import approximant
from gwarhol.contours import chain, feature_curves, silhouette_curves

POINTS = 33             # points of a node along its track
PAD = 64                # s: strain read on each side of the span (less where the detector has no data)
MARGIN = 8              # s: pycbc_inspiral pad-data, and strain kept on each side of a spectrogram window
MIN_SEGMENT = 192       # s: shorter stretches of data are skipped
FAR = 8                 # px: the surroundings of a track, where the data are compared with the template
SEG, SEG_PAD, HIGHPASS = 128, 16, 15    # s, s, Hz: pycbc_inspiral segments and high-pass


class NoContour(ValueError):
    """The image has no line to look for."""


def contours(cfg, tgt, maps=None):
    """Curves of the image as (points (row, col), closed): DexiNed + U^2-Net (background dropped; subject: some of it
    kept, see gwarhol.dynamic), the borders between dark and light (silhouette), or the skeleton of the strokes.
    maps: a dict that receives the networks' maps, if they are used."""
    from skimage.morphology import skeletonize
    m, inp = cfg["rearrange"]["modelled"], cfg["input"]
    how = {"auto": "ml" if inp["kind"] == "photo" else "strokes"}.get(m["contours"], m["contours"])
    n = tgt.shape[1]
    if how == "ml":
        return feature_curves(inp["image"], inp["kind"], n, inp.get("fill", "white"), m, inp.get("crop"), maps)
    if how == "subject":
        from gwarhol.contours import _ml_maps
        from gwarhol.dynamic import subject_curves
        edge, sal = _ml_maps(inp["image"], inp["kind"], inp.get("fill", "white"), inp.get("crop"))
        if maps is not None:
            maps.update(edge=edge, subject=sal)
        return subject_curves(edge, sal, n, m)
    if how == "silhouette":
        return silhouette_curves(inp["image"], inp["kind"], n, inp.get("fill", "white"), m, inp.get("crop"))
    return chain(skeletonize(tgt.mean(0) > 0.4), m["max_curves"], m["min_curve"])


def cut(curves, m, n, frange):
    """Curves -> per curve its nodes (k, POINTS, 2) (t from the centroid in s, ln f) and the centroid columns (k,). Pieces have at most
    piece_px pixels of arc and max_duration seconds, neighbours overlap by half. The curve is smoothed over 1 px first (pixel steps)."""
    from scipy.ndimage import gaussian_filter1d
    size = m["piece_px"]
    lnf = lambda r: np.log(frange[0]) + (r + 0.5) / n * np.log(frange[1] / frange[0])
    out = []
    for c, closed in curves:
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]       # one point per pixel of arc
        c = np.c_[np.interp(np.arange(0, s[-1] + 1e-9), s, c[:, 0]), np.interp(np.arange(0, s[-1] + 1e-9), s, c[:, 1])]
        c = gaussian_filter1d(c, 1.0, axis=0, mode="wrap" if closed else "nearest")
        if closed:
            c = np.concatenate([c, c[:1]])
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        k = max(int(np.ceil(2 * (s[-1] - size) / size)) + 1, 1)
        starts = np.linspace(0, max(s[-1] - size, 0), k)
        nodes, cols = [], []
        for a in starts:
            u = np.linspace(a, min(a + size, s[-1]), POINTS)
            r, x = np.interp(u, s, c[:, 0]), np.interp(u, s, c[:, 1])
            t = (x - x.mean()) * m["dt"]
            if np.ptp(t) > m["max_duration"]:
                raise ValueError(f"piece of {np.ptp(t):.2f} s: lower piece_px or dt (max_duration {m['max_duration']} s)")
            nodes.append(np.c_[t, lnf(r)]); cols.append(x.mean())
        out.append((np.array(nodes), np.array(cols)))
    return out


def write_bank(path, pieces, m, n, frange):
    """Every node, the spline between neighbours (lam_step), shifted by shifts_px rows and stretched in time -> number of templates."""
    px = np.log(frange[1] / frange[0]) / n
    rows = [(c, l, s * px, x) for c, (nodes, _) in enumerate(pieces) for l in np.arange(0, len(nodes) - 1 + 1e-9, m["lam_step"])
            for s in m["shifts_px"] for x in m["stretches"]]
    a = np.array(rows)
    with h5py.File(path, "w") as h:
        for k, v in zip(("curve", "lam", "dlnf", "stretch"), a.T):
            h[k] = v
        for k, v in {"mass1": 1.0, "mass2": 1.0, "spin1z": 0.0, "spin2z": 0.0, "f_lower": 20.0}.items():    # pycbc wants them
            h[k] = np.full(len(a), v)
        h["template_hash"] = np.arange(len(a))
        h.attrs["parameters"] = list(h.keys())
    return a


def search(tag, ts, gps0, gps1, pieces, bank, m, q, work):
    """pycbc_inspiral on one detector's strain (gwpy series) over [gps0, gps1] (integers) -> running process and its output file."""
    asd = ts.asd(8, 4, method="median")
    ok = asd.frequencies.value >= HIGHPASS
    npz, store, out = f"{work}/{tag}_nodes.npz", f"{work}/{tag}_strain.hdf", f"{work}/{tag}_triggers.hdf"
    np.savez(npz, q=q, dt=m["dt"], rows=m["rows"], stretch_max=m["tile_stretch"], asd_f=asd.frequencies.value[ok], asd=asd.value[ok] / asd.value[ok].min(),
             **{f"nodes{i}": p[0] for i, p in enumerate(pieces)})
    with h5py.File(store, "w") as h:                                  # layout of pycbc.frame.read_store
        h["S/segments/start"], h["S/segments/end"] = [float(ts.t0.value)], [float(ts.t0.value + ts.duration.value)]
        h["S/0"] = ts.value
    args = {"hdf-store": store, "channel-name": "S", "gps-start-time": gps0, "gps-end-time": gps1, "sample-rate": approximant.FS,
            "strain-high-pass": HIGHPASS, "pad-data": MARGIN, "segment-length": SEG, "segment-start-pad": SEG_PAD, "segment-end-pad": SEG_PAD,
            "psd-estimation": "median", "psd-segment-length": 8, "psd-segment-stride": 4, "psd-inverse-length": 8,
            "low-frequency-cutoff": 20, "approximant": approximant.NAME, "bank-file": bank, "order": -1,
            "snr-threshold": m["snr_threshold"], "chisq-bins": m["chisq_bins"], "cluster-window": 1, "cluster-function": "symmetric",
            "psdvar-segment": 8, "psdvar-short-segment": 0.25, "psdvar-long-segment": min(512, (gps1 - gps0) // 2),
            "psdvar-psd-duration": 8, "psdvar-psd-stride": 4, "psdvar-low-freq": 20, "psdvar-high-freq": 480, "output": out}
    cmd = [sys.executable, "-m", "gwarhol.approximant", "--allow-zero-padding"] + [x for k, v in args.items() for x in (f"--{k}", str(v))]
    log = open(f"{work}/{tag}.log", "w")
    return subprocess.Popen(cmd, env={**os.environ, approximant.ENV: npz, "OMP_NUM_THREADS": "2"}, stdout=log, stderr=log), out


def triggers(path):
    """-> dict of arrays: template index, time, snr, rank: SNR corrected for the slow
    variation of the noise level (Mozzon et al. 2020; Virgo's in O2 varies a lot), then reweighted by the reduced chi-squared."""
    from pycbc.events.ranking import newsnr
    with h5py.File(path) as h:
        g = h[[k for k in h if isinstance(h[k], h5py.Group) and "snr" in h[k]][0]]
        snr, dof = g["snr"][:], 2.0 * g["chisq_dof"][:] - 2
        chi = np.where(dof > 0, g["chisq"][:] / np.maximum(dof, 1), 1.0)
        v = g["psd_var_val"][:]
        v = np.where(v < 0.65, 1.0, v)                                # as pycbc.events.ranking.newsnr_sgveto_psdvar
        raw, snr, chi = snr, snr / np.sqrt(v), chi / v
        return {"raw": raw, "template": g["template_hash"][:].astype(int), "time": g["end_time"][:], "snr": snr, "chisq": chi,
                "rank": newsnr(snr, chi) if len(snr) else snr}


def candidates(trigs, bank, pieces, k):
    """trigs: list of (stretch index, triggers). Every template belongs to its nearest node -> per node its k best-ranked triggers, at most
    one per second and stretch, best first."""
    first = np.r_[0, np.cumsum([len(p[0]) for p in pieces])]
    node = (first[bank[:, 0].astype(int)] + np.floor(bank[:, 1] + 0.5)).astype(int)
    out = [[] for _ in range(first[-1])]
    for a, t in trigs:
        for j in np.argsort(-t["rank"]):
            i = t["template"][j]
            c, near = out[node[i]], int(t["time"][j])
            if sum(x["stretch_index"] == a for x in c) < k and all(x["stretch_index"] != a or abs(x["gps"] - near) > 1 for x in c):
                nodes, cols = pieces[int(bank[i, 0])]
                c.append({"node": int(node[i]), "stretch_index": a, "gps": float(t["time"][j]), "snr": float(t["snr"][j]),
                          "chisq": float(t["chisq"][j]), "rank": float(t["rank"][j]), "curve": int(bank[i, 0]), "lam": float(bank[i, 1]),
                          "dlnf": float(bank[i, 2]), "stretch": float(bank[i, 3]),
                          "column": float(np.interp(bank[i, 1], np.arange(len(cols)), cols))})
    return [sorted(c, key=lambda x: -x["rank"])[:k] for c in out]


def pixels(trig, pieces, m, n, frange):
    """Track of a trigger's template in the image: (POINTS, 2) (row, col), float."""
    tr = approximant.track(pieces[trig["curve"]][0], trig["lam"], trig["dlnf"], trig["stretch"])
    return np.c_[np.log(tr[:, 1] / frange[0]) / np.log(frange[1] / frange[0]) * n - 0.5, tr[:, 0] / m["dt"] + trig["column"]]


def tiles(tr, m, n, frange, q):
    """Q of every row of the spectrogram in which the track tr is looked at (q = 0: adapted to the piece)."""
    f = frange[0] * (frange[1] / frange[0]) ** ((np.arange(n) + 0.5) / n)
    return np.full(n, float(q)) if q > 0 else approximant.tile_q(f, tr, m["dt"], m["rows"], m["tile_stretch"])


def amplitude(w, t0, m, n, frange, q, margin=MARGIN, norm=True, rows=slice(None)):
    """Amplitude of the whitened series w = (samples, start, rate) over [t0, t0 + n dt) in the approximant's own wave packets, q (n,)
    (norm: divided by the noise median of each frequency, over the window and margin s on each side): (n, n), row 0 = lowest frequency;
    only the given rows of it, if asked (faster)."""
    x, start, fs = w
    f = frange[0] * (frange[1] / frange[0]) ** ((np.arange(n) + 0.5) / n)
    q = np.broadcast_to(q, (n,))
    over = max(int(np.ceil(m["dt"] * 8 * (f / q).max())), 2)          # samples per column: the widest packet fits in the band
    rate = over / m["dt"]
    k = int(np.ceil((n * m["dt"] + 2 * margin) / m["dt"])) * over      # samples of the result
    pad = (k - n * over) // 2
    i0 = int(round((t0 - pad / rate - start) * fs))
    y = np.fft.rfft(x[i0:i0 + int(round(k / rate * fs))])
    f, q = f[rows], q[rows]
    df, h = rate / k, k // 2
    idx = np.round(f / df).astype(int)[:, None] + np.arange(-h, h)
    g = np.exp(-((idx * df - f[:, None]) * q[:, None] / (2 * f[:, None])) ** 2)          # transform of exp(-t^2 / 4 sigma_t^2)
    a = np.abs(np.fft.ifft(np.where((idx > 0) & (idx < len(y)), y[np.clip(idx, 0, len(y) - 1)], 0) * g, axis=1))
    a *= np.sqrt(q / f)[:, None]                                      # white noise: the same level at every frequency
    if norm:
        a /= np.median(a, axis=1, keepdims=True)
    return np.sqrt((a[:, pad:pad + n * over].reshape(len(f), n, over) ** 2).mean(2))


def picture(c, pieces, m, n, frange, q):
    """The template of trigger c as the spectrogram shows it, without noise, at its place in the image: (n, n), maximum 1."""
    tr = approximant.track(pieces[c["curve"]][0], c["lam"], c["dlnf"], c["stretch"])
    qt = q if q > 0 else approximant.tile_q(tr[:, 1], tr, m["dt"], m["rows"], m["tile_stretch"])
    x, t0 = approximant.whitened(tr, qt)
    fs, span = approximant.FS, n * m["dt"] + 4
    y, k = np.zeros(int(span * fs)), int(round((2 + (c["column"] + 0.5) * m["dt"] + t0) * fs))
    a, b = max(k, 0), min(k + len(x), len(y))
    y[a:b] = x[a - k:b - k]
    out = amplitude((y, 0.0, fs), 2.0, m, n, frange, tiles(tr, m, n, frange, q), 1.5, norm=False)
    return out / out.max(), tr


def white(ts):
    x = ts.whiten(8, 4)
    return x.value, float(x.t0.value), float(x.sample_rate.value)


def distance(px, n):
    from scipy.spatial import cKDTree
    return cKDTree(px).query(np.argwhere(np.ones((n, n), bool)))[0].reshape(n, n)


def likeness(a, pic, d):
    """Correlation of the data's spectrogram a with the template's own, over the piece and its surroundings (d: distance to the track)."""
    near = d < FAR
    return float(np.corrcoef(a[near], pic[near])[0, 1])


def tuned(a, d, gamma):
    """Colour scale of one spectrogram: its median -> 0 (black), the level of its track (at least its 97 % quantile) -> 1, to the power
    gamma (> 1 darkens the noise)."""
    lo, hi = np.median(a), max(np.quantile(a[d < 0.75], 0.6), np.quantile(a, 0.97))
    return np.clip((a - lo) / (hi - lo), 0, 1) ** gamma


def mosaic(maps, dists, channel, blend, n):
    """Weighted mean of the spectrograms, each in the channel of its detector; weights exp(-d^2 / 2 blend^2), sum 1 in every pixel."""
    d2 = np.array(dists) ** 2
    w = np.exp(-(d2 - d2.min(0)) / (2 * blend ** 2))
    w /= w.sum(0)
    out = np.zeros((3, n, n))
    for v, x, c in zip(maps, w, channel):
        out[c] += x * v
    return out


def prepare(cfg, tgt, maps=None, curves=None):
    """What the image alone decides -> its curves (found here unless given) and their pieces (cut); sets m["rows"], the rows per unit of ln f."""
    m, n, fr = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"]
    m["rows"] = n / np.log(fr[1] / fr[0])
    curves = contours(cfg, tgt, maps) if curves is None else curves
    pieces = cut(curves, m, n, fr)
    if not pieces:
        raise NoContour("no contour found in the image: lower min_curve or try another contours setting")
    return curves, pieces


def dry_run(cfg, tgt, stop):
    """The run stopped before any data is read, its figures in output_dir/dry_run. stop: contours (contours.png) or templates (also
    ideal.png, all the templates together; templates.png; waveforms.png, every one; match.png; bank.hdf)."""
    from gwarhol import modelled_figures as figures
    m, n, fr, q = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"], cfg["transform"]["q"]
    out, maps = os.path.join(cfg["output_dir"], "dry_run"), {}
    os.makedirs(out, exist_ok=True)
    curves, pieces = prepare(cfg, tgt, maps)
    figures.contours(cfg, tgt, curves, maps, f"{out}/contours.png")
    print(f"{len(curves)} contours" + (" (max_curves reached: weaker lines were dropped)" if len(curves) >= m["max_curves"] else "") +
          f", {sum(len(p[0]) for p in pieces)} pieces", flush=True)
    if stop == "templates":
        bank = write_bank(f"{out}/bank.hdf", pieces, m, n, fr)
        nodes = [{"curve": i, "lam": float(l), "dlnf": 0.0, "stretch": 1.0, "column": float(x)} for i, (_, cols) in enumerate(pieces)
                 for l, x in enumerate(cols)]                         # one template per piece, as if each had been found exactly
        pics = [picture(c, pieces, m, n, fr, q)[0] for c in nodes]
        res = {"triggers": nodes, "tracks": [pixels(c, pieces, m, n, fr) for c in nodes], "pieces": pieces, "bank": bank, "pictures": pics,
               "ideal": np.max(pics, 0), "templates": len(bank)}
        figures.ideal(cfg, res, f"{out}/ideal.png")
        for f in (figures.templates, figures.waveforms, figures.match):
            if cfg["outputs"][f.__name__]:
                f(cfg, res, f"{out}/{f.__name__}.png")
        print(f"{len(bank)} templates", flush=True)
    print(f"dry run: stopped after the {stop}, see {out}", flush=True)


def run(cfg, tgt, gps0, gps1):
    """-> dict: image and control (3, n, n), the triggers, pieces, sources and spectrograms."""
    pieces = prepare(cfg, tgt)[1]
    found, stretches, sources = scan(cfg, [pieces], gps0, gps1)
    return compose(cfg, pieces, *found[0], stretches, sources, gps0, gps1)


def scan(cfg, images, gps0, gps1):
    """One search for several images (their pieces): the data are read, conditioned and filtered once, with all the templates in one bank.
    -> per image its bank and its triggers [(stretch index, triggers)], as if searched alone; the stretches of data; their sources."""
    from gwarhol.data import strain, valid_segments
    m, n, fr, q = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"], cfg["transform"]["q"]
    dets, work = cfg["data"]["detectors"], os.path.join(cfg["output_dir"], "search")
    os.makedirs(work, exist_ok=True)
    pieces = [p for image in images for p in image]
    bank = write_bank(f"{work}/bank.hdf", pieces, m, n, fr)
    print(f"{len(pieces)} contours, {sum(len(p[0]) for p in pieces)} pieces, {len(bank)} templates", flush=True)
    stretches, jobs, sources = [], [], {}
    for det in dets:                                                  # every valid stretch of every detector: one pycbc_inspiral
        for a, b in valid_segments(det, gps0 - PAD, gps1 + PAD):
            if b - a < MIN_SEGMENT:
                continue
            ts, src = strain(det, a, b)
            sources.setdefault(det, src)
            tag = f"{det}_{int(a)}"
            jobs.append((tag, *search(tag, ts, int(np.ceil(a)) + MARGIN, int(np.floor(b)) - MARGIN, pieces, f"{work}/bank.hdf", m, q, work)))
            stretches.append((det, float(ts.t0.value), float(ts.t0.value + ts.duration.value), white(ts)))
    if not jobs:
        raise ValueError(f"no detector has {MIN_SEGMENT} s of data in GPS {gps0}-{gps1}")
    trigs, half = [], n * m["dt"] + MARGIN
    for i, (tag, proc, out) in enumerate(jobs):
        if proc.wait() != 0:
            raise RuntimeError(f"pycbc_inspiral failed, see {work}/{tag}.log:\n" + open(f"{work}/{tag}.log").read()[-1000:])
        os.remove(f"{work}/{tag}_strain.hdf")                         # a copy of the cached strain, over 100 MB
        t = triggers(out)
        ok = (t["time"] > max(gps0, stretches[i][1] + half)) & (t["time"] < min(gps1, stretches[i][2] - half))
        trigs.append((i, {k: v[ok] for k, v in t.items()}))
        print(f"{tag}: {ok.sum()} triggers", flush=True)

    found, first = [], np.r_[0, np.cumsum([len(image) for image in images])]
    for c0, c1 in zip(first, first[1:]):                              # an image's curves, so its templates, are consecutive in the bank
        b0, b1 = np.searchsorted(bank[:, 0], [c0, c1])
        own = [(i, (t["template"] >= b0) & (t["template"] < b1), t) for i, t in trigs]
        found.append((bank[b0:b1] - [c0, 0, 0, 0], [(i, {**{k: v[ok] for k, v in t.items()}, "template": t["template"][ok] - b0}) for i, ok, t in own]))
    return found, stretches, sources


def compose(cfg, pieces, bank, trigs, stretches, sources, gps0, gps1):
    """The image made of the best triggers of its pieces: what run returns."""
    from concurrent.futures import ThreadPoolExecutor
    m, n, fr, q = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"], cfg["transform"]["q"]
    dets = cfg["data"]["detectors"]
    key = lambda c: (c["curve"], c["lam"], c["dlnf"], c["stretch"])
    start = lambda c: c["gps"] - (c["column"] + 0.5) * m["dt"]        # GPS time of the image's left side
    pics, seen, shown = {}, {}, {}                                    # by template; by template and trigger

    def template(c):
        if key(c) not in pics:
            pics[key(c)] = (*picture(c, pieces, m, n, fr, q), distance(pixels(c, pieces, m, n, fr), n))
        return pics[key(c)]

    def look(c):
        pic, tr, d = template(c)
        near = np.flatnonzero((d < FAR).any(1))
        r = slice(near[0], near[-1] + 1)
        a = amplitude(stretches[c["stretch_index"]][3], start(c), m, n, fr, tiles(tr, m, n, fr, q), 2.0, rows=r)
        return likeness(a, pic[r], d[r])

    def select(sets):
        """The best trigger of every piece: of the followup best-ranked ones, the most alike."""
        out = []
        for cand in candidates(sets, bank, pieces, max(m["followup"], 1)):
            if not cand:
                continue
            new = [c for c in cand if (key(c), c["stretch_index"], c["gps"]) not in seen] if len(cand) > 1 else []
            for c in new:
                template(c)                                            # not in the threads: each picture made once
            for c, x in zip(new, pool.map(look, new)):
                seen[key(c), c["stretch_index"], c["gps"]] = x
            c = max(cand, key=lambda c: seen.get((key(c), c["stretch_index"], c["gps"]), 0.0))
            out.append({**c, "detector": stretches[c["stretch_index"]][0]})
        return out

    def spectrogram(c, t=None):
        pic, tr, d = template(c)
        return amplitude(stretches[c["stretch_index"]][3], start(c) if t is None else t, m, n, fr, tiles(tr, m, n, fr, q))

    def tuned_map(c):
        k = (key(c), c["stretch_index"], c["gps"])
        if k not in shown:
            shown[k] = tuned(spectrogram(c), template(c)[2], m["gamma"])
        return shown[k]

    def build(chosen, maps):
        return mosaic(maps, [template(c)[2] for c in chosen], [dets.index(c["detector"]) for c in chosen], m["blend_px"], n)

    rng, rand, rlike, growth = np.random.default_rng(0), [], [], []
    with ThreadPoolExecutor(6) as pool:
        kept = select(trigs)
        for k in range(m["growth_steps"] - 1 if cfg["outputs"]["growth"] else 0, 0, -1):                  # the same search on the middle 1/2^k of the span
            half_span = (gps1 - gps0) / 2 ** (k + 1)
            inside = [np.abs(t["time"] - (gps0 + gps1) / 2) < half_span for _, t in trigs]
            part = select([(i, {x: v[ok] for x, v in t.items()}) for (i, t), ok in zip(trigs, inside)])
            if part:
                growth.append({"seconds": 2 * half_span, "pieces": len(part), "image": build(part, [tuned_map(c) for c in part])})
    if not kept:
        raise ValueError("no trigger: lower snr_threshold")
    maps, dists, ideal = [tuned_map(c) for c in kept], [template(c)[2] for c in kept], [template(c)[0] for c in kept]
    for c, d, pic in zip(kept, dists, ideal):
        c["likeness"] = likeness(spectrogram(c), pic, d)
        _, s0, s1, _ = stretches[c["stretch_index"]]                  # same detector, random time
        r = spectrogram(c, rng.uniform(max(gps0, s0 + MARGIN), min(gps1, s1 - MARGIN) - n * m["dt"]))
        rand.append(tuned(r, d, m["gamma"])); rlike.append(likeness(r, pic, d))
    res = {"image": build(kept, maps), "control": build(kept, rand), "triggers": kept, "ideal": np.max(ideal, 0), "maps": maps, "dists": dists,
           "pictures": ideal, "tracks": [pixels(c, pieces, m, n, fr) for c in kept], "pieces": pieces, "bank": bank, "sources": sources,
           "templates": len(bank), "span": (gps0, gps1), "stretches": stretches, "all": [(stretches[i][0], t) for i, t in trigs],
           "likeness": [float(np.median([c["likeness"] for c in kept])), float(np.median(rlike))]}
    lines = np.exp(-np.min(dists, 0) ** 2 / 2).ravel()                # the contours, 1 px wide whatever the tiles
    score = lambda x: float(np.corrcoef(x.sum(0).ravel(), lines)[0, 1])
    res["score"] = [score(res["image"]), score(res["control"])]
    res["growth"] = growth + [{"seconds": gps1 - gps0, "pieces": len(kept), "image": res["image"]}]
    for g in res["growth"]:
        g["score"] = score(g["image"])
    return res


def summary(cfg, tgt, res, img, grey, ctl, path):
    """Target, templates in the colour of their best detector, image, detectors summed, control."""
    from gwarhol.report import CHANNEL_COLOURS, PRD, plt
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(1, 5, figsize=(9.0, 2.1), layout="constrained")
    for a, x, t in zip(ax, (tgt, np.zeros_like(tgt), img, grey, ctl),
                       ("target", "templates, by detector", "data at the triggers", "all detectors", "same, random times")):
        a.imshow(x.transpose(1, 2, 0), origin="lower", interpolation="nearest")
        a.set_xlabel(t); a.set_xticks([]); a.set_yticks([])
    for c, p in zip(res["triggers"], res["tracks"]):
        ax[1].plot(p[:, 1], p[:, 0], color=CHANNEL_COLOURS[cfg["data"]["detectors"].index(c["detector"])], lw=1)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write(cfg, tgt, res):
    """run.json (every trigger) and the outputs that are on: output.png, output_all.png (detectors summed), control.png (the same at random
    times), target.png, channels.png, summary.png and the figures of modelled_figures.py."""
    import json
    from PIL import Image
    from gwarhol import modelled_figures
    from gwarhol.animate import SCALE
    from gwarhol.report import channel_figure, plt, rgb
    out, n, dets, on = cfg["output_dir"], tgt.shape[1], cfg["data"]["detectors"], cfg["outputs"]
    img = np.clip(res["image"] / np.quantile(res["image"].max(0), 0.995), 0, 1)
    top = np.quantile(res["image"].sum(0), 0.995)                     # one scale for the image and its control
    grey, ctl = (plt.get_cmap("magma")(np.clip(res[k].sum(0) / top, 0, 1))[..., :3].transpose(2, 0, 1) for k in ("image", "control"))
    for name, x in (("output", img), ("output_all", grey), ("control", ctl), ("target", tgt)):
        if on[name]:
            Image.fromarray(rgb(x)).resize((n * SCALE, n * SCALE), Image.NEAREST).save(f"{out}/{name}.png")
    if on["channels"]:
        channel_figure(cfg, img, f"{out}/channels.png")
    if on["summary"]:
        summary(cfg, tgt, res, img, grey, ctl, f"{out}/summary.png")
    json.dump({"config": cfg, **{k: res[k] for k in ("sources", "templates", "score", "likeness", "triggers")},
               "growth": [{k: v for k, v in g.items() if k != "image"} for g in res["growth"]]}, open(f"{out}/run.json", "w"), indent=1)
    modelled_figures.write(cfg, res, out)
    snr = [c["snr"] for c in res["triggers"]]
    print(f"{len(snr)} triggers, SNR median {np.median(snr):.1f}, max {max(snr):.1f}; " +
          ", ".join(f"{d} {sum(c['detector'] == d for c in res['triggers'])}" for d in dets) +
          f"; likeness {res['likeness'][0]:.2f} (random times {res['likeness'][1]:.2f}); image score {res['score'][0]:.3f} (random times {res['score'][1]:.3f})", flush=True)


def main_batch(cfg, images, curves=None):
    """Several images (paths) with the options of one config, one search for all of them (scan). Each is written as a run of its own in
    output_dir/<file name>; curves: those of every image, if already known; -> the images left out, those without a contour."""
    from gwarhol.data import span
    from gwarhol.image import load_target
    i, gps, jobs, empty = cfg["input"], span(cfg["data"]), [], []
    for k, path in enumerate(images):
        c = {**cfg, "input": {**i, "image": path}, "output_dir": os.path.join(cfg["output_dir"], os.path.splitext(os.path.basename(path))[0])}
        tgt = load_target(path, i["kind"], cfg["transform"]["pixels"], i.get("fill", "white"), i.get("crop"))
        try:
            jobs.append((c, tgt, prepare(c, tgt, curves=curves and curves[k])[1]))
        except NoContour:
            empty.append(path)
    if jobs:
        found, stretches, sources = scan(cfg, [p for _, _, p in jobs], *gps)
        for (c, tgt, pieces), (bank, trigs) in zip(jobs, found):
            os.makedirs(c["output_dir"], exist_ok=True)
            write(c, tgt, compose(c, pieces, bank, trigs, stretches, sources, *gps))
    return empty


def main(cfg, stop=None):
    """stop: contours | templates, the dry runs; None: the whole search."""
    from gwarhol.data import span
    from gwarhol.image import load_target
    i = cfg["input"]
    if "audio" in i:                                                  # a sound instead of an image
        from gwarhol import audio
        audio.dry_run(cfg, stop) if stop else audio.run(cfg)
        return
    tgt = load_target(i["image"], i["kind"], cfg["transform"]["pixels"], i.get("fill", "white"), i.get("crop"))
    if stop:
        dry_run(cfg, tgt, stop)
    else:
        write(cfg, tgt, run(cfg, tgt, *span(cfg["data"])))
