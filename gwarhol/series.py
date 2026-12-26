"""Unmodelled mode (rearrange.mode: unmodelled, GWarhol unmodelled): a search over a whole span of data, rebuilt piece by piece. The image's contours
(U^2-Net + DexiNed for photos, the strokes' skeleton for drawings) are cut into short pieces, as in modelled mode. The spectrogram of
every detector's span, at Q = RIDGE_Q, is put through the Sato ridge filter (the structures of method chunk); a piece's candidates are
where the ridges follow its track best (time free, frequency shifted by shifts_px), the most alike in the spectrogram is kept, and a
stretch of data serves one piece only. The image is a mosaic of the detectors' spectrograms at these triggers, each weighing most
near its own piece; with the same recipe at random times (control.png) no figure appears. Modelled mode's own helpers are reused
(gwarhol.modelled: pieces, spectrograms, mosaic), not changed."""
import json
import os
import numpy as np
from PIL import Image, ImageDraw
from gwarhol.modelled import (FAR, MARGIN, MIN_SEGMENT, PAD, amplitude, cut, distance, likeness, mosaic, picture, pixels, tiles, tuned,
                              white)

RIDGE_Q = 8.0           # Q of the spectrograms the ridges are looked for in
RIDGE_GAP = 0.5         # s: a used trigger excludes the other pieces' candidates this close in the same stretch
PIECE_COLS = 13         # pieces per row of pieces.png
CROP = 16               # px: half side of the data shown around a piece in pieces.png


def how(cfg, s):
    """The contours setting with auto resolved: adaptive for photos, strokes for drawings."""
    return {"auto": "adaptive" if cfg["input"]["kind"] == "photo" else "strokes"}.get(s["contours"], s["contours"])


def contours(cfg, tgt, s):
    """Curves of the image as (points (row, col), closed): DexiNed lines ranked by strength and subject (adaptive), DexiNed + U^2-Net
    (ml: background dropped), the borders between dark and light (silhouette), or the skeleton of the strokes."""
    from skimage.morphology import skeletonize
    from gwarhol.adaptive import curves
    from gwarhol.contours import chain, feature_curves, silhouette_curves
    inp, n = cfg["input"], tgt.shape[1]
    if how(cfg, s) == "adaptive":
        return curves(inp["image"], inp["kind"], n, inp.get("fill", "white"), s, inp.get("crop"))
    if how(cfg, s) == "ml":
        return feature_curves(inp["image"], inp["kind"], n, inp.get("fill", "white"), s, inp.get("crop"))
    if how(cfg, s) == "silhouette":
        return silhouette_curves(inp["image"], inp["kind"], n, inp.get("fill", "white"), s, inp.get("crop"))
    return chain(skeletonize(tgt.mean(0) > 0.4), s["max_curves"], s["min_curve"])


def track_scores(R, rows, dx):
    """Mean of the ridge map R (rows, columns) along a track (rows, dx: columns from its centroid), the centroid at every column;
    -inf where the track would leave the map."""
    lo, hi = -dx.min(), R.shape[1] - dx.max()
    out = np.full(R.shape[1], -np.inf)
    t = np.arange(lo, hi)
    out[lo:hi] = R[rows[:, None], t[None, :] + dx[:, None]].mean(0)
    return out


def fresh(cands, used):
    """Candidates not within RIDGE_GAP s of a used trigger (stretch index, GPS) of the same stretch."""
    return [c for c in cands if all(c["stretch_index"] != i or abs(c["gps"] - g) >= RIDGE_GAP for i, g in used)]


def spectrogram(w, a, b, s, n, frange, q):
    """One detector's whitened series over [a, b) at Q = q, in windows of n dt put end to end: (n, columns), column 0 starting at a."""
    step = n * s["dt"]
    return np.concatenate([amplitude(w, t, s, n, frange, q, margin=2.0) for t in np.arange(a, b - step + 1e-9, step)], 1)


def sato_z(x):
    """The Sato ridge filter (structures.RIDGE_SIGMAS) of a spectrogram, in robust z-scores."""
    from skimage.filters import sato
    from gwarhol.structures import MAD_GAUSS, RIDGE_SIGMAS
    r = sato(x, sigmas=RIDGE_SIGMAS, black_ridges=False)
    med = np.median(r)
    return (r - med) / (MAD_GAUSS * np.median(np.abs(r - med)))


def ridge_map(w, a, b, s, n, frange):
    """ridge: sato. Ridges of one detector's whitened series over [a, b): spectrogram at Q = RIDGE_Q through the Sato filter, in robust
    z-scores: (n, columns), column 0 starting at a."""
    return sato_z(spectrogram(w, a, b, s, n, frange, RIDGE_Q)).astype(np.float32)


def ridge_scores(R, pieces, s, n, frange, skip=()):
    """Every node of every piece but those in skip ((curve, node) pairs), at every shift of shifts_px: ((curve, node, dlnf), its
    track_scores in the ridge map R)."""
    px, out = np.log(frange[1] / frange[0]) / n, []
    for c, (nodes, _) in enumerate(pieces):
        for j in range(len(nodes)):
            if (c, j) in skip:
                continue
            p = pixels({"curve": c, "lam": j, "dlnf": 0.0, "stretch": 1.0, "column": 0.0}, pieces, s, n, frange)
            for sh in s["shifts_px"]:
                rows = np.round(p[:, 0]).astype(int) + int(sh)
                if rows.min() >= 0 and rows.max() < n:
                    out.append(((c, j, sh * px), track_scores(R, rows, np.round(p[:, 1]).astype(int))))
    return out


def ridge_candidates(scored, pieces, s, k, lo, hi):
    """scored: per stretch (its ridge_scores, GPS of its map's column 0) -> per node its k best placements with the centroid in
    [lo, hi], at most one per second and stretch per shift, best first (z: mean ridge z-score along the track)."""
    first = np.r_[0, np.cumsum([len(p[0]) for p in pieces])]
    out, sep = [[] for _ in range(first[-1])], int(round(1 / s["dt"]))
    for i, (sc, a) in enumerate(scored):
        if not sc:
            continue
        t = a + (np.arange(len(sc[0][1])) + 0.5) * s["dt"]
        ok = (t >= lo) & (t <= hi)
        for (c, j, dlnf), x in sc:
            x = np.where(ok, x, -np.inf)
            for _ in range(k):
                b = int(np.argmax(x))
                if not np.isfinite(x[b]):
                    break
                out[first[c] + j].append({"node": int(first[c] + j), "stretch_index": i, "gps": float(t[b]), "z": float(x[b]),
                                          "curve": c, "lam": float(j), "dlnf": float(dlnf), "stretch": 1.0, "column": float(pieces[c][1][j])})
                x[max(b - sep, 0):b + sep + 1] = -np.inf
    return [sorted(x, key=lambda c: -c["z"])[:k] for x in out]


def reuse(new, old, keep_px):
    """For each new track ((m, 2) pixels), the index of the old track within keep_px of it (mean nearest-point distance, both ways), or
    None; an old track serves one new track only, the closest pairs first."""
    def d(a, b):
        e = np.hypot(*(np.asarray(a, float)[:, None, :] - np.asarray(b, float)[None, :, :]).transpose(2, 0, 1))
        return (e.min(1).mean() + e.min(0).mean()) / 2
    pairs = sorted((d(a, b), i, j) for i, a in enumerate(new) for j, b in enumerate(old))
    out, taken = [None] * len(new), set()
    for x, i, j in pairs:
        if x <= keep_px and out[i] is None and j not in taken:
            out[i] = j
            taken.add(j)
    return out


def node_tracks(pieces, s, n, frange):
    """Track of every piece (curve by curve, node by node) where it lies in the image, as pixels() gives a trigger's."""
    return [pixels({"curve": c, "lam": float(j), "dlnf": 0.0, "stretch": 1.0, "column": float(cols[j])}, pieces, s, n, frange)
            for c, (nodes, cols) in enumerate(pieces) for j in range(len(nodes))]


def carry(old, c, j, node, col):
    """An earlier trigger given to piece (c, j) at column col: same data time, so its data follow the piece across columns; "ref" is
    where those data lie in the image (the old track moved in time only), what the next frame compares its pieces with."""
    keep = {k: v for k, v in old.items() if k not in ("track", "detector", "likeness")}
    return keep | {"node": node, "curve": c, "lam": float(j), "column": col, "ref": old["track"] + [0, col - old["column"]]}


def run(cfg, tgt, gps0, gps1):
    """-> dict: image and control (3, n, n), the triggers, pieces and spectrograms."""
    return search(cfg, prepare(cfg, gps0, gps1), tgt)


def prepare(cfg, gps0, gps1):
    """What does not depend on the image, done once (for a video, once for all frames): every valid stretch of every detector, whitened,
    and its ridge map with the GPS time of its column 0."""
    from concurrent.futures import ThreadPoolExecutor
    from gwarhol import ridge_net
    from gwarhol.data import strain, valid_segments
    s, n, fr = cfg["rearrange"]["unmodelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"]
    s["rows"] = n / np.log(fr[1] / fr[0])                             # rows per unit of ln f
    stretches, sources, dets = [], {}, cfg["data"]["detectors"]
    for det in dets:                                                  # every valid stretch of every detector
        for a, b in valid_segments(det, gps0 - PAD, gps1 + PAD):
            if b - a >= MIN_SEGMENT:
                ts, sources[det] = strain(det, a, b)
                stretches.append((det, float(ts.t0.value), float(ts.t0.value + ts.duration.value), white(ts)))
    if not stretches:
        raise ValueError(f"no detector has {MIN_SEGMENT} s of data in GPS {gps0}-{gps1}")

    def ridges(st):
        a, b = max(gps0 - n * s["dt"], st[1] + 2 * MARGIN), min(gps1 + n * s["dt"], st[2] - 2 * MARGIN)
        return (ridge_net.ridge_map if s["ridge"] == "ml" else ridge_map)(st[3], a, b, s, n, fr), a

    with ThreadPoolExecutor(len(stretches)) as pool:
        maps = list(pool.map(ridges, stretches))
    return {"stretches": stretches, "sources": sources, "maps": maps, "span": (gps0, gps1)}


def search(cfg, prep, tgt, keep=None, extras=True):
    """One image from the prepared data -> dict: image and control (3, n, n), the triggers, pieces and spectrograms. keep: earlier
    triggers, each with its "track"; a piece whose track lies within video.keep_px of one takes that trigger's data (same image
    window) instead of a search. extras=False: no control, likeness or growth (frames of a video)."""
    from concurrent.futures import ThreadPoolExecutor
    s, n, fr, q = cfg["rearrange"]["unmodelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"], cfg["transform"]["q"]
    dets, stretches, sources, (gps0, gps1) = cfg["data"]["detectors"], prep["stretches"], prep["sources"], prep["span"]
    from gwarhol import adaptive
    pieces = (adaptive.cut if how(cfg, s) == "adaptive" else cut)(contours(cfg, tgt, s), s, n, fr)
    if not pieces:
        raise ValueError("no contour found in the image: lower min_curve or try another contours setting")
    print(f"{len(pieces)} contours, {sum(len(p[0]) for p in pieces)} pieces", flush=True)
    half = n * s["dt"] + MARGIN
    nodes = [(c, j) for c, (nd, _) in enumerate(pieces) for j in range(len(nd))]
    kept_old = {}                                                     # (curve, node) -> earlier trigger moved to this piece
    if keep:
        for (c, j), i in zip(nodes, reuse(node_tracks(pieces, s, n, fr), [k["track"] for k in keep], cfg["video"]["keep_px"])):
            if i is not None:
                kept_old[c, j] = carry(keep[i], c, j, nodes.index((c, j)), float(pieces[c][1][j]))
    with ThreadPoolExecutor(len(stretches)) as pool:                  # every ridge map scored once for this image's pieces
        scored = list(pool.map(lambda m: (ridge_scores(m[0], pieces, s, n, fr, set(kept_old)), m[1]), prep["maps"]))
    for st, (sc, _) in zip(stretches, scored):
        print(f"{st[0]}: ridge map of {len(sc[0][1]) * s['dt'] if sc else 0:.0f} s, {len(sc)} tracks scored", flush=True)

    key = lambda c: (c["curve"], c["lam"], c["dlnf"])
    start = lambda c: c["gps"] - (c["column"] + 0.5) * s["dt"]        # GPS time of the image's left side
    pics, seen, shown = {}, {}, {}

    def template(c):
        if key(c) not in pics:
            pics[key(c)] = (*picture(c, pieces, s, n, fr, q), distance(pixels(c, pieces, s, n, fr), n))
        return pics[key(c)]

    def look(c):
        pic, tr, d = template(c)
        near = np.flatnonzero((d < FAR).any(1))
        r = slice(near[0], near[-1] + 1)
        a = amplitude(stretches[c["stretch_index"]][3], start(c), s, n, fr, tiles(tr, s, n, fr, q), 2.0, rows=r)
        return likeness(a, pic[r], d[r])

    def select(cands):
        """The best trigger of every piece: of the followup best ones, the most alike; the pieces with the highest z choose first, and a
        stretch of data serves one piece only."""
        out = [{**c, "detector": stretches[c["stretch_index"]][0]} for c in kept_old.values()]
        used = [(c["stretch_index"], c["gps"]) for c in out]
        for cand in sorted(cands, key=lambda x: -x[0]["z"] if x else 0):
            cand = fresh(cand, used)
            if not cand:
                continue
            new = [c for c in cand if (key(c), c["stretch_index"], c["gps"]) not in seen] if len(cand) > 1 else []
            for c in new:
                template(c)                                            # not in the threads: each picture made once
            for c, x in zip(new, pool.map(look, new)):
                seen[key(c), c["stretch_index"], c["gps"]] = x
            c = max(cand, key=lambda c: seen.get((key(c), c["stretch_index"], c["gps"]), 0.0))
            out.append({**c, "detector": stretches[c["stretch_index"]][0]})
            used.append((c["stretch_index"], c["gps"]))
        return sorted(out, key=lambda c: (c["curve"], c["lam"]))

    def spectrogram(c, t=None):
        pic, tr, d = template(c)
        return amplitude(stretches[c["stretch_index"]][3], start(c) if t is None else t, s, n, fr, tiles(tr, s, n, fr, q))

    def tuned_map(c):
        k = (key(c), c["stretch_index"], c["gps"])
        if k not in shown:
            shown[k] = tuned(spectrogram(c), template(c)[2], s["gamma"])
        return shown[k]

    def build(chosen, maps):
        return mosaic(maps, [template(c)[2] for c in chosen], [dets.index(c["detector"]) for c in chosen], s["blend_px"], n)

    mid, k = (gps0 + gps1) / 2, max(s["followup"], 1)
    rng, rand, rlike, growth = np.random.default_rng(0), [], [], []
    with ThreadPoolExecutor(6) as pool:
        kept = select(ridge_candidates(scored, pieces, s, k, gps0 + half, gps1 - half))
        for g in range(s["growth_steps"] - 1 if extras and cfg["outputs"].get("growth") else 0, 0, -1):   # the same search on the middle 1/2^g of the span
            h = (gps1 - gps0) / 2 ** (g + 1)
            part = select(ridge_candidates(scored, pieces, s, k, max(mid - h, gps0 + half), min(mid + h, gps1 - half)))
            if part:
                growth.append({"seconds": 2 * h, "pieces": len(part), "image": build(part, [tuned_map(c) for c in part])})
    if not kept:
        raise ValueError("no candidate: the span is shorter than the image or the detectors have no data")
    maps, dists, ideal = [tuned_map(c) for c in kept], [template(c)[2] for c in kept], [template(c)[0] for c in kept]
    for c, d, pic in zip(kept, dists, ideal) if extras else ():
        c["likeness"] = likeness(spectrogram(c), pic, d)
        _, s0, s1, _ = stretches[c["stretch_index"]]                  # same detector, random time
        r = spectrogram(c, rng.uniform(max(gps0, s0 + MARGIN), min(gps1, s1 - MARGIN) - n * s["dt"]))
        rand.append(tuned(r, d, s["gamma"])); rlike.append(likeness(r, pic, d))
    res = {"image": build(kept, maps), "control": build(kept, rand) if extras else None, "triggers": kept, "maps": maps, "dists": dists,
           "tracks": [pixels(c, pieces, s, n, fr) for c in kept], "pieces": pieces, "sources": sources, "span": (gps0, gps1),
           "reused": len(kept_old)}
    res["keep"] = [{**c, "track": c.pop("ref") if "ref" in c else t} for c, t in zip(kept, res["tracks"])]   # what the next frame reuses
    if extras:
        res["likeness"] = [float(np.median([c["likeness"] for c in kept])), float(np.median(rlike))]
    lines = np.exp(-np.min(dists, 0) ** 2 / 2).ravel()                # the contours, 1 px wide whatever the tiles
    score = lambda x: float(np.corrcoef(x.sum(0).ravel(), lines)[0, 1])
    res["score"] = [score(res["image"]), score(res["control"]) if extras else None]
    res["growth"] = growth + [{"seconds": gps1 - gps0, "pieces": len(kept), "image": res["image"]}]
    for g in res["growth"]:
        g["score"] = score(g["image"])
    return res


def summary(cfg, tgt, res, img, grey, ctl, path):
    """Target, pieces in the colour of their trigger's detector, image, detectors summed, control."""
    from gwarhol.report import CHANNEL_COLOURS, PRD, plt
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(1, 5, figsize=(9.0, 2.1), layout="constrained")
    for a, x, t in zip(ax, (tgt, np.zeros_like(tgt), img, grey, ctl),
                       ("target", "pieces, by detector", "data at the triggers", "all detectors", "same, random times")):
        a.imshow(x.transpose(1, 2, 0), origin="lower", interpolation="nearest")
        a.set_xlabel(t); a.set_xticks([]); a.set_yticks([])
    for c, p in zip(res["triggers"], res["tracks"]):
        ax[1].plot(p[:, 1], p[:, 0], color=CHANNEL_COLOURS[cfg["data"]["detectors"].index(c["detector"])], lw=1)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def reconstruction(cfg, res, path):
    """As modelled mode's: left, the spectrogram of the current trigger in its detector's colour, the piece's place boxed; right, the
    mosaic of the triggers so far. Triggers by increasing likeness."""
    from gwarhol.modelled_figures import GIF_FRAMES, GIF_S, HOLD_S, PANEL, _font, _tile
    s, n, dets = cfg["rearrange"]["unmodelled"], cfg["transform"]["pixels"], cfg["data"]["detectors"]
    trig = res["triggers"]
    order = np.argsort([c["likeness"] for c in trig])
    ch = np.array([dets.index(c["detector"]) for c in trig])
    top = np.quantile(res["image"].max(0), 0.995)
    steps = np.unique(np.round(np.linspace(1, len(order), min(len(order), GIF_FRAMES))).astype(int))
    big, small = _font(17), _font(14)
    frames, w, h, px = [], 2 * PANEL + 48, PANEL + 84, PANEL / n
    for i in steps:
        now, k = order[:i], order[i - 1]
        c, x = trig[k], np.zeros((3, n, n))
        x[ch[k]] = res["maps"][k]
        y = mosaic([res["maps"][j] for j in now], [res["dists"][j] for j in now], ch[now], s["blend_px"], n) / top
        f = Image.new("RGB", (w, h), "black")
        f.paste(_tile(x), (16, 44)); f.paste(_tile(y), (32 + PANEL, 44))
        d = ImageDraw.Draw(f)
        p = res["tracks"][k]
        (r0, q0), (r1, q1) = p.min(0) - 3, p.max(0) + 3                # a box: the track itself would hide the signal
        x0, x1, y0, y1 = 16 + (q0 + 0.5) * px, 16 + (q1 + 0.5) * px, 44 + (n - r1 - 0.5) * px, 44 + (n - r0 - 0.5) * px
        d.rectangle((max(x0, 16), max(y0, 44), min(x1, 15 + PANEL), min(y1, 43 + PANEL)), outline="white")
        d.text((16, 12), "Best trigger of the piece", font=big, fill="white")
        d.text((32 + PANEL, 12), f"Mosaic: {i} of {len(order)} triggers", font=big, fill="white")
        d.text((16, h - 32), f"{c['detector']}   GPS {c['gps']:.2f}   ridge z {c['z']:.1f}", font=small, fill="white")
        for j, (det, rgb) in enumerate(zip(dets, ((255, 70, 70), (70, 255, 70), (110, 110, 255)))):
            d.text((32 + PANEL + 60 * j, h - 32), det, font=small, fill=rgb)
        frames.append(f)
    ref = Image.new("RGB", (w, h * min(len(frames), 8)))               # one palette for all frames: no flicker
    for j, i in enumerate(np.linspace(0, len(frames) - 1, min(len(frames), 8)).astype(int)):
        ref.paste(frames[i], (0, j * h))
    pal = ref.quantize(256)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    ms = max(int(1000 * GIF_S / len(frames)), 40)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[ms] * (len(frames) - 1) + [int(1000 * HOLD_S)], loop=0)


def pieces(cfg, res, path):
    """Every piece, along its contour: above, the data's spectrogram taken for it (its trigger, CROP px around the piece, its own colour
    scale), framed in its detector's colour; below, the piece's track, coloured by its mean frequency."""
    from matplotlib.colors import LogNorm
    from gwarhol.report import CHANNEL_COLOURS, FREQ_TICKS, PRD, plt
    n, fr, dets = cfg["transform"]["pixels"], cfg["transform"]["frange"], cfg["data"]["detectors"]
    k = len(res["triggers"])
    rows = -(-k // PIECE_COLS)
    norm, cmap = LogNorm(fr[0], fr[1]), plt.get_cmap("turbo")
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(2 * rows + 1, PIECE_COLS, figsize=(1.0 * PIECE_COLS, 1.55 * rows + 0.6), squeeze=False,
                           gridspec_kw={"height_ratios": [2, 1] * rows + [0.5], "hspace": 0.05, "wspace": 0.05})
    for a in ax.ravel():
        a.set_axis_off()
    for i, (c, p, x) in enumerate(zip(res["triggers"], res["tracks"], res["maps"])):
        top, bottom = ax[2 * (i // PIECE_COLS), i % PIECE_COLS], ax[2 * (i // PIECE_COLS) + 1, i % PIECE_COLS]
        r0, c0 = np.clip(p.mean(0), CROP - 0.5, n - CROP - 0.5)
        f = fr[0] * (fr[1] / fr[0]) ** ((p[:, 0].mean() + 0.5) / n)
        top.imshow(x, origin="lower", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        top.set_xlim(c0 - CROP, c0 + CROP); top.set_ylim(r0 - CROP, r0 + CROP)
        top.set_axis_on(); top.set_xticks([]); top.set_yticks([])
        top.spines[:].set_color(CHANNEL_COLOURS[dets.index(c["detector"])]); top.spines[:].set_linewidth(1.5)
        top.text(0.04, 0.96, str(i), transform=top.transAxes, color="white", fontsize=6, va="top")
        top.text(0.96, 0.96, c["detector"], transform=top.transAxes, color="white", fontsize=6, va="top", ha="right")
        pr, pc = p.mean(0)                                            # the track whole, even at the image's edge
        bottom.plot(p[:, 1], p[:, 0], color=cmap(norm(f)), lw=2, solid_capstyle="round")
        bottom.set_xlim(pc - CROP, pc + CROP); bottom.set_ylim(pr - CROP / 2, pr + CROP / 2)
        bottom.text(0.96, 0.02, f"{f:.0f} Hz", transform=bottom.transAxes, fontsize=6, ha="right", color="0.3")
    ax[-1, 0].text(0, 0.5, f"{k} pieces, {len(res['pieces'])} contour{'s' if len(res['pieces']) > 1 else ''}; data framed in the colour of its "
                   f"detector ({', '.join(dets)}); ridge z median {np.median([c['z'] for c in res['triggers']]):.1f}",
                   transform=ax[-1, 0].transAxes, fontsize=8)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax[-1, PIECE_COLS - 4:], orientation="horizontal", fraction=0.9, aspect=12)
    ticks = [f for f in FREQ_TICKS if fr[0] <= f <= fr[1]]
    cb.set_ticks(ticks, labels=[str(f) for f in ticks]); cb.ax.minorticks_off()
    cb.set_label("frequency (Hz)", fontsize=7); cb.ax.tick_params(labelsize=6)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write(cfg, tgt, res):
    """run.json (every trigger) and the outputs that are on: output.png, output_all.png (detectors summed), control.png (the same at
    random times), target.png, channels.png, summary.png, reconstruction.gif, growth.gif (modelled mode's), pieces.png."""
    from gwarhol.animate import SCALE
    from gwarhol.modelled_figures import growth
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
    if on["reconstruction"]:
        reconstruction(cfg, res, f"{out}/reconstruction.gif")
    if on["growth"] and len(res["growth"]) > 1:
        growth(cfg, res, f"{out}/growth.gif")
    if on["pieces"]:
        pieces(cfg, res, f"{out}/pieces.png")
    json.dump({"config": cfg, **{k: res[k] for k in ("sources", "score", "likeness", "triggers")},
               "growth": [{k: v for k, v in g.items() if k != "image"} for g in res["growth"]]}, open(f"{out}/run.json", "w"), indent=1)
    z = [c["z"] for c in res["triggers"]]
    print(f"{len(z)} triggers, ridge z median {np.median(z):.1f}, max {max(z):.1f}; " +
          ", ".join(f"{d} {sum(c['detector'] == d for c in res['triggers'])}" for d in dets) +
          f"; likeness {res['likeness'][0]:.2f} (random times {res['likeness'][1]:.2f}); image score {res['score'][0]:.3f} (random times {res['score'][1]:.3f})", flush=True)


def main(cfg):
    from gwarhol.data import span
    from gwarhol.image import load_target
    i = cfg["input"]
    os.makedirs(cfg["output_dir"], exist_ok=True)
    tgt = load_target(i["image"], i["kind"], cfg["transform"]["pixels"], i.get("fill", "white"), i.get("crop"))
    write(cfg, tgt, run(cfg, tgt, *span(cfg["data"])))
