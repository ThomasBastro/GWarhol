"""Burst mode: a mosaic of the candidates of an unmodelled burst search. The latest GWpyxel/ALBUS chirplet search (read only, path in
the config) proposes on every 1,000 s H1-L1 window of the data its candidate tracks, about 1,200 per detector: start, duration and
frequency law of each. Every candidate gives a tile, the spectrogram of the detectors in the box around its track (H1 -> red,
L1 -> green, V1 -> blue), and each part of the image gets the tile closest to it, every candidate used once.
Windows: a GWpyxel roster (same windows, guards and whitening references), made by gwpyxel.burst.frames.plan if missing.
V1 (optional): GWpyxel is written for the H1-L1 pair, so V1 is read from GWOSC, conditioned with GWpyxel's own steps against a
reference block, and searched as a pair of itself (each detector's candidates use its own data only)."""
import glob
import json
import os
import sys
from multiprocessing import Pool
import numpy as np

FS, GUARD, DURATION = 4096, 64, 1000    # Hz, s, s: GWpyxel's observation (gwpyxel.burst.frames)
BLOCK = DURATION + 2 * GUARD           # s read per window
RES = (1 / 64, 1 / 16, 1 / 4, 1.0, 4.0)  # s: windows of the power maps a tile is cut from
F_LOW, F_HIGH = 20.0, 2000.0            # Hz: the search band
BRIGHT = 25.0                           # power (noise median 1) shown at full brightness
OVER = 4                                # a tile pixel averages OVER x OVER samples of the map: thin tracks are not missed
CANDIDATES = 64                         # nearest candidates kept per image tile before the unique assignment
GROUT = 0.06                            # brightness of the joints between tiles
# Blocks of GWpyxel's per-detector bank (gwpyxel.modules.analysis.chirplet.gpu.banks.paired), in order: name, rows. Scores are on
# one scale within a block only, so candidates are ranked within their block.
FAMILIES = (("burst", 256), ("chirplet 6 s", 128), ("chirplet 12 s", 128), ("chirplet 24 s", 128), ("chirplet 48 s", 128),
            ("chirplet 96 s", 128), ("medium 48 s", 128), ("long 192 s", 128), ("ridge 320 s", 64))
EDGES = np.cumsum([n for _, n in FAMILIES])


def search(cfg, gps0, gps1):
    """GPU: the chirplet proposals of every roster window inside [gps0, gps1], each saved as search/<job>.npz (bank (sites, n, 8) rows
    mid, span (s from the window start), five coefficients of f(u) in Hz for u in [-1, 1], score; x: the conditioned data (float16);
    sites: the detectors)."""
    import pandas as pd
    import torch
    from pathlib import Path
    b = cfg["rearrange"]["burst"]
    sys.path.insert(0, b["gwpyxel"])
    from gwpyxel.burst import frames
    from gwpyxel.modules.analysis.chirplet.conditioning import condition, project
    from gwpyxel.modules.analysis.chirplet.gpu import banks
    work = os.path.join(cfg["output_dir"], "search")
    os.makedirs(work, exist_ok=True)
    if not os.path.exists(b["roster"]):
        frames.plan(Path(b["manifest"]), Path(b["roster"]).parent)
    r = pd.read_csv(b["roster"])
    rows = r[(r.H1 == r.L1) & (r.H1 + GUARD >= gps0) & (r.H1 + GUARD + DURATION <= gps1)]   # zero lag only
    v1 = "V1" in cfg["data"]["detectors"]
    if v1:
        from gwarhol.data import strain, valid_segments
        rows = with_v1(rows, valid_segments("V1", gps0 - 21600 - BLOCK, gps1 + 21600 + BLOCK))   # GWpyxel's references: within 6 h
        need = sorted({(t, t + BLOCK) for row in rows.itertuples() for t in (row.H1, row.refV)})
        stretch = []                                                 # V1 read once per stretch of overlapping blocks
        for a, e in need:
            if stretch and a <= stretch[-1][1]:
                stretch[-1][1] = max(stretch[-1][1], e)
            else:
                stretch.append([a, e])
        stretch = [(a, e, strain("V1", a, e)[0]) for a, e in stretch]
        read = lambda t: next(x for a, e, x in stretch if a <= t and t + BLOCK <= e).crop(t, t + BLOCK)
    if rows.empty:
        raise ValueError(f"no roster window inside GPS {gps0}-{gps1}" + (" with V1 data" if v1 else ""))
    for _, row in rows.iterrows():
        path = f"{work}/{row.job}.npz"
        if os.path.exists(path):                                     # resumed run
            continue
        p = frames.observation(Path(b["manifest"]), row)
        obs = torch.from_numpy(frames.central({s: p[s]["whitened"] for s in frames.SITES})).cuda()
        with torch.inference_mode():
            x = project(condition(obs).float())
            bank = banks.paired(x)
            if v1:
                v = torch.from_numpy(conditioned_v1(frames, read(row.H1), read(row.refV))).cuda()
                # shortcut: no line list for V1 in GWpyxel (project() knows H1 and L1 only), so V1's lines stay and give ridge tiles
                xv = condition(torch.stack([v, v])).float()
                x, bank = torch.cat([x, xv[:1]]), torch.cat([bank, banks.paired(xv)[:1]])
            bank = bank.cpu().numpy()
        np.savez(path + ".tmp.npz", bank=bank, x=x.cpu().numpy().astype(np.float16), start=row.H1 + GUARD,
                 sites=list(frames.SITES) + ["V1"] * v1)
        os.replace(path + ".tmp.npz", path)
        print(f"window {row.job} (GPS {row.H1 + GUARD}): {bank.shape[1]} candidates per detector", flush=True)
    return sorted(glob.glob(f"{work}/*.npz"))


def with_v1(rows, segments):
    """Roster rows whose block has V1 data, with a V1 reference block refV (L1's, else H1's) inside V1 data too; segments: [(a, b)]."""
    on = lambda t: any(a <= t and t + BLOCK <= b for a, b in segments)
    rows = rows[[on(t) for t in rows.H1]].copy()
    rows["refV"] = [l if on(l) else h if on(h) else -1 for h, l in zip(rows.refH, rows.refL)]
    return rows[rows.refV >= 0]


def conditioned_v1(frames, raw, ref):
    """V1 block -> its whitened central DURATION s, by GWpyxel's steps (gwpyxel.burst.frames.prepare) with V1 in place of a roster
    detector: high-pass, ASD of the high-passed reference block, whitening."""
    from gwpyxel.modules.conditioning.linear import estimate_asd, highpass_series, prepare_noise
    highpass, whiten = frames.HIGHPASS, frames.WHITEN
    asd = estimate_asd("V1", highpass_series("V1", ref, **highpass), fftlen=whiten["fftlen"])
    return prepare_noise("V1", raw, highpass_config=highpass, whiten_config=whiten, asd=asd)["whitened"].value[frames.CENTRE]


def power_maps(x):
    """One detector's whitened series -> per window length w of RES: (power (frequencies, frames) divided by its median at each
    frequency, df (Hz), hop (s), w (s)); frame j is centred on j hop + w / 2."""
    out = []
    for w in RES:
        n = int(round(w * FS))
        frames = np.lib.stride_tricks.sliding_window_view(x, n)[::n // 4] * np.hanning(n).astype(np.float32)
        p = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).T
        out.append((p / np.median(p, axis=1, keepdims=True), FS / n, n // 4 / FS, w))
    return out


def box(row):
    """Box around a candidate's track, (t0, t1, f0, f1) in s from the window start and Hz: 10 % of its duration and 15 % of its band
    on each side."""
    mid, span = float(row[0]), float(row[1])
    f = np.polynomial.polynomial.polyval(np.linspace(-1, 1, 33), np.asarray(row[2:7], float))
    pad = max(0.15 * np.ptp(f), 4 / span)
    return mid - 0.6 * span, mid + 0.6 * span, max(f.min() - pad, F_LOW), min(f.max() + pad, F_HIGH)


def best_map(maps, t0, t1, f0, f1):
    """Index of the power map whose window gives the box as many time cells as frequency cells."""
    w = np.sqrt((t1 - t0) / max(f1 - f0, 1e-3))
    return int(np.argmin([abs(np.log(m[3] / w)) for m in maps[0]]))


def patch(maps, row, k):
    """Power of every detector in the box around a candidate's track: (sites, k, k), row 0 = lowest frequency."""
    return view(maps, *box(row), k)


def view(maps, t0, t1, f0, f1, k, j=None):
    """Power of every detector over any box: (sites, k, k), row 0 = lowest frequency; j: the map, else the best fitting one."""
    from scipy.ndimage import map_coordinates
    j = best_map(maps, t0, t1, f0, f1) if j is None else j
    s = (np.arange(k * OVER) + 0.5) / (k * OVER)
    out = []
    for site in maps:
        p, df, hop, wj = site[j]
        fi, ti = np.meshgrid((f0 + s * (f1 - f0)) / df, (t0 + s * (t1 - t0) - wj / 2) / hop, indexing="ij")
        v = map_coordinates(p, [fi, ti], order=1, mode="nearest")
        out.append(v.reshape(k, OVER, k, OVER).mean((1, 3)))
    return np.array(out)


def level(p):
    """(sites, ...) power -> (...) in [0, 1]: the detectors combined, log of their mean power (incoherent network power)."""
    return np.clip(np.log(np.maximum(p.mean(0), 1e-6)) / np.log(BRIGHT), 0, 1)


def luminance(img):
    """(3, ...) RGB in [0, 1] -> (1, ...) luminance (Rec. 601 weights)."""
    return np.tensordot([0.299, 0.587, 0.114], img, 1)[None]


def colours(p, cmap=None):
    """(2 or 3, ...) power of H1, L1 (, V1) -> (3, ...) in [0, 1]: H1 red, L1 green, V1 blue (empty without V1): all loud = white;
    with a matplotlib colour map name, the combined level (level()) in that map."""
    if cmap:
        from matplotlib import colormaps
        return np.moveaxis(colormaps[cmap](level(p))[..., :3], -1, 0)
    c = np.clip(np.log(np.maximum(p, 1e-6)) / np.log(BRIGHT), 0, 1)
    return np.concatenate([c, np.zeros_like(c[:3 - len(c)])])


def family(i):
    """Block of FAMILIES of row i of a detector's bank."""
    return int(np.searchsorted(EDGES, i, side="right"))


def match(tiles, cands, m=CANDIDATES):
    """Unique assignment, greedy: the tiles that fit best choose first, each takes its nearest candidate still free (squared
    distance). -> index of the candidate of every tile."""
    tiles, cands = np.asarray(tiles, np.float32), np.asarray(cands, np.float32)
    c2 = (cands ** 2).sum(1)
    dist = lambda t: (t ** 2).sum(1)[:, None] - 2 * t @ cands.T + c2
    m = min(m, len(cands))
    top, best = [], []
    for a in range(0, len(tiles), 256):
        d = dist(tiles[a:a + 256])
        i = np.argpartition(d, m - 1, axis=1)[:, :m]
        i = np.take_along_axis(i, np.argsort(np.take_along_axis(d, i, 1), 1), 1)
        top.append(i); best.append(d[np.arange(len(d)), i[:, 0]])
    top, best = np.concatenate(top), np.concatenate(best)
    used, out = np.zeros(len(cands), bool), np.empty(len(tiles), int)
    for t in np.argsort(best, kind="stable"):
        free = top[t][~used[top[t]]]
        out[t] = free[0] if len(free) else int(np.argmin(np.where(used, np.inf, dist(tiles[t:t + 1])[0])))
        used[out[t]] = True
    return out


def describe(meta, tile, ev, fit, rank, of):
    """One tile's candidate for run.json; GPS in float64 (the bank is float32, 128 s steps at 1.4e9 s). rank: 1 = highest score of the
    day among the `of` candidates of its family."""
    job, site, start, row, fam = meta
    gps = start + float(row[0])
    f = np.polynomial.polynomial.polyval(np.linspace(-1, 1, 33), row[2:7].astype(float))
    return {"tile": tile, "job": job, "detector": site, "gps": gps, "duration": float(row[1]), "f_low": float(f.min()),
            "f_high": float(f.max()), "score": float(row[7]), "event": bool(ev is not None and abs(gps - ev) <= row[1] / 2 + 0.5),
            "family": FAMILIES[fam][0], "rank": int(rank), "of": int(of), "row": [float(v) for v in row], "start": start, "fit": fit}


def _descriptors(args):
    path, k, cmap = args
    with np.load(path) as z:
        x, bank, start = z["x"].astype(np.float32), z["bank"], float(z["start"])
        sites = [str(v) for v in z["sites"]] if "sites" in z else ["H1", "L1"]   # caches from before V1
    if bank.shape[1] != EDGES[-1]:                                    # trust boundary: GWpyxel's bank layout (FAMILIES)
        raise ValueError(f"{path}: {bank.shape[1]} candidates per detector, FAMILIES expects {EDGES[-1]}: GWpyxel's bank changed")
    maps = [power_maps(s) for s in x]
    job = int(os.path.basename(path).split(".")[0])
    rows = [(sites[k], i, r) for k in range(len(bank)) for i, r in enumerate(bank[k])]
    cut = (lambda p: level(p)) if cmap else colours                  # with a colour map, tiles are matched on their level only
    return (np.array([cut(patch(maps, r, k)).ravel() for _, _, r in rows], np.float32),
            [(job, site, start, r, family(i)) for site, i, r in rows])


def _render(args):
    path, picks, k, cmap = args
    with np.load(path) as z:
        maps = [power_maps(s) for s in z["x"].astype(np.float32)]
    return [(i, colours(patch(maps, r, k), cmap)) for i, r in picks]


def run(cfg, tgt, files):
    """-> dict: the mosaic (3, H, W), the candidate of every tile and the number of candidates."""
    b = cfg["rearrange"]["burst"]
    g, k, px, joint = b["grid"], b["match_px"], b["render_px"], b["grout_px"]
    with Pool(4) as pool:
        parts = pool.map(_descriptors, [(f, k, b["cmap"]) for f in files])
    desc = np.concatenate([d for d, _ in parts])
    meta = [m for _, ms in parts for m in ms]
    print(f"{len(files)} windows, {len(desc)} candidates", flush=True)
    m = luminance(tgt) if b["cmap"] else tgt
    tiles = m.reshape(len(m), g, k, g, k).transpose(1, 3, 0, 2, 4).reshape(g * g, -1)   # tile (row, col), row 0 at the bottom
    pick = match(tiles, desc)
    by_file = {}
    for t, i in enumerate(pick):
        by_file.setdefault(meta[i][0], []).append((t, meta[i][3]))
    with Pool(4) as pool:
        shown = dict(x for part in pool.map(_render, [(f, by_file[int(os.path.basename(f).split(".")[0])], px, b["cmap"]) for f in files
                                                      if int(os.path.basename(f).split(".")[0]) in by_file]) for x in part)
    size = g * (px + joint) + joint
    img = np.full((3, size, size), GROUT, np.float32)
    for t, x in shown.items():
        r, c = divmod(t, g)
        img[:, joint + r * (px + joint):joint + r * (px + joint) + px, joint + c * (px + joint):joint + c * (px + joint) + px] = x
    ev = cfg["data"].get("event_gps")
    fit = ((tiles - desc[pick]) ** 2).sum(1)                         # squared distance of every tile to its candidate
    fam, score = np.array([m[4] for m in meta]), np.array([m[3][7] for m in meta])
    rank, of = np.empty(len(meta), int), np.bincount(fam, minlength=len(FAMILIES))[fam]
    for f in range(len(FAMILIES)):
        i = np.flatnonzero(fam == f)
        rank[i[np.argsort(-score[i], kind="stable")]] = np.arange(1, len(i) + 1)
    tiles_info = [describe(meta[i], [t // g, t % g], ev, float(d), rank[i], of[i]) for t, (i, d) in enumerate(zip(pick, fit))]
    return {"image": img, "tiles": tiles_info, "candidates": len(desc), "windows": len(files)}


def write(cfg, tgt, res):
    """output.png (the mosaic), target.png, summary.png (target, mosaic, time of day of every tile) and run.json (every tile); the
    GIFs: burst_gifs.write."""
    from PIL import Image
    from gwarhol.animate import SCALE
    from gwarhol.report import PRD, plt, rgb
    out, on, n = cfg["output_dir"], cfg["outputs"], tgt.shape[1]
    cmap = cfg["rearrange"]["burst"]["cmap"]
    if cmap:                                                         # the image as the mosaic matches it: luminance in the map
        from matplotlib import colormaps
        tgt = np.moveaxis(colormaps[cmap](luminance(tgt)[0])[..., :3], -1, 0)
    if on["output"]:
        Image.fromarray(rgb(res["image"])).save(f"{out}/output.png")
    if on["target"]:
        Image.fromarray(rgb(tgt)).resize((n * SCALE, n * SCALE), Image.NEAREST).save(f"{out}/target.png")
    if on["summary"]:
        g = cfg["rearrange"]["burst"]["grid"]
        hours = np.zeros((g, g))
        for x in res["tiles"]:
            hours[x["tile"][0], x["tile"][1]] = (x["gps"] - cfg["data"]["event_gps"]) / 3600 if "event_gps" in cfg["data"] else x["gps"]
        plt.rcParams.update(PRD)
        fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), layout="constrained")
        ax[0].imshow(tgt.transpose(1, 2, 0), origin="lower", interpolation="nearest")
        ax[1].imshow(res["image"].transpose(1, 2, 0), origin="lower", interpolation="lanczos")
        im = ax[2].imshow(hours, origin="lower", cmap="twilight", interpolation="nearest")
        fig.colorbar(im, ax=ax[2], shrink=0.8, label="hours from event" if "event_gps" in cfg["data"] else "GPS")
        for a in ax:
            a.set_xticks([]); a.set_yticks([])
        fig.savefig(f"{out}/summary.png", dpi=200)
        plt.close(fig)
    json.dump({"config": cfg, **{k: res[k] for k in ("windows", "candidates", "tiles")}}, open(f"{out}/run.json", "w"), indent=1)
    used = [x for x in res["tiles"] if x["event"]]
    print(f"{len(res['tiles'])} tiles from {res['candidates']} candidates in {res['windows']} windows; " +
          ", ".join(f"{d} {sum(x['detector'] == d for x in res['tiles'])}" for d in cfg["data"]["detectors"]) +
          f"; tiles on the event: {len(used)}", flush=True)


def main(cfg):
    from gwarhol.data import span
    from gwarhol.image import load_target
    i, b = cfg["input"], cfg["rearrange"]["burst"]
    os.makedirs(cfg["output_dir"], exist_ok=True)
    tgt = load_target(i["image"], i["kind"], b["grid"] * b["match_px"], i.get("fill", "white"), i.get("crop"))
    files = search(cfg, *span(cfg["data"]))
    write(cfg, tgt, run(cfg, tgt, files))
    from gwarhol import burst_gifs
    burst_gifs.write(cfg)
