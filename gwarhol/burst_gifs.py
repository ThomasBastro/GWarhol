"""The GIFs of a burst mosaic, from its run.json and the cached search: assemble (the tiles in time order fly to their places),
timelapse (each tile lights up at its time of day), zoom (from the mosaic into a tile of the event, then out to the event's whole
spectrogram). Written by GWarhol burst (outputs assemble, timelapse, zoom)."""
import json
import os
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw
from gwarhol.burst import best_map, box, colours, patch, power_maps, view
from gwarhol.modelled_figures import _font

Q, JOINT = 12, 1        # px of a tile and of a joint in the GIFs
MS = 60                 # ms per frame
HOLD = 20               # frames held at the start and the end
GROUT = 0.06            # brightness of the joints
OUT = 420               # px of the zoom GIF
SEED = 0


def _smooth(u):
    return u * u * (3 - 2 * u)


def _save(frames, path):
    im = [Image.fromarray((np.clip(f, 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)) for f in frames]
    im[0].save(path, save_all=True, append_images=im[1:], duration=MS, loop=0)
    print(f"{path}: {len(im)} frames, {os.path.getsize(path) / 1e6:.1f} MB", flush=True)


def _cut(args):
    path, todo, k, cmap = args
    with np.load(path) as z:
        maps = [power_maps(s) for s in z["x"].astype(np.float32)]
    return [(t, colours(patch(maps, row, k), cmap)[:, ::-1]) for t, row in todo]


def tiles(cfg, info, k=Q):
    """(tiles, 3, k, k), display orientation (top = high frequency)."""
    by = {}
    for t, x in enumerate(info):
        by.setdefault(x["job"], []).append((t, np.array(x["row"])))
    work = os.path.join(cfg["output_dir"], "search")
    with Pool(4) as pool:
        parts = pool.map(_cut, [(f"{work}/{j}.npz", todo, k, cfg["rearrange"]["burst"]["cmap"]) for j, todo in by.items()])
    out = np.zeros((len(info), 3, k, k), np.float32)
    for part in parts:
        for t, x in part:
            out[t] = x
    return out


def slots(info, g):
    """Display (row from the top, column) of every tile in the mosaic."""
    return np.array([(g - 1 - x["tile"][0], x["tile"][1]) for x in info], float)


def canvas(g, extra=0):
    size = g * (Q + JOINT) + JOINT
    return np.full((3, size + extra, size), GROUT, np.float32)


def paint(c, img, rc):
    """Tile img at the (fractional) slot rc of the grid."""
    y, x = (np.round(np.asarray(rc) * (Q + JOINT)).astype(int) + JOINT)
    h, w = img.shape[1:]
    c[:, y:y + h, x:x + w] = img[:, :max(0, c.shape[1] - y), :max(0, c.shape[2] - x)]


def assemble(cfg, info, g, path):
    """The tiles in time order (reading order: start of the day at the top left) fly to their places."""
    img = tiles(cfg, info)
    rank = np.argsort(np.argsort([x["gps"] for x in info]))
    a, b = np.c_[rank // g, rank % g].astype(float), slots(info, g)
    delay = np.random.default_rng(SEED).uniform(0, 0.4, len(info))
    frames, n = [], 50
    for f in range(n + 1):
        u = _smooth(np.clip((f / n - delay) / 0.6, 0, 1))
        c = canvas(g)
        for t in np.argsort(-np.minimum(u, 1 - u)):                  # tiles in flight on top
            paint(c, img[t], a[t] + (b[t] - a[t]) * u[t])
        frames.append(c)
    _save([frames[0]] * HOLD + frames + [frames[-1]] * HOLD * 2, path)


def timelapse(cfg, info, g, path):
    """A UTC clock runs over the day; every tile lights up at the time of its candidate; the event's tiles flash."""
    from gwpy.time import from_gps
    img, rc = tiles(cfg, info), slots(info, g)
    gps = np.array([x["gps"] for x in info])
    ev = cfg["data"].get("event_gps")
    t0, t1 = gps.min() - 600, gps.max() + 600
    n, fade, band = 96, (gps.max() - gps.min()) / 96 * 3, 30
    font, frames = _font(15), []
    for f in range(n + 1):
        now = t0 + (t1 - t0) * f / n
        c = canvas(g, band)
        for t in np.flatnonzero(gps <= now):
            a = min(1.0, (now - gps[t]) / fade)
            flash = ev is not None and info[t]["event"] and now - ev < 4 * fade
            paint(c, GROUT + a * (img[t] - GROUT) + (0.5 if flash else 0), rc[t])
        im = Image.fromarray((c.transpose(1, 2, 0) * 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        label = from_gps(now).strftime("%Y-%m-%d %H:%M UTC")
        if ev is not None and 0 <= now - ev < 4 * fade:
            label += "   " + cfg["data"].get("event_name", "event")
        d.text((6, c.shape[1] - band + 6), label, fill=(230, 230, 230), font=font)
        frames.append(np.asarray(im).transpose(2, 0, 1) / 255.0)
    _save(frames + [frames[-1]] * HOLD * 2, path)


def zoom(cfg, info, g, path):
    """From the whole mosaic into the loudest short tile of the event, then out to the event's spectrogram (2 s, 20-350 Hz)."""
    px, joint = cfg["rearrange"]["burst"]["render_px"], cfg["rearrange"]["burst"]["grout_px"]
    ev = cfg["data"]["event_gps"]
    pick = max((x for x in info if x["event"] and x["duration"] <= 4), key=lambda x: x["score"])
    mosaic = Image.open(os.path.join(cfg["output_dir"], "output.png"))
    S = mosaic.size[0]
    y0, x0 = joint + (g - 1 - pick["tile"][0]) * (px + joint), joint + pick["tile"][1] * (px + joint)
    centre, frames, n = np.array([x0 + px / 2, y0 + px / 2]), [], 45
    for f in range(n + 1):
        u = _smooth(f / n)
        size = S * (px / S) ** u
        c = S / 2 + (centre - S / 2) * (S - size) / (S - px)
        crop = mosaic.crop((c[0] - size / 2, c[1] - size / 2, c[0] + size / 2, c[1] + size / 2)).resize((OUT, OUT), Image.LANCZOS)
        frames.append(np.asarray(crop).transpose(2, 0, 1) / 255.0)
    with np.load(os.path.join(cfg["output_dir"], "search", f"{pick['job']}.npz")) as z:
        maps = [power_maps(s) for s in z["x"].astype(np.float32)]
    near, te = np.array(box(pick["row"])), ev - pick["start"]
    far = np.array([te - 1.6, te + 0.4, 20.0, 350.0])
    jn, jf = best_map(maps, *near), best_map(maps, *far)
    k = OUT // 2
    big = lambda b, j: np.asarray(Image.fromarray((colours(view(maps, *b, k, j), cfg["rearrange"]["burst"]["cmap"])[:, ::-1].transpose(1, 2, 0) * 255).astype(np.uint8))
                                  .resize((OUT, OUT), Image.BICUBIC)).transpose(2, 0, 1) / 255.0
    first = big(near, jn)
    frames += [frames[-1] + (first - frames[-1]) * a for a in np.linspace(0, 1, 10)]
    for f in range(1, n + 1):
        u = _smooth(f / n)
        tc = near[:2].mean() * (1 - u) + far[:2].mean() * u                # time centre linear, widths and band edges geometric
        tw = np.exp(np.log(near[1] - near[0]) * (1 - u) + np.log(far[1] - far[0]) * u)
        b = (tc - tw / 2, tc + tw / 2, *np.exp(np.log(near[2:]) * (1 - u) + np.log(far[2:]) * u))
        frames.append(big(b, jn) * (1 - u) + big(b, jf) * u)
    im = Image.fromarray((frames[-1].transpose(1, 2, 0) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.text((8, OUT - 24), f"{cfg['data'].get('event_name', 'event')}   {'+'.join(cfg['data']['detectors']) + ', ' + cfg['rearrange']['burst']['cmap'] if cfg['rearrange']['burst']['cmap'] else ', '.join(f'{det} {c}' for det, c in zip(cfg['data']['detectors'], ('red', 'green', 'blue')))}   2 s, 20-350 Hz", fill=(235, 235, 235), font=_font(13))
    last = np.asarray(im).transpose(2, 0, 1) / 255.0
    _save([frames[0]] * HOLD + frames + [last] * HOLD * 3, path)


GIFS = {"assemble": assemble, "timelapse": timelapse, "zoom": zoom}


def write(cfg):
    """The GIFs switched on in outputs, as anim_<name>.gif; zoom needs a short candidate on the event."""
    info = json.load(open(os.path.join(cfg["output_dir"], "run.json")))["tiles"]
    g = cfg["rearrange"]["burst"]["grid"]
    for name, make in GIFS.items():
        if not cfg["outputs"][name]:
            continue
        if name == "zoom" and not any(x["event"] and x["duration"] <= 4 for x in info):
            print("zoom: no tile of a short candidate on event_gps, skipped", flush=True)
            continue
        make(cfg, info, g, os.path.join(cfg["output_dir"], f"anim_{name}.gif"))
