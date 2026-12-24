"""Figures of the modelled mode. The dry runs: contours.png, ideal.png. The picture: reconstruction.gif (the mosaic built trigger by trigger), growth.gif (the same search on
more and more data), quality.png (how well each piece is found). The templates: templates.png, bank.png, waveforms.png (every one of them), match.png (how alike they are),
templates.wav and data.wav (heard piece by piece). The search: timeline.png (when the triggers are), fits.png (data, template, residual),
chisq.png (SNR against chi-squared), qq.png (SNR against Gaussian noise)."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from gwarhol import approximant
from gwarhol.report import CHANNEL_COLOURS, FREQ_TICKS, PRD, plt

SHOWN = 6               # templates in templates.png
GIF_S, HOLD_S = 9.0, 2.5    # s: length of the animation without its last image, and how long that one stays
GIF_FRAMES = 110        # most frames
PANEL = 384             # px: side of a panel of the animation


def _axes(ax, m, n, frange):
    """Pixel axes -> time from the image's left side and frequency."""
    ticks = [f for f in FREQ_TICKS if frange[0] <= f <= frange[1]]
    ax.set_yticks([np.log(f / frange[0]) * m["rows"] - 0.5 for f in ticks], [str(f) for f in ticks])
    span = n * m["dt"]
    t = np.linspace(0, span, 5)
    ax.set_xticks(t / m["dt"] - 0.5, [f"{x:.3g}" for x in t])
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(-0.5, n - 0.5)


def _waveform(c, res, cfg):
    m = cfg["rearrange"]["modelled"]
    tr = approximant.track(res["pieces"][c["curve"]][0], c["lam"], c["dlnf"], c["stretch"])
    q = cfg["transform"]["q"] or approximant.tile_q(tr[:, 1], tr, m["dt"], m["rows"], m["tile_stretch"])
    x, t0 = approximant.whitened(tr, q)
    return t0 + np.arange(len(x)) / approximant.FS, x, tr


def contours(cfg, tgt, curves, maps, path):
    """Quality check of the lines, before any search: the image; for the networks' contours their edge map, with the subject's outline;
    the lines kept over the dimmed image, numbered from the strongest."""
    m, n, fr = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"]
    plt.rcParams.update(PRD)
    k = 3 if maps else 2
    fig, ax = plt.subplots(1, k, figsize=(4.4 * k, 5.2), layout="constrained")
    ax[0].imshow(tgt.transpose(1, 2, 0), origin="lower")
    ax[0].set_title("image, as used", fontsize=10)
    if maps:
        box = (-0.5, n - 0.5, -0.5, n - 0.5)
        ax[1].imshow(maps["edge"][::-1], origin="lower", extent=box, cmap="gray", vmin=0, vmax=1)
        if (maps["subject"] > 0.5).any() and not (maps["subject"] > 0.5).all():
            ax[1].contour(maps["subject"][::-1], [0.5], origin="lower", extent=box, colors="tab:cyan", linewidths=1)
        ax[1].set_title(f"edge probability (kept above {m['edge_level']:g})\nblue: the subject" + ("" if m["subject_only"] else " (not used)"), fontsize=10)
    ax[-1].imshow(0.35 * tgt.mean(0), origin="lower", cmap="gray", vmin=0, vmax=1)
    for i, (c, closed) in enumerate(curves):
        c = np.concatenate([c, c[:1]]) if closed else c
        ax[-1].plot(c[:, 1], c[:, 0], lw=1.6, color=plt.get_cmap("hsv")(i * 0.618 % 1))
        p = c[len(c) // 2]
        ax[-1].annotate(str(i + 1), (p[1], p[0]), xytext=(2, 2), textcoords="offset points", fontsize=7, color="white")
    ax[-1].set_title(f"{len(curves)} line{'s' * (len(curves) > 1)} kept (max_curves {m['max_curves']})", fontsize=10)
    for a in ax:
        _axes(a, m, n, fr)
        a.set_aspect("equal"); a.set_xlabel("time (s)")
    ax[0].set_ylabel("frequency (Hz)")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def ideal(cfg, res, path):
    """All the templates together, without noise: the best image the data could give."""
    m, n, fr = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"]
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(figsize=(5.4, 5.4), layout="constrained")
    ax.imshow(res["ideal"], origin="lower", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    _axes(ax, m, n, fr)
    ax.set_xlabel("time (s)"); ax.set_ylabel("frequency (Hz)")
    ax.set_title(f"{len(res['tracks'])} pieces, {res['templates']} templates", fontsize=10)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def templates(cfg, res, path):
    """SHOWN templates spread over the slopes and frequencies: its place in the image; its whitened waveform; its own spectrogram;
    the data's at its best trigger (not in a dry run: no data)."""
    m, n, fr, dets = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"], cfg["data"]["detectors"]
    slope = [np.arctan2(np.ptp(p[:, 0]), np.ptp(p[:, 1])) for p in res["tracks"]]
    pick = []
    for i, g in enumerate(np.array_split(np.argsort(slope), min(SHOWN, len(slope)))):    # flat -> vertical
        third = np.array_split(sorted(g, key=lambda k: res["tracks"][k][:, 0].mean()), 3)[(1, 2, 0)[i % 3]]   # middle, high, low
        pick.append(max(third if len(third) else g, key=lambda k: res["triggers"][k].get("likeness", 0)))
    data = "maps" in res
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(3 + data, len(pick), figsize=(1.55 * len(pick) + 0.5, 4.8 + 1.6 * data), layout="constrained", squeeze=False)
    for a, k in zip(ax.T, pick):
        c, p = res["triggers"][k], res["tracks"][k]
        for q in res["tracks"]:
            a[0].plot(q[:, 1], q[:, 0], color="0.75", lw=0.6)
        a[0].plot(p[:, 1], p[:, 0], color="black", lw=2)
        _axes(a[0], m, n, fr)
        t, x, tr = _waveform(c, res, cfg)
        a[1].plot(t, x / np.abs(x).max(), color="black", lw=0.4)
        a[1].set_yticks([]); a[1].set_ylim(-1.1, 1.1)
        f0, f1 = tr[:, 1].min(), tr[:, 1].max()
        a[1].set_title(f"{f0:.0f}-{f1:.0f} Hz" if f1 - f0 > 1 else f"{f0:.0f} Hz", fontsize=7, pad=2)
        r0, c0 = np.clip(p.mean(0), 15.5, n - 16.5)
        for b, im in zip(a[2:], (res["pictures"][k], res["maps"][k] if data else None)):
            b.imshow(im, origin="lower", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            _axes(b, m, n, fr)
            b.set_xlim(c0 - 16, c0 + 16); b.set_ylim(r0 - 16, r0 + 16)
            b.set_xticks([])
        if data:
            a[3].set_xlabel(f"{c['detector']}, SNR {c['snr']:.1f}\n" + rf"$\chi^2_r$ {c['chisq']:.1f}, likeness {c['likeness']:.2f}", fontsize=7)
            a[3].spines[:].set_linewidth(1.5)
            a[3].spines[:].set_color(CHANNEL_COLOURS[dets.index(c["detector"])])
        a[0].tick_params(labelsize=6); a[1].tick_params(labelsize=6)
        for b in a[2:]:
            b.tick_params(labelsize=6)
    for b, name in zip(ax[:, 0], ("frequency (Hz)\npiece of contour", "whitened waveform\n(time in s)", "frequency (Hz)\ntemplate", "frequency (Hz)\ndata")):
        b.set_ylabel(name, fontsize=8)
    ax[0, 0].set_xlabel("time (s)", fontsize=7, labelpad=1)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def bank(cfg, res, path):
    """Left: the spectrograms of all the templates together, the best the data could do. Right: every piece's best trigger, SNR against
    likeness, by detector."""
    m, n, fr, dets = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"], cfg["data"]["detectors"]
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3), layout="constrained")
    ax[0].imshow(res["ideal"], origin="lower", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    _axes(ax[0], m, n, fr)
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("frequency (Hz)"); ax[0].set_title(f"{len(res['tracks'])} pieces, {res['templates']} templates", fontsize=9)
    for d, col, mk in zip(dets, CHANNEL_COLOURS, "os^"):
        t = [c for c in res["triggers"] if c["detector"] == d]
        ax[1].plot([c["snr"] for c in t], [c["likeness"] for c in t], mk, ms=4, mfc=col, mec="black", mew=0.4, ls="", label=d)
    ax[1].set_xscale("log"); ax[1].set_xlabel("SNR of the trigger"); ax[1].set_ylabel("likeness to the template")
    ax[1].legend(frameon=False, numpoints=1)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _font(size):
    from matplotlib import font_manager
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)


def _tile(x):
    """(3, n, n) in [0, 1], row 0 at the bottom -> PANEL x PANEL image."""
    return Image.fromarray((np.clip(x, 0, 1).transpose(1, 2, 0)[::-1] * 255).astype(np.uint8)).resize((PANEL, PANEL), Image.NEAREST)


def reconstruction(cfg, res, path):
    """Left: the spectrogram of the current trigger, in its detector's colour, the template's place boxed. Right: the mosaic of the
    triggers so far (the first one fills the image, each next one takes its surroundings). Triggers by increasing likeness."""
    from gwarhol.modelled import mosaic
    m, n, dets = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["data"]["detectors"]
    trig = res["triggers"]
    order = np.argsort([c["likeness"] for c in trig])
    ch = np.array([dets.index(c["detector"]) for c in trig])
    top = np.quantile(res["image"].max(0), 0.995)
    steps = np.unique(np.round(np.linspace(1, len(order), min(len(order), GIF_FRAMES))).astype(int))
    big, small = _font(17), _font(14)
    frames, w, h, s = [], 2 * PANEL + 48, PANEL + 84, PANEL / n
    for i in steps:
        now, k = order[:i], order[i - 1]
        c, x = trig[k], np.zeros((3, n, n))
        x[ch[k]] = res["maps"][k]
        y = mosaic([res["maps"][j] for j in now], [res["dists"][j] for j in now], ch[now], m["blend_px"], n) / top
        f = Image.new("RGB", (w, h), "black")
        f.paste(_tile(x), (16, 44)); f.paste(_tile(y), (32 + PANEL, 44))
        d = ImageDraw.Draw(f)
        p = res["tracks"][k]
        (r0, q0), (r1, q1) = p.min(0) - 3, p.max(0) + 3                # a box: the track itself would hide the signal
        x0, x1, y0, y1 = 16 + (q0 + 0.5) * s, 16 + (q1 + 0.5) * s, 44 + (n - r1 - 0.5) * s, 44 + (n - r0 - 0.5) * s
        d.rectangle((max(x0, 16), max(y0, 44), min(x1, 15 + PANEL), min(y1, 43 + PANEL)), outline="white")
        d.text((16, 12), "Best trigger of the template", font=big, fill="white")
        d.text((32 + PANEL, 12), f"Mosaic: {i} of {len(order)} triggers", font=big, fill="white")
        d.text((16, h - 32), f"{c['detector']}   GPS {c['gps']:.2f}   SNR {c['snr']:.1f}", font=small, fill="white")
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


def timeline(cfg, res, path):
    """When the triggers of the image are, by detector; an area grows with the SNR. Moments used by at least 3 pieces are numbered, where there is room."""
    dets, (g0, g1) = cfg["data"]["detectors"], res["span"]
    ref = cfg["data"].get("event_gps", g0)
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(figsize=(7.0, 0.7 + 0.6 * len(dets)), layout="constrained")
    for y, (det, col) in enumerate(zip(dets, CHANNEL_COLOURS)):
        t = sorted((c for c in res["triggers"] if c["detector"] == det), key=lambda c: c["gps"])
        ax.axhline(-y, color="0.8", lw=0.6, zorder=0)
        ax.scatter([c["gps"] - ref for c in t], [-y] * len(t), [6 * (c["snr"] / 5) ** 1.2 for c in t], color=col, edgecolor="black", lw=0.4, alpha=0.7)
        x = np.array([c["gps"] for c in t])
        groups, used = np.split(x, np.flatnonzero(np.diff(x) > 1) + 1) if len(x) else [], []
        for g in sorted(groups, key=len, reverse=True):               # the largest first; no room for a number: none
            if len(g) >= 3 and all(abs(g.mean() - u) > 0.03 * (g1 - g0) for u in used):
                used.append(g.mean())
                ax.annotate(str(len(g)), (g.mean() - ref, -y), (0, 9), textcoords="offset points", ha="center", fontsize=7)
    if "event_gps" in cfg["data"]:
        ax.axvline(0, color="black", lw=0.8, ls="--", zorder=0)
        ax.set_xlabel("time from event_gps (s); numbers: pieces found within 1 s of each other")
    else:
        ax.set_xlabel(f"time from GPS {g0:g} (s); numbers: pieces found within 1 s of each other")
    ax.set_xlim(g0 - ref, g1 - ref); ax.set_ylim(-len(dets) + 0.4, 0.7)
    ax.set_yticks(-np.arange(len(dets)), dets)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _band(x, fs, lo, hi):
    """Zero-phase band-pass with cosine edges of a fifth of an octave."""
    f = np.fft.rfftfreq(len(x), 1 / fs)
    u = lambda e: np.clip(np.log2(np.maximum(f, 1e-6) / e) / 0.2, -0.5, 0.5) + 0.5
    return np.fft.irfft(np.fft.rfft(x) * np.sin(np.pi / 2 * u(lo)) ** 2 * np.cos(np.pi / 2 * u(hi)) ** 2, len(x))


def fit(c, res, cfg, side=0.0):
    """Whitened data around trigger c and the template fitted to them (amplitude and phase), in the band of the template widened by an
    octave each way -> times from the trigger, data, fit, both in units of the data's standard deviation in the band."""
    t, x, tr = _waveform(c, res, cfg)
    data, start, fs = res["stretches"][c["stretch_index"]][3]
    lo, hi = tr[:, 1].min() / 2, min(tr[:, 1].max() * 2, 0.4 * approximant.FS)
    pad = 2.0                                                         # s: filter edges
    i0 = int(round((c["gps"] + t[0] - side - pad - start) * fs))
    n = int(round((t[-1] - t[0] + 2 * (side + pad)) * fs))
    tt = (i0 + np.arange(n)) / fs + start - c["gps"]
    d = _band(data[i0:i0 + n], fs, lo, hi)
    h = np.interp(tt, t, x, left=0, right=0)
    f = np.fft.fft(h)
    f[1:(n + 1) // 2] *= 2; f[n // 2 + 1:] = 0
    h = np.fft.ifft(f)                                                # analytic: both phases
    a = np.stack([_band(h.real, fs, lo, hi), _band(h.imag, fs, lo, hi)], 1)
    model = a @ np.linalg.lstsq(a, d, rcond=None)[0]
    keep = (tt >= t[0] - side) & (tt <= t[-1] + side)
    s = 1.4826 * np.median(np.abs(d - np.median(d)))
    return tt[keep], d[keep] / s, model[keep] / s


def fits(cfg, res, path):
    """Whitened data and fitted template, and what is left, for one trigger per slice of SNR (the most alike of each)."""
    order = np.argsort([c["snr"] for c in res["triggers"]])
    pick = [max(g, key=lambda k: res["triggers"][k]["likeness"]) for g in np.array_split(order, min(4, len(order)))]
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(2, len(pick), figsize=(2.3 * len(pick), 3.4), sharex="col", sharey="col", layout="constrained", squeeze=False)
    for a, k in zip(ax.T, pick):
        c = res["triggers"][k]
        t, d, h = fit(c, res, cfg, 0.03)
        a[0].plot(t, d, color="0.6", lw=0.6, label="data"); a[0].plot(t, h, color="crimson", lw=0.7, label="template")
        a[1].plot(t, d - h, color="0.3", lw=0.6)
        a[0].set_title(f"{c['detector']}, SNR {c['snr']:.1f}, " + rf"$\chi^2_r$ {c['chisq']:.1f}", fontsize=8)
        a[1].set_xlabel("time from trigger (s)", fontsize=8)
        for b in a:
            b.tick_params(labelsize=6)
    ax[0, 0].set_ylabel("whitened strain ($\\sigma$)", fontsize=8); ax[1, 0].set_ylabel("residual ($\\sigma$)", fontsize=8)
    ax[0, 0].legend(frameon=False, fontsize=6)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def chisq(cfg, res, path):
    """All the triggers (grey) and those of the image, SNR against reduced chi-squared, with lines of equal reweighted SNR."""
    dets = cfg["data"]["detectors"]
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(1, len(dets), figsize=(2.4 * len(dets), 2.6), sharex=True, sharey=True, layout="constrained", squeeze=False)
    every = [np.concatenate([t[k] for _, t in res["all"]]) for k in ("snr", "chisq")]
    x = np.geomspace(max(every[0].min(), 1) * 0.9, max(every[0].max(), 10) * 1.2, 200)
    y = np.geomspace(0.05, max(every[1].max(), 10) * 1.5, 200)
    for a, det, col in zip(ax[0], dets, CHANNEL_COLOURS):
        for d, t in res["all"]:
            if d == det:
                a.plot(t["snr"], np.maximum(t["chisq"], 0.05), ".", ms=1.5, color="0.7", rasterized=True)
        c = [c for c in res["triggers"] if c["detector"] == det]
        a.plot([k["snr"] for k in c], [max(k["chisq"], 0.05) for k in c], "o", ms=3.5, mfc=col, mec="black", mew=0.4)
        r = np.maximum(y, 1)
        cs = a.contour(x, y, x[None] * ((1 + r[:, None] ** 3) / 2) ** (-1 / 6), levels=[5, 6, 8, 12], colors="black", linewidths=0.5, linestyles="--")
        a.clabel(cs, fontsize=6)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("SNR"); a.set_title(f"{det}, {len(c)} in the image", fontsize=8)
    ax[0, 0].set_ylabel(r"reduced $\chi^2$")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def gaussian_quantiles(n, threshold):
    """Expected sorted SNRs of n triggers above the threshold in Gaussian noise: P(> rho) = exp(-(rho^2 - threshold^2) / 2) (one template,
    two phases; the maxima kept by the clustering follow it closely this far in the tail)."""
    return np.sqrt(threshold ** 2 - 2 * np.log((np.arange(n, 0, -1) - 0.5) / n))


def qq(cfg, res, path):
    """Quantiles of the triggers' SNR, before and after the correction for the varying noise level, against Gaussian noise's."""
    dets, thr = cfg["data"]["detectors"], cfg["rearrange"]["modelled"]["snr_threshold"]
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(1, len(dets), figsize=(2.4 * len(dets), 2.6), sharex=True, sharey=True, layout="constrained", squeeze=False)
    end = thr + 0.5
    for a, det, col in zip(ax[0], dets, CHANNEL_COLOURS):
        for name, style, lab in (("raw", dict(color="0.6"), "as found"), ("snr", dict(color=col, markeredgecolor="black", markeredgewidth=0.2), "noise level corrected")):
            v = np.sort(np.concatenate([t[name] for d, t in res["all"] if d == det] or [np.zeros(0)]))
            v = v[v >= thr]
            if len(v):
                e = gaussian_quantiles(len(v), thr)
                end = max(end, e[-1])
                a.plot(e, v, "o", ms=2.2, ls="", label=lab, rasterized=True, **style)
        a.set_xlabel("SNR expected (Gaussian)"); a.set_title(det, fontsize=8)
    for a in ax[0]:
        a.plot([thr, end], [thr, end], color="black", lw=0.8, ls="--")
        a.set_yscale("log")
    ax[0, 0].set_ylabel("SNR found"); ax[0, 0].legend(frameon=False, fontsize=6, numpoints=1, loc="upper left")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def waveforms(cfg, res, path):
    """Every template of the bank, in its order (along each contour, then the next contour): the whitened waveform, coloured by frequency,
    and under it its piece of contour. One time scale and one pixel scale for all."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LogNorm
    m, fr, b = cfg["rearrange"]["modelled"], cfg["transform"]["frange"], res["bank"]
    waves, tracks, freqs = [], [], []
    for c, l, s, x in b:
        t, w, tr = _waveform({"curve": int(c), "lam": l, "dlnf": s, "stretch": x}, res, cfg)
        keep = np.flatnonzero(np.abs(w) > 0.01 * np.abs(w).max())
        t, w = t[keep[0]:keep[-1] + 1], w[keep[0]:keep[-1] + 1]
        waves.append((t - (t[0] + t[-1]) / 2, w / np.abs(w).max()))
        y = np.c_[tr[:, 0] / m["dt"], np.log(tr[:, 1]) * m["rows"]]   # px
        tracks.append(y - (y.min(0) + y.max(0)) / 2); freqs.append(np.exp(np.log(tr[:, 1]).mean()))
    cols = max(int(np.ceil(np.sqrt(len(b) * 1.1))), 5)                # the footer needs 5
    rows = int(np.ceil(len(b) / cols))
    w, h = 1.1, 0.95                                                  # inches: a cell
    ts = 0.92 * w / max(2 * t[-1] for t, _ in waves)                   # inches per s
    px = min(0.8 * w, 0.36 * h) / max(np.ptp(y, axis=0).max() for y in tracks)               # inches per pixel
    at = [((i % cols + 0.5) * w, (rows - i // cols) * h) for i in range(len(b))]              # top centre of every cell
    plt.rcParams.update(PRD)
    fig = plt.figure(figsize=(cols * w, rows * h + 0.9))
    ax = fig.add_axes([0, 0.9 / (rows * h + 0.9), 1, rows * h / (rows * h + 0.9)])
    style = dict(cmap="turbo", norm=LogNorm(*fr))
    a = ax.add_collection(LineCollection([np.c_[x + t * ts, y - 0.38 * h + 0.2 * h * v] for (x, y), (t, v) in zip(at, waves)], lw=0.5, **style))
    d = ax.add_collection(LineCollection([[x, y - 0.8 * h] + z * px for (x, y), z in zip(at, tracks)], lw=1.8, **style))
    a.set_array(np.array(freqs)); d.set_array(np.array(freqs))
    for i, ((x, y), f) in enumerate(zip(at, freqs)):
        new = i == 0 or b[i, 0] != b[i - 1, 0]
        ax.text(x - 0.46 * w, y - 0.04 * h, f"{i}" + (f"  contour {int(b[i, 0]) + 1}" if new else ""), fontsize=5.5, va="top",
                color="black" if new else "0.45", weight="bold" if new else "normal")
        ax.text(x + 0.46 * w, y - 0.96 * h, f"{f:.0f} Hz", fontsize=5.5, va="bottom", ha="right", color="0.45")
    ax.hlines(np.arange(rows + 1) * h, 0, cols * w, color="0.88", lw=0.4); ax.vlines(np.arange(cols + 1) * w, 0, rows * h, color="0.88", lw=0.4)
    ax.set_xlim(0, cols * w); ax.set_ylim(0, rows * h); ax.axis("off")
    foot = fig.add_axes([0, 0, 1, 0.9 / (rows * h + 0.9)]); foot.set_xlim(0, cols * w); foot.set_ylim(0, 0.9); foot.axis("off")
    foot.plot([0.2, 0.2 + 0.2 * ts], [0.55, 0.55], color="black", lw=1.5); foot.text(0.2, 0.45, "0.2 s (waveforms)", fontsize=7, va="top")
    foot.text(1.6, 0.55, f"{len(b)} templates, {len(res['pieces'])} contour{'s' * (len(res['pieces']) > 1)}", fontsize=8, va="center")
    bar = fig.add_axes([1 - 3.2 / (cols * w), 0.5 / (rows * h + 0.9), 2.9 / (cols * w), 0.14 / (rows * h + 0.9)])
    fig.colorbar(a, cax=bar, orientation="horizontal", ticks=[f for f in FREQ_TICKS if fr[0] <= f <= fr[1]], format="%d")
    bar.minorticks_off(); bar.tick_params(labelsize=6); bar.set_xlabel("frequency (Hz)", fontsize=7, labelpad=1)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def matches(waves):
    """Match of every pair of unit-norm whitened waveforms, maximised over time and phase: (k, k)."""
    size = 2 ** int(np.ceil(np.log2(2 * max(map(len, waves)))))
    f = np.fft.fft(np.array([np.pad(w, (0, size - len(w))) for w in waves], np.float32), axis=1).astype(np.complex64)
    f = f[:, 1:size // 2]                                             # positive frequencies: the modulus maximises the phase
    band = np.flatnonzero((np.abs(f) ** 2).max(0) > 1e-6 * (np.abs(f) ** 2).max())
    f = f[:, band[0]:band[-1] + 1]
    small = 2 ** int(np.ceil(np.log2(2 * f.shape[1])))                # band-limited: fewer time samples do
    out = np.eye(len(waves))
    for i in range(len(waves) - 1):
        z = np.abs(np.fft.ifft(f[i + 1:] * f[i].conj(), small, axis=1)).max(1) * small * 2 / size
        out[i, i + 1:] = out[i + 1:, i] = z
    return np.minimum(out, 1)


def match(cfg, res, path):
    """Left: match of every pair of templates, in the order of the bank. Right: between neighbours along a contour (too low: gaps in
    the bank; near 1: useless templates) and with the best other template."""
    b = res["bank"]
    w = [_waveform({"curve": int(c), "lam": l, "dlnf": s, "stretch": x}, res, cfg)[1] for c, l, s, x in b]
    z = matches(w)
    near = [z[i, i + 1] for i in range(len(b) - 1) if b[i, 0] == b[i + 1, 0]]
    best = (z - np.eye(len(z))).max(1)
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.2), layout="constrained")
    h = ax[0].imshow(z, origin="lower", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    fig.colorbar(h, ax=ax[0], label="match"); ax[0].set_xlabel("template"); ax[0].set_ylabel("template")
    bins = np.linspace(0, 1, 41)
    ax[1].hist(best, bins, color="0.8", label="best other template")
    if near:
        ax[1].hist(near, bins, histtype="step", color="crimson", label="next along the contour")
    ax[1].set_xlabel("match"); ax[1].set_ylabel("templates"); ax[1].legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def quality(cfg, res, path):
    """The pieces at their place, coloured by the likeness of the data to the template, over the image of the data."""
    from matplotlib.collections import LineCollection
    m, n, fr = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"]
    x = res["image"].sum(0)
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.2), layout="constrained")
    for a, im in zip(ax, (np.zeros_like(x), x)):
        a.imshow(im, origin="lower", cmap="gray", vmin=0, vmax=np.quantile(x, 0.995), interpolation="nearest")
        _axes(a, m, n, fr); a.set_xlabel("time (s)")
    mid = lambda p: p[len(p) // 4:len(p) - len(p) // 4, ::-1]          # the middle half: neighbours overlap by half
    h = LineCollection([mid(p) for p in res["tracks"]], cmap="RdYlGn", lw=2)
    h.set_array(np.array([c["likeness"] for c in res["triggers"]])); h.set_clim(0.3, 1)
    ax[0].add_collection(h)
    fig.colorbar(h, ax=ax[0], label="likeness")
    ax[0].set_ylabel("frequency (Hz)")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def growth(cfg, res, path):
    """The image from more and more data (the middle of the span, twice longer each time), with its score."""
    big, small = _font(17), _font(14)
    top = np.quantile(res["image"].max(0), 0.995)                     # one scale for all
    total = len(cfg["data"]["detectors"])
    frames, w, h = [], PANEL + 32, PANEL + 110
    s0 = [g["score"] for g in res["growth"]]
    for i, g in enumerate(res["growth"]):
        f = Image.new("RGB", (w, h), "black")
        f.paste(_tile(g["image"] / top), (16, 44))
        d = ImageDraw.Draw(f)
        t = f"{g['seconds'] / 60:.3g} min" if g["seconds"] < 7200 else f"{g['seconds'] / 3600:.3g} h"
        d.text((16, 12), f"{t} of data, {total} detector{'s' if total > 1 else ''}", font=big, fill="white")
        d.text((16, h - 58), f"score {g['score']:.2f}", font=small, fill="white")
        for j in range(len(s0)):                                      # score so far, one bar per image
            x, y = 130 + 30 * j, h - 14
            d.rectangle((x, y - 44 * max(s0[j], 0.02), x + 20, y), fill="white" if j <= i else "black", outline="gray")
        frames.append(f)
    ref = Image.new("RGB", (w, h * len(frames)))
    for j, f in enumerate(frames):
        ref.paste(f, (0, j * h))
    pal = ref.quantize(256)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[1000] * (len(frames) - 1) + [int(1000 * HOLD_S)], loop=0)


def sound(cfg, res, path_templates, path_data):
    """The pieces one after the other, along the contours: the templates, then the same with the data at their triggers (same times, whitened
    and in the image's band). 44.1 kHz mono; the frequencies are the true ones: headphones needed for the lowest."""
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    fr, rate = cfg["transform"]["frange"], 44100
    parts, at, end = [], 0.0, 0.0
    for c in sorted(res["triggers"], key=lambda c: c["node"]):
        t, x, _ = _waveform(c, res, cfg)
        data, start, fs = res["stretches"][c["stretch_index"]][3]
        i0, pad = int(round((c["gps"] + t[0] - start) * fs)), int(fs)
        k = int(round(len(t) / approximant.FS * fs))
        y = _band(data[i0 - pad:i0 + k + pad], fs, fr[0], fr[1])[pad:pad + k] * np.hanning(k)
        parts.append((at, resample_poly(x, rate, approximant.FS), resample_poly(y, rate, int(fs))))
        end = max(end, at + len(t) / approximant.FS)
        at += 0.5 * len(t) / approximant.FS
    for path, which in ((path_templates, 1), (path_data, 2)):
        out = np.zeros(int((end + 0.1) * rate))
        for p in parts:
            y, i = p[which], int(p[0] * rate)
            out[i:i + len(y)] += y / max(np.abs(y).max(), 1e-30)       # every piece as loud
        wavfile.write(path, rate, (out / np.abs(out).max() * 0.8 * 32767).astype(np.int16))


def write(cfg, res, out):
    on = cfg["outputs"]
    for f in (templates, bank, waveforms, timeline, fits, chisq, qq, match, quality):
        if on[f.__name__]:
            f(cfg, res, f"{out}/{f.__name__}.png")
    if on["reconstruction"]:
        reconstruction(cfg, res, f"{out}/reconstruction.gif")
    if on["growth"] and len(res["growth"]) > 1:
        growth(cfg, res, f"{out}/growth.gif")
    if on["sound"]:
        sound(cfg, res, f"{out}/templates.wav", f"{out}/data.wav")
