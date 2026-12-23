"""Figures of the modelled mode: templates.png (a few templates followed from the image to the data), bank.png (all of them) and
reconstruction.gif (the mosaic built trigger by trigger)."""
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
    ax.set_xticks(t / m["dt"] - 0.5, [f"{x:g}" for x in t])
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(-0.5, n - 0.5)


def _waveform(c, res, cfg):
    m = cfg["rearrange"]["modelled"]
    tr = approximant.track(res["pieces"][c["curve"]][0], c["lam"], c["dlnf"], c["stretch"])
    q = cfg["transform"]["q"] or approximant.tile_q(tr[:, 1], tr, m["dt"], m["rows"], m["tile_stretch"])
    x, t0 = approximant.whitened(tr, q)
    return t0 + np.arange(len(x)) / approximant.FS, x, tr


def templates(cfg, res, path):
    """SHOWN templates spread over the slopes and frequencies: its place in the image; its whitened waveform; its own spectrogram;
    the data's at its best trigger."""
    m, n, fr, dets = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"], cfg["data"]["detectors"]
    slope = [np.arctan2(np.ptp(p[:, 0]), np.ptp(p[:, 1])) for p in res["tracks"]]
    pick = []
    for i, g in enumerate(np.array_split(np.argsort(slope), min(SHOWN, len(slope)))):    # flat -> vertical
        third = np.array_split(sorted(g, key=lambda k: res["tracks"][k][:, 0].mean()), 3)[(1, 2, 0)[i % 3]]   # middle, high, low
        pick.append(max(third if len(third) else g, key=lambda k: res["triggers"][k]["likeness"]))
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(4, len(pick), figsize=(1.55 * len(pick) + 0.5, 6.4), layout="constrained", squeeze=False)
    for a, k in zip(ax.T, pick):
        c, p = res["triggers"][k], res["tracks"][k]
        col = CHANNEL_COLOURS[dets.index(c["detector"])]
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
        for b, im in ((a[2], res["pictures"][k]), (a[3], res["maps"][k])):
            b.imshow(im, origin="lower", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            _axes(b, m, n, fr)
            b.set_xlim(c0 - 16, c0 + 16); b.set_ylim(r0 - 16, r0 + 16)
            b.set_xticks([])
        a[3].set_xlabel(f"{c['detector']}, SNR {c['snr']:.1f}\n" + rf"$\chi^2_r$ {c['chisq']:.1f}, likeness {c['likeness']:.2f}", fontsize=7)
        a[3].spines[:].set_color(col); a[3].spines[:].set_linewidth(1.5)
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
