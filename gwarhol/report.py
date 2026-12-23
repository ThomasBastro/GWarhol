"""Outputs of one run: per lambda the output PNG, the GIF and the permutations; one summary figure (target, source Q-transform, one
output per lambda) and run.json (config, data sources, window GPS, fidelity and moves per lambda)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageOps
from gwarhol.animate import SCALE, save_gif
from gwarhol.solve import apply, fidelity, moves, radius_for

PRD = {"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm", "xtick.direction": "in", "ytick.direction": "in",
       "xtick.top": True, "ytick.right": True, "axes.linewidth": 0.6, "axes.grid": False, "xtick.major.size": 2.5,
       "ytick.major.size": 2.5, "xtick.minor.visible": False, "ytick.minor.visible": False}
CHANNEL_COLOURS = ("red", "lime", "blue")   # R, G, B: the colours the detectors take in the output images
FREQ_TICKS = (50, 100, 200, 500)            # Hz, on the log frequency axis


def rgb(x):
    return (x.transpose(1, 2, 0)[::-1] * 255).round().astype(np.uint8)


def channel_figure(cfg, out, path):
    """Input image as given (true colours), then one column per detector: its output channel in the colour it takes in the output
    (black -> red, green, blue), each with its colour bar (colour value 0-1)."""
    dets = cfg["data"]["detectors"]
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(1, 1 + len(dets), figsize=(7.0, 7.0 / (1 + len(dets)) * 1.08), layout="constrained")
    im = ImageOps.exif_transpose(Image.open(cfg["input"]["image"])).convert("RGBA")
    ax[0].imshow(Image.alpha_composite(Image.new("RGBA", im.size, cfg["input"].get("fill", "white")), im)); ax[0].set_xlabel("input")
    for a, det, x, col in zip(ax[1:], dets, out, CHANNEL_COLOURS):
        h = a.imshow(x[::-1], cmap=LinearSegmentedColormap.from_list(det, ["black", col]), vmin=0, vmax=1)
        a.set_xlabel(det)
        cb = fig.colorbar(h, ax=a, location="bottom", shrink=0.8, aspect=25, pad=0.01)
        cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=7, length=2)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.savefig(path, dpi=200)
    plt.close(fig)


def source_panel(ax, src, info, frange):
    """The Q-transform with its time and log frequency axes; detected structures outlined and named."""
    n = src.shape[1]
    ext = (*info["time_axis"], 0, n)
    ax.imshow(src.transpose(1, 2, 0), origin="lower", extent=ext, aspect="auto", interpolation="nearest")
    ax.set_yticks([n * np.log(f / frange[0]) / np.log(frange[1] / frange[0]) for f in FREQ_TICKS], [str(f) for f in FREQ_TICKS])
    ax.set_ylabel("frequency (Hz)", labelpad=1)
    ax.set_xlabel(info["time_label"], labelpad=1)
    if "blocks" in info:
        labels = info["blocks"][0].reshape(n, n)
        t = np.linspace(*info["time_axis"], n + 1); t = (t[:-1] + t[1:]) / 2
        for st in info["structures"]:
            m = labels == st["label"]
            ax.contour(t, np.arange(n) + 0.5, m, levels=[0.5], colors="white", linewidths=0.5)
            rc = np.argwhere(m)
            if st["kind"] == "chirp":                                  # name at the chirp's low-frequency start
                r, c = rc[np.argmin(rc[:, 1])]
                ax.text(t[c], r + 4, "chirp", color="white", fontsize=6, ha="left", va="bottom")
            else:                                                      # name beside the glitch, at its middle
                ax.text(t[min(rc[:, 1].max() + 2, n - 1)], rc[:, 0].mean(), "glitch", color="white", fontsize=6, ha="left",
                        va="center")


def summary(cfg, tgt, src, res, info):
    """Target, source Q-transform, one output per lambda."""
    plt.rcParams.update(PRD)
    k = 2 + len(res)
    fig, ax = plt.subplots(1, k, figsize=(7.0, 7.0 / k * 1.2), layout="constrained")
    ax[0].imshow(rgb(tgt)); ax[0].set_xlabel("target")
    source_panel(ax[1], src, info, cfg["transform"]["frange"])
    for a, r in zip(ax[2:], res):
        a.imshow(rgb(r["out"])); a.set_xlabel(f"$\\lambda = {r['lambda']:g}$, $r = {r['r']:.2f}$")
    for i, a in enumerate(ax):
        if i != 1:
            a.set_xticks([]); a.set_yticks([])
    fig.savefig(f"{cfg['output_dir']}/summary.png", dpi=200)
    plt.close(fig)


def write(cfg, tgt, src, solved, info):
    out_dir, n, on = cfg["output_dir"], src.shape[1], cfg["outputs"]
    png = lambda x, name: Image.fromarray(rgb(x)).resize((n * SCALE, n * SCALE), Image.NEAREST).save(f"{out_dir}/{name}.png")
    res = []
    for lam, perms in solved:
        out = apply(src, perms)
        tag = f"lambda{lam:g}"
        if on["output"]:
            png(out, f"output_{tag}")
        if on["animation"]:
            save_gif(src, perms, f"{out_dir}/anim_{tag}.gif", info.get("blocks"))
        if on["permutations"]:
            np.savez(f"{out_dir}/perms_{tag}.npz", *[p.astype(np.int32) for p in perms])
        if on["channels"]:
            channel_figure(cfg, out, f"{out_dir}/channels_{tag}.png")
        d = np.concatenate([moves(p, n) for p in perms])
        res.append({"lambda": lam, "r": round(fidelity(out, tgt), 4), "mean_move_px": round(float(d.mean()), 2),
                    "share_at_radius_cap": round(float((d >= radius_for(lam) - 0.5).mean()), 4) if lam > 0 else 0.0, "out": out})
        print(f"lambda {lam:g}: r {res[-1]['r']:.3f}, mean move {res[-1]['mean_move_px']:.1f} px, at cap {res[-1]['share_at_radius_cap']:.4f}",
              flush=True)
    if on["source"]:
        png(src, "source")
    if on["target"]:
        png(tgt, "target")
    if on["summary"]:
        summary(cfg, tgt, src, res, info)
    json.dump({"config": cfg, **{k_: v for k_, v in info.items() if k_ not in ("time_axis", "blocks")},
               "results": [{k_: v for k_, v in r.items() if k_ != "out"} for r in res]}, open(f"{out_dir}/run.json", "w"), indent=1)
