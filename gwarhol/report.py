"""Outputs of one run: per lambda the output PNG, the GIF and the permutations; one summary figure (target, source Q-transform, one
output per lambda) and run.json (config, data sources, window GPS, fidelity and moves per lambda)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from gwpy.plot.colors import GW_OBSERVATORY_COLORS
from PIL import Image, ImageOps
from gwarhol.animate import SCALE, save_gif
from gwarhol.solve import apply, fidelity, moves, radius_for

PRD = {"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm", "xtick.direction": "in", "ytick.direction": "in",
       "xtick.top": True, "ytick.right": True, "axes.linewidth": 0.6, "axes.grid": False}


def rgb(x):
    return (x.transpose(1, 2, 0)[::-1] * 255).round().astype(np.uint8)


def channel_figure(cfg, out, path):
    """Input image as given (true colours), then one column per detector: its output channel in the detector's official colour
    (gwpy GW_OBSERVATORY_COLORS), black -> colour."""
    dets = cfg["data"]["detectors"]
    plt.rcParams.update(PRD)
    fig, ax = plt.subplots(1, 1 + len(dets), figsize=(7.0, 7.0 / (1 + len(dets)) * 1.2))
    im = ImageOps.exif_transpose(Image.open(cfg["input"]["image"])).convert("RGBA")
    ax[0].imshow(Image.alpha_composite(Image.new("RGBA", im.size, cfg["input"].get("fill", "white")), im)); ax[0].set_xlabel("input")
    for a, det, x in zip(ax[1:], dets, out):
        a.imshow(x[::-1], cmap=LinearSegmentedColormap.from_list(det, ["black", GW_OBSERVATORY_COLORS[det]]), vmin=0, vmax=1)
        a.set_xlabel(det)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(pad=0.2, w_pad=0.3)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write(cfg, tgt, src, solved, info):
    out_dir, n = cfg["output_dir"], src.shape[1]
    res = []
    for lam, perms in solved:
        out = apply(src, perms)
        tag = f"lambda{lam:g}"
        Image.fromarray(rgb(out)).resize((n * SCALE, n * SCALE), Image.NEAREST).save(f"{out_dir}/output_{tag}.png")
        save_gif(src, perms, f"{out_dir}/anim_{tag}.gif", info.get("blocks"))
        np.savez(f"{out_dir}/perms_{tag}.npz", *[p.astype(np.int32) for p in perms])
        channel_figure(cfg, out, f"{out_dir}/channels_{tag}.png")
        d = np.concatenate([moves(p, n) for p in perms])
        res.append({"lambda": lam, "r": round(fidelity(out, tgt), 4), "mean_move_px": round(float(d.mean()), 2),
                    "share_at_radius_cap": round(float((d >= radius_for(lam) - 0.5).mean()), 4) if lam > 0 else 0.0, "out": out})
        print(f"lambda {lam:g}: r {res[-1]['r']:.3f}, mean move {res[-1]['mean_move_px']:.1f} px, at cap {res[-1]['share_at_radius_cap']:.4f}",
              flush=True)
    Image.fromarray(rgb(src)).resize((n * SCALE, n * SCALE), Image.NEAREST).save(f"{out_dir}/source.png")
    Image.fromarray(rgb(tgt)).resize((n * SCALE, n * SCALE), Image.NEAREST).save(f"{out_dir}/target.png")
    plt.rcParams.update(PRD)
    k = 2 + len(res)
    fig, ax = plt.subplots(1, k, figsize=(7.0, 7.0 / k * 1.25))
    ax[0].imshow(rgb(tgt)); ax[0].set_xlabel("target")
    ax[1].imshow(rgb(src), extent=(*info["time_axis"], 0, n), aspect="auto")
    ax[1].set_xlabel(info["time_label"], labelpad=1)
    for a, r in zip(ax[2:], res):
        a.imshow(rgb(r["out"])); a.set_xlabel(f"$\\lambda$={r['lambda']:g}, $r$={r['r']:.2f}", labelpad=1)
    for i, a in enumerate(ax):
        a.set_yticks([])
        if i != 1:
            a.set_xticks([])
    fig.tight_layout(pad=0.2, w_pad=0.3)
    fig.savefig(f"{out_dir}/summary.png", dpi=200)
    json.dump({"config": cfg, **{k_: v for k_, v in info.items() if k_ not in ("time_axis", "blocks")},
               "results": [{k_: v for k_, v in r.items() if k_ != "out"} for r in res]}, open(f"{out_dir}/run.json", "w"), indent=1)
