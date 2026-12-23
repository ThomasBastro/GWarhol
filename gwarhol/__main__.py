"""Rebuild an image from the Q-transform pixels of GW detectors (one detector per colour channel, each channel an exact permutation).
Run: ~/venvs/memwb/bin/python -m gwarhol configs/<name>.yaml   (spec: docs/superpowers/specs/2026-12-22-gwarhol-design.md)"""
import os
import sys
import numpy as np
from gwarhol.config import load_config
from gwarhol.data import mdc_strain, strain
from gwarhol.image import load_target
from gwarhol.qtransform import DT, colour_map, equalise
from gwarhol.report import write
from gwarhol.solve import apply, fidelity, solve_anchored, solve_channels, solve_joint, solve_one
from gwarhol.contours import ml_curves
from gwarhol.structures import find_structures, place

PAD = 256               # s: strain read on each side of the span (whitening ASD, Q-transform edges)
STRIDE = 4              # columns (1 s) between candidate windows in interval mode

cfg = load_config(sys.argv[1])
os.makedirs(cfg["output_dir"], exist_ok=True)
n, d = cfg["transform"]["pixels"], cfg["data"]
tgt = load_target(cfg["input"]["image"], cfg["input"]["kind"], n, cfg["input"].get("fill", "white"), cfg["input"].get("crop"))
if d["source"] == "event":
    gps0, gps1 = d["event_gps"] + d["window"][0], d["event_gps"] + d["window"][1]
else:
    gps0, gps1 = d["interval"]
if cfg["rearrange"]["mode"] == "modelled":                            # matched-filter search with the image's contours as templates
    from gwarhol import modelled
    modelled.write(cfg, tgt, modelled.run(cfg, tgt, gps0, gps1))
    sys.exit()
maps, sources = [], {}
for det in d["detectors"]:
    ts, sources[det] = mdc_strain(det, gps0 - PAD, gps1 + PAD, d["mdc"], d["event_gps"]) if "mdc" in d else strain(det, gps0 - PAD, gps1 + PAD)
    maps.append(colour_map(ts, gps0, gps1, cfg["transform"]))
    print(f"{det}: {sources[det]}", flush=True)
maps += [np.zeros_like(maps[0])] * (3 - len(maps))                   # fewer than three detectors: empty channels
full = raw = np.stack(maps)
if cfg["transform"]["equalise"]:                                      # colours uniform per detector: no cast, full range
    full = equalise(raw)
if d["source"] == "event":
    c0 = 0
else:                                                                 # best window by R0, the exact lambda = 0 fidelity
    starts = range(0, full.shape[2] - n + 1, STRIDE)
    r0 = [fidelity(apply(full[:, :, c:c + n], [solve_one(full[k, :, c:c + n], tgt[k], 0) for k in range(3)]), tgt) for c in starts]
    c0 = starts[int(np.argmax(r0))]
    print(f"interval: best of {len(r0)} windows by R0 starts at GPS {gps0 + c0 * DT:.2f} (R0 {max(r0):.3f})", flush=True)
src = full[:, :, c0:c0 + n].copy()
w0 = gps0 + c0 * DT
ref = d.get("event_gps", w0)
info = {"sources": sources, "window_gps": [w0, w0 + n * DT], "event_gps": d.get("event_gps"),
        "time_axis": (w0 - ref, w0 + n * DT - ref), "time_label": "time from event (s)" if "event_gps" in d else "time from window start (s)"}
r = cfg["rearrange"]
if r["mode"] == "structures":                                         # rigid structures, one transform for all channels
    from multiprocessing import Pool
    st = r["structures"]
    labels, info["structures"] = find_structures(raw[:, :, c0:c0 + n], st, cfg["transform"]["frange"])   # on the energy scale
    how = {"auto": "ml" if cfg["input"]["kind"] == "photo" else "iso"}.get(st["contours"], st["contours"])
    curves = ml_curves(cfg["input"]["image"], cfg["input"]["kind"], n, cfg["input"].get("fill", "white")) if how == "ml" else None
    anchors, transforms = place(src, tgt, labels, st, curves)
    for s_, tr in zip(sorted(info["structures"], key=lambda x: x["label"]), sorted(transforms, key=lambda x: x["label"])):
        s_.update(tr)
    info["blocks"] = (labels.ravel(), transforms)                     # the GIF flies each structure as one block
    print("structures:", info["structures"], flush=True)
    stiff = labels.ravel() > 0
    solved = []
    for lam in r["lambda"]:
        with Pool(3) as pool:
            solved.append((lam, pool.starmap(solve_anchored, [(src[k], tgt[k], anchors, stiff, lam, st["lambda_object"],
                                                                st["object_radius"]) for k in range(3)])))
else:
    solver = solve_joint if r["mode"] == "joint" else solve_channels
    solved = [(lam, solver(src, tgt, lam)) for lam in r["lambda"]]
write(cfg, tgt, src, solved, info)
