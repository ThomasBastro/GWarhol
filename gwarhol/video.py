"""GWarhol video: a clip rebuilt frame by frame by the unmodelled mode (gwarhol/series.py). The data are read and ridge-filtered once for
all frames, and a piece that barely moves keeps its data from one frame to the next (video.keep_px), so the video does not flicker.
Frames in and videos out through ffmpeg."""
import json
import os
import shutil
import subprocess
import tempfile
import time
import numpy as np
from PIL import Image

PROGRESS = 100          # frames between two progress lines
BATCH = 8               # frames per modelled search (modelled.main_batch)


def _tool(name):
    exe = shutil.which(name)
    if exe is None:
        raise ValueError(f"GWarhol video needs {name} (part of ffmpeg) on the PATH")
    return exe


def duration(path):
    """Length of a clip, in seconds (ffprobe)."""
    out = subprocess.run([_tool("ffprobe"), "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True)
    if out.returncode or not out.stdout.strip():
        raise ValueError(f"{path}: not a video ffprobe can read ({out.stderr.strip()[:200]})")
    return float(out.stdout)


def frames(path, fps, folder):
    """The clip's frames at fps, as PNGs in folder (00001.png, ...), in order."""
    subprocess.run([_tool("ffmpeg"), "-v", "error", "-y", "-i", path, "-vf", f"fps={fps:g}", f"{folder}/%05d.png"], check=True)
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".png"))


def encode(folder, fps, out):
    """An MP4 (H.264, playable everywhere) of the PNGs 00001.png, ... of folder, at fps."""
    subprocess.run([_tool("ffmpeg"), "-v", "error", "-y", "-framerate", f"{fps:g}", "-i", f"{folder}/%05d.png", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", out], check=True)


def _unmodelled(cfg, pngs, tmp, info):
    """Per frame, in order: its image (PIL, None for a frame without lines) and its row of run.json. The data are prepared once, and
    the previous frame's triggers handed to the next search (continuity)."""
    from gwarhol.data import span
    from gwarhol.image import load_target
    from gwarhol.report import rgb
    from gwarhol.series import prepare, search
    inp, n = cfg["input"], cfg["transform"]["pixels"]
    prep, keep = prepare(cfg, *span(cfg["data"])), None
    info["sources"] = prep["sources"]
    for k, p in enumerate(pngs):
        inp["image"] = p                                               # the unmodelled search reads its contours from here
        tgt = load_target(p, inp["kind"], n, inp.get("fill", "white"), inp.get("crop"))
        try:
            res = search(cfg, prep, tgt, keep, extras=False)
        except ValueError as e:                                        # a frame without lines (black, fade)
            if "no contour" not in str(e):
                raise
            yield None, {"frame": k + 1, "pieces": 0, "reused": None, "score": None}
            continue
        keep = res["keep"]
        yield Image.fromarray(rgb(res["image"])), {"frame": k + 1, "pieces": len(res["triggers"]), "score": res["score"][0],
                                                   "reused": res["reused"] / max(len(res["triggers"]), 1)}


def _modelled(cfg, pngs, tmp, info):
    """The same for the modelled mode: BATCH frames per search (modelled.main_batch, the data read once per batch), every frame on its
    own (no continuity)."""
    from gwarhol.config import OUTPUTS
    from gwarhol.modelled import main_batch
    c = {**cfg, "output_dir": f"{tmp}/m", "outputs": {k: k == "output" for k in OUTPUTS["modelled"]}}
    for b in range(0, len(pngs), BATCH):
        main_batch(c, pngs[b:b + BATCH])
        for k, p in enumerate(pngs[b:b + BATCH], b):
            run = f"{tmp}/m/{os.path.splitext(os.path.basename(p))[0]}"
            if not os.path.exists(f"{run}/output.png"):                # no contour in this frame
                yield None, {"frame": k + 1, "pieces": 0, "score": None}
                continue
            r = json.load(open(f"{run}/run.json"))
            info.setdefault("sources", r.get("sources"))
            img = Image.open(f"{run}/output.png").convert("RGB")
            shutil.rmtree(run)                                         # this frame's run, inside the temporary folder
            yield img, {"frame": k + 1, "pieces": len(r["triggers"]), "score": r["score"][0]}


def main(cfg):
    from gwarhol.animate import SCALE
    from gwarhol.image import load_target
    from gwarhol.report import rgb
    inp, v, out, n = cfg["input"], cfg["video"], cfg["output_dir"], cfg["transform"]["pixels"]
    secs = duration(inp["video"])
    if secs > v["max_seconds"]:
        raise ValueError(f"{inp['video']} lasts {secs:.1f} s, more than video.max_seconds ({v['max_seconds']:g} s)")
    os.makedirs(out, exist_ok=True)
    size, info = (n * SCALE, n * SCALE), {}
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("in", "out", "side"):
            os.makedirs(f"{tmp}/{f}")
        pngs = frames(inp["video"], v["fps"], f"{tmp}/in")
        print(f"{len(pngs)} frames ({secs:.1f} s at {v['fps']:g} fps)", flush=True)
        a, rows, t0 = Image.new("RGB", size), [], time.time()
        steps = (_modelled if cfg["rearrange"]["mode"] == "modelled" else _unmodelled)(cfg, pngs, tmp, info)
        for k, (img, row) in enumerate(steps):
            a = a if img is None else img.resize(size, Image.NEAREST)  # a frame without lines repeats the previous image
            rows.append(row)
            tgt = load_target(pngs[k], inp["kind"], n, inp.get("fill", "white"), inp.get("crop"))
            a.save(f"{tmp}/out/{k + 1:05d}.png")
            side = Image.new("RGB", (2 * size[0], size[1]))
            side.paste(Image.fromarray(rgb(tgt)).resize(size, Image.NEAREST), (0, 0)); side.paste(a, (size[0], 0))
            side.save(f"{tmp}/side/{k + 1:05d}.png")
            if k == 0 or (k + 1) % PROGRESS == 0:
                per = (time.time() - t0) / (k + 1)
                print(f"frame {k + 1}/{len(pngs)}: {per:.1f} s per frame, about {per * (len(pngs) - k - 1) / 60:.0f} min left", flush=True)
        for name, folder in (("video", "out"), ("side_by_side", "side")):
            if cfg["outputs"][name]:
                encode(f"{tmp}/{folder}", v["fps"], f"{out}/{'output' if name == 'video' else name}.mp4")
    done = [r for r in rows if r["score"] is not None]
    reused = [r["reused"] for r in done[1:] if "reused" in r]
    print(f"{len(rows)} frames in {(time.time() - t0) / 60:.1f} min; median score {np.median([r['score'] for r in done] or [0]):.2f}"
          + (f", median share of pieces reused {np.median(reused):.0%}" if reused else ""), flush=True)
    with open(f"{out}/run.json", "w") as f:
        json.dump({"config": cfg, "sources": info.get("sources"), "frames": rows}, f, indent=1, default=str)
