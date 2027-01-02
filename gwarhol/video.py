"""GWarhol video: a clip rebuilt frame by frame. Unmodelled mode (gwarhol/series.py): the data are read and ridge-filtered once for all
frames, and a piece that barely moves keeps its data from one frame to the next (video.keep_px), so the video does not flicker. Modelled
mode: BATCH frames per search, video.searches searches at once. Frames in and videos out through ffmpeg.

Every finished frame is kept in output_dir/partial_<settings> until the videos are written: the same command run again after an
interruption goes on from there, and gives the video an uninterrupted run would have given. With video.only, a part of the clip is made
as it will be in the whole one, and its frames are kept for the run without this option."""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import traceback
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


def _settings(cfg):
    """Fingerprint of all that decides a frame's image: a run only goes on from frames made with the same settings and clip."""
    st, v = os.stat(cfg["input"]["video"]), cfg["video"]
    what = [{k: cfg[k] for k in ("input", "data", "transform", "rearrange")}, v["fps"], v["keep_px"], st.st_size, st.st_mtime_ns]
    return hashlib.sha256(json.dumps(what, sort_keys=True, default=str).encode()).hexdigest()[:10]


def _put(path, x):
    """x as JSON in path, whole or not at all, whenever the run stops."""
    with open(path + ".tmp", "w") as f:
        json.dump(x, f, default=lambda a: a.tolist())
    os.replace(path + ".tmp", path)


def _save(work, k, img, row, sources, level=None):
    """Frame k (from 0) is finished: its image (PIL, None for a frame without lines), then its row of run.json. level: what main brings to
    white, if the image is not on its final colour scale."""
    if img is not None:
        img.save(f"{work}/{k + 1:05d}.png")
    _put(f"{work}/{k + 1:05d}.json", {"row": {"frame": k + 1, **row}, "sources": sources, "level": level})


def _finished(work, k):
    return os.path.exists(f"{work}/{k + 1:05d}.json")


def _unmodelled(cfg, pngs, work, tmp):
    """Finishes the frames in order -> their numbers. The data are prepared once, and the previous frame's triggers handed to the next
    search (continuity); they are kept in work (keep_<frame>.json) for a run that goes on from there."""
    from gwarhol.data import span
    from gwarhol.image import load_target
    from gwarhol.report import rgb
    from gwarhol.series import prepare, search
    inp, n = cfg["input"], cfg["transform"]["pixels"]
    first = next(k for k in range(len(pngs)) if not _finished(work, k))
    path = lambda k: f"{work}/keep_{k + 1:05d}.json"
    last = max((k for k in range(first) if os.path.exists(path(k))), default=None)
    keep = None if last is None else [{**c, "track": np.array(c["track"])} for c in json.load(open(path(last)))]
    prep = prepare(cfg, *span(cfg["data"]))
    for k in range(first, len(pngs)):
        inp["image"] = pngs[k]                                         # the unmodelled search reads its contours from here
        tgt = load_target(pngs[k], inp["kind"], n, inp.get("fill", "white"), inp.get("crop"))
        try:
            res = search(cfg, prep, tgt, keep, extras=False)
        except ValueError as e:                                        # a frame without lines (black, fade)
            if "no contour" not in str(e):
                raise
            _save(work, k, None, {"pieces": 0, "reused": None, "score": None}, prep["sources"])
            yield k
            continue
        keep = res["keep"]
        _put(path(k), keep)                                            # before the frame is marked finished
        _save(work, k, Image.fromarray(rgb(res["image"])), {"pieces": len(res["triggers"]), "score": res["score"][0],
                                                             "reused": res["reused"] / max(len(res["triggers"]), 1)},
              prep["sources"], float(np.quantile(res["image"].max(0), 0.995)))                       # as series.write
        if last is not None:
            os.remove(path(last))
        last = k
        yield k


def _layers(cfg, d, work, k, how):
    """Finishes frame k from its two searches (the runs view_ and inset_ of the folder d)."""
    from gwarhol import dynamic, layers
    from gwarhol.report import rgb
    n, m, images, runs = cfg["transform"]["pixels"], cfg["rearrange"]["modelled"], [], []
    for run in (f"{d}/inset_{k + 1:05d}", f"{d}/view_{k + 1:05d}"):
        there = os.path.exists(f"{run}/output.png")
        images.append(np.asarray(Image.open(f"{run}/output.png").convert("RGB").resize((n, n), Image.NEAREST), float).transpose(2, 0, 1)[:, ::-1] / 255
                      if there else None)
        runs += [json.load(open(f"{run}/run.json"))] if there else []
    if not runs:
        _save(work, k, None, {"pieces": 0, "score": None, **how}, None)
        return
    x = layers.assemble(*images, dynamic.curves(work, k, "inset"), dynamic.curves(work, k, "scenery"), how["box"], n, m["scenery_level"], m["blend_px"])
    pieces = [len(r["triggers"]) for r in runs]
    _save(work, k, Image.fromarray(rgb(x)), {"pieces": sum(pieces), "score": float(np.average([r["score"][0] for r in runs], weights=pieces)), **how},
          runs[0]["sources"])


def _batch(cfg, pngs, ks, work, tmp, chosen=None):
    """The frames ks of pngs in one modelled search; if it fails, one search each, so that a bad frame does not take the others with it
    -> the frames that failed. A frame where nothing is found is one without lines.
    chosen: per frame, what dynamic.choose or layers.choose took (contours: dynamic, layers)."""
    from gwarhol import dynamic, layers
    from gwarhol.config import OUTPUTS
    from gwarhol.modelled import main_batch

    extra = lambda k: chosen[k] if chosen else {}

    def go(ks):
        apart = [k for k in ks if chosen and chosen[k]["contours"] == "layers"]
        todo = [(pngs[k], k, chosen and chosen[k]["contours"]) for k in ks if k not in apart]
        todo += [(f"{work}/{png}_{k + 1:05d}.png", k, how) for k in apart for png, how in (("view", "scenery"), ("inset", "inset"))]
        known = [[dynamic.curves(work, k, how) for _, k, how in todo]] if chosen else []
        with tempfile.TemporaryDirectory(dir=tmp) as d:
            main_batch({**cfg, "output_dir": d, "outputs": {k: k == "output" for k in OUTPUTS["modelled"]}}, [p for p, _, _ in todo], *known)
            for k in apart:
                _layers(cfg, d, work, k, chosen[k])
            for k in set(ks) - set(apart):
                run = f"{d}/{os.path.splitext(os.path.basename(pngs[k]))[0]}"
                if not os.path.exists(f"{run}/output.png"):            # no contour in this frame
                    _save(work, k, None, {"pieces": 0, "score": None, **extra(k)}, None)
                    continue
                r = json.load(open(f"{run}/run.json"))
                _save(work, k, Image.open(f"{run}/output.png").convert("RGB"), {"pieces": len(r["triggers"]), "score": r["score"][0], **extra(k)},
                      r["sources"])

    for group in [ks] + [[k] for k in ks]:
        group = [k for k in group if not _finished(work, k)]
        try:
            if group:
                go(group)
        except Exception as e:
            if len(group) == 1 and isinstance(e, ValueError) and "no trigger" in str(e):
                _save(work, group[0], None, {"pieces": 0, "score": None, **extra(group[0])}, None)
            else:
                traceback.print_exc()
    return [k for k in ks if not _finished(work, k)]


def _wanted(cfg, n):
    """Numbers of the frames to make, of the n of the clip: all, or those of video.only."""
    v = cfg["video"]
    return [k for k in range(n) if v["only"] is None or v["only"][0] <= k / v["fps"] < v["only"][1]]


def _shown(work, pngs):
    """The part of every frame that is shown (contours: layers), or the frames themselves."""
    views = [f"{work}/view_{k + 1:05d}.png" for k in range(len(pngs))]
    return views if all(map(os.path.exists, views)) else pngs


def _modelled(cfg, pngs, work, tmp):
    """Finishes the frames (_wanted) BATCH at a time, video.searches searches at once -> their numbers. Every frame on its own (no continuity)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    from gwarhol import dynamic, layers
    chosen, size, contours = None, BATCH, cfg["rearrange"]["modelled"]["contours"]
    if contours in ("dynamic", "layers"):
        chosen = (layers if contours == "layers" else dynamic).choose(cfg, pngs, work)
        if contours == "layers":                                       # two searches per frame, on the part of it that is shown
            cfg, pngs, size = {**cfg, "input": {**cfg["input"], "crop": None}}, _shown(work, pngs), BATCH // 2
        how = [c["contours"] for c in chosen]
        print("contours: " + ", ".join(f"{h} in {how.count(h)} frames" for h in sorted(set(how))) + f", {sum(a != b for a, b in zip(how, how[1:]))} changes", flush=True)
        if cfg["outputs"]["contours"]:
            dynamic.sheet(cfg, pngs, work, chosen, f"{cfg['output_dir']}/contours.png")
    todo = [k for k in _wanted(cfg, len(pngs)) if not _finished(work, k)]
    todo, failed = [todo[i:i + size] for i in range(0, len(todo), size)], []
    with ProcessPoolExecutor(int(cfg["video"]["searches"]), get_context("spawn")) as pool:
        jobs = {pool.submit(_batch, cfg, pngs, ks, work, tmp, chosen): ks for ks in todo}
        try:
            for j in as_completed(jobs):
                bad = j.result()
                failed += bad
                if len(bad) == len(jobs[j]):                           # not one frame's fault: the others would fail too
                    raise RuntimeError(f"no frame of {[k + 1 for k in bad]} could be searched, see the error above; the finished frames are kept")
                yield from (k for k in jobs[j] if k not in bad)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    if failed:
        raise RuntimeError(f"frames {sorted(k + 1 for k in failed)} failed, see the errors above; run the same command again to retry only these")


def main(cfg):
    from gwarhol.animate import SCALE
    from gwarhol.image import load_target
    from gwarhol.report import rgb
    inp, v, out, n = cfg["input"], cfg["video"], cfg["output_dir"], cfg["transform"]["pixels"]
    secs = duration(inp["video"])
    if v["only"]:
        if v["only"][0] >= secs:
            raise ValueError(f"video.only starts after the end of {inp['video']} ({secs:.1f} s)")
        secs = min(secs, v["only"][1]) - v["only"][0]
    part = "_{:g}-{:g}s".format(*v["only"]) if v["only"] else ""        # its files do not take the place of the whole clip's
    if secs > v["max_seconds"]:
        raise ValueError(f"{inp['video']}: {secs:.1f} s to make, more than video.max_seconds ({v['max_seconds']:g} s)")
    work, size, t0 = f"{out}/partial_{_settings(cfg)}", (n * SCALE, n * SCALE), time.time()
    os.makedirs(work, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("in", "out", "side"):
            os.makedirs(f"{tmp}/{f}")
        pngs = frames(inp["video"], v["fps"], f"{tmp}/in")
        ks = _wanted(cfg, len(pngs))
        old = sum(_finished(work, k) for k in ks)
        print(f"{len(ks)} frames ({secs:.1f} s at {v['fps']:g} fps)" + (f", {old} already done by an earlier run" if old else ""), flush=True)
        if old < len(ks):
            steps, soon = (_modelled, BATCH * int(v["searches"])) if cfg["rearrange"]["mode"] == "modelled" else (_unmodelled, 5)
            for i, _ in enumerate(steps(cfg, pngs, work, tmp), 1):
                if i == soon or i % PROGRESS == 0:
                    per = (time.time() - t0) / i
                    print(f"{old + i}/{len(ks)} frames: {per:.1f} s per frame, about {per * (len(ks) - old - i) / 60:.0f} min left", flush=True)
        done = [json.load(open(f"{work}/{k + 1:05d}.json")) for k in ks]
        a, rows = Image.new("RGB", size), [d["row"] for d in done]
        shown = _shown(work, pngs)
        crop = inp.get("crop") if shown is pngs else None
        level = np.median([d["level"] for d in done if d["level"]] or [1])                     # one for the clip: a level per frame flickers
        for i, (k, row) in enumerate(zip(ks, rows)):
            if row["score"] is not None:                               # a frame without lines repeats the previous image
                a = Image.open(f"{work}/{k + 1:05d}.png").convert("RGB").resize(size, Image.NEAREST)
                if done[i]["level"]:
                    a = a.point(lambda x: min(round(x / level), 255))
            tgt = load_target(shown[k], inp["kind"], n, inp.get("fill", "white"), crop)
            a.save(f"{tmp}/out/{i + 1:05d}.png")
            side = Image.new("RGB", (2 * size[0], size[1]))
            side.paste(Image.fromarray(rgb(tgt)).resize(size, Image.NEAREST), (0, 0)); side.paste(a, (size[0], 0))
            side.save(f"{tmp}/side/{i + 1:05d}.png")
        for name, folder in (("video", "out"), ("side_by_side", "side")):
            if cfg["outputs"][name]:
                encode(f"{tmp}/{folder}", v["fps"], f"{out}/{'output' if name == 'video' else name}{part}.mp4")
    scored = [r for r in rows if r["score"] is not None]
    reused = [r["reused"] for r in scored[1:] if "reused" in r]
    print(f"{len(rows)} frames in {(time.time() - t0) / 60:.1f} min" + (f" ({old} from an earlier run)" if old else "")
          + f"; median score {np.median([r['score'] for r in scored] or [0]):.2f}"
          + (f", median share of pieces reused {np.median(reused):.0%}" if reused else ""), flush=True)
    with open(f"{out}/run{part}.json", "w") as f:
        json.dump({"config": cfg, "sources": next((d["sources"] for d in done if d["sources"]), None), "frames": rows}, f, indent=1, default=str)
    if not part:
        shutil.rmtree(work)                                            # this run's own frames, now in the videos
