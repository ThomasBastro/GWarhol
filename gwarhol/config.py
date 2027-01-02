"""The run's YAML (trust boundary: written by hand). Numbers are cast to float (PyYAML reads 1e-3 as a string); an event window must
span pixels x DT, an interval at least one window."""
import yaml
from gwarhol.qtransform import DT

# Structures mode defaults (gwarhol/structures.py): chirp_z: track significance to keep a chirp; chirps: most CBC tracks searched; ridge_low, ridge_high: hysteresis
# thresholds of the Sato ridge filter for glitches, in MAD above its median; min_pixels: smallest glitch; angle_step (deg) and scales (>= 1): placement grid; lambda_object: stiff
# displacement penalty of structure pixels; object_radius (px): how far a structure pixel may land from its anchor; deform: number of
# largest structures bent along the image's curves (the others move rigidly); contours: where those curves come from, auto (ml for
# photos, iso for drawings) | ml (subject outline + learned edges, contours.py) | iso (the luminance iso-line).
STRUCTURES = {"chirp_z": 6.0, "ridge_low": 3.0, "ridge_high": 6.0, "min_pixels": 50, "angle_step": 15, "scales": [1.0, 1.25, 1.5], "lambda_object": 0.1,
              "object_radius": 2, "deform": 2, "chirps": 1,
              "contours": "auto"}

# Unmodelled mode (gwarhol/series.py: the image's contour pieces matched to the ridges of a whole span of data), options under
# rearrange.unmodelled. dt (s): duration of an image pixel; piece_px: length of a contour piece (adaptive contours choose their own);
# max_duration (s): longest piece; contours: auto (adaptive for photos, strokes for drawings) | adaptive | ml | strokes | silhouette;
# ridge: ml (multi-Q network, ridge_net.py) | sato (Sato filter at Q = 8); max_curves, min_curve (px),
# edge_level, separation, subject_only: the lines kept (as in modelled mode); shifts_px: frequency shifts tried for a piece; tile_stretch:
# with q: auto, most the tiles are drawn out along a piece; followup: candidates per piece compared in the spectrogram; blend_px: width
# of the mosaic's seams; gamma: tone curve of the spectrograms; growth_steps: images of growth.gif, each from twice the data before.
UNMODELLED = {"dt": 0.03125, "piece_px": 8, "max_duration": 1.0, "contours": "auto", "ridge": "ml", "max_curves": 60, "min_curve": 5, "edge_level": 0.5,
              "separation": 2.0, "subject_only": True, "shifts_px": [0], "tile_stretch": 3.0, "followup": 50, "blend_px": 2.5, "gamma": 1.5,
              "growth_steps": 6}

# GWarhol video (gwarhol/video.py), an unmodelled or modelled config with input.video: fps: frames taken per second of the clip; max_seconds: longest
# clip accepted; keep_px (unmodelled only): a piece keeps the previous frame's data when its track lies within this mean distance (px)
# of the old one; searches (modelled only): searches of 8 frames run at once, each of about one process per detector.
VIDEO = {"fps": 15.0, "max_seconds": 20.0, "keep_px": 1.5, "searches": 2.0, "only": None}

# Modelled mode defaults (gwarhol/modelled.py). dt (s): duration of an image pixel, short so that a template is short and its SNR is
# gathered in a loud moment; piece_px: length of a contour piece; max_duration (s): longest template allowed; contours: auto (ml for
# photos, strokes for drawings) | ml | strokes | silhouette (borders between dark and light, for black and white images) | subject (the
# subject's lines, then the strongest of the scenery until all make scenery_px) | dynamic (GWarhol video: subject or silhouette, per frame, gwarhol/dynamic.py)
# | layers (GWarhol video of photos: the subject and the scenery searched apart, the scenery's brightness times scenery_level, gwarhol/layers.py);
# max_curves, min_curve (px): lines kept; separation (px between two lines; ml and silhouette); ml only: edge_level (DexiNed
# probability of an edge), subject_only (lines outside the salient subject dropped: the background); lam_step,
# shifts_px, stretches: the bank around the pieces; chisq_bins: 0 or 1 = no chi-squared; tile_stretch: with q: auto, most the tiles are
# drawn out along a piece; followup: triggers per piece compared with the template in the spectrogram (1 = the best reweighted SNR
# alone); blend_px: width of the mosaic's seams; gamma: tone curve of the spectrograms (> 1: darker noise); growth_steps: images of growth.gif, each from
# twice the data of the one before (1: none).
MODELLED = {"dt": 0.03125, "piece_px": 8, "max_duration": 1.0, "contours": "auto", "max_curves": 60, "min_curve": 5, "edge_level": 0.5, "separation": 2.0,
            "subject_only": True, "scenery_px": 450.0, "scenery_level": 0.5, "lam_step": 0.5, "shifts_px": [0], "stretches": [1.0], "snr_threshold": 4.5, "chisq_bins": 4,
            "tile_stretch": 3.0, "followup": 50, "blend_px": 2.5, "gamma": 1.5, "growth_steps": 6}


# A sound instead of an image in modelled mode (see _audio); AUDIO_FMAX: 0.45 of approximant.FS, where the templates are cut.
AUDIO, AUDIO_FMAX = {"start": 0.0, "duration": None, "transpose": 0.0, "attacks": 8.0, "loudness": "none"}, 921.6

# Files a run can write, by command; all of them unless switched off (outputs: {name: false}, or --skip name). run.json always is.
OUTPUTS = {"structure": ("output", "animation", "permutations", "channels", "source", "target", "summary"),
           "video": ("video", "side_by_side", "contours"),
           "unmodelled": ("output", "output_all", "channels", "control", "target", "summary", "reconstruction", "growth", "pieces"),
           "modelled": ("output", "output_all", "channels", "control", "target", "summary", "reconstruction", "growth", "quality", "templates",
                        "bank", "waveforms", "match", "timeline", "fits", "chisq", "qq", "sound")}


def _audio(c):
    """The options of a sound given instead of an image (input.audio, gwarhol/audio.py), checked. start, duration (s): the part used (duration
    null: to the end); transpose (semitones, 0 to 3 octaves down): how far the sound is moved to enter the detectors' band, undone in the sounds written;
    attacks: most attacks (drums, consonants) kept per second of sound, 0: none;
    loudness: what of the sound's own loudness is given to the data, and to the control: none, overall (one level for all frequencies, in time) or
    partials (that of every partial and attack)."""
    i = c["input"]
    if set(i) - {"audio", *AUDIO}:
        raise ValueError(f"input.audio goes with {', '.join(AUDIO)} only, not {sorted(set(i) - {'audio', *AUDIO})}")
    i.update({k: v if v is None or k == "loudness" else float(v) for k, v in {**AUDIO, **i}.items() if k != "audio"})
    if i["loudness"] not in ("none", "overall", "partials"):
        raise ValueError(f"unknown input.loudness {i['loudness']}: none, overall or partials")
    if i["start"] < 0 or (i["duration"] is not None and i["duration"] <= 0):
        raise ValueError("input.start must be 0 or more, input.duration more than 0")
    if i["attacks"] is None or i["attacks"] < 0:
        raise ValueError("input.attacks must be 0 or more")
    if i["transpose"] not in (0, -12, -24, -36):
        raise ValueError("input.transpose must be 0, -12, -24 or -36: whole octaves down, the only ones undone without moving the attacks")
    if c["transform"]["frange"][1] > AUDIO_FMAX:
        raise ValueError(f"with input.audio the templates stop at {AUDIO_FMAX:g} Hz: lower transform.frange, and transpose the sound down")


def _video(c, needs):
    """The video block of a clip's config (GWarhol video), checked; other configs unchanged."""
    if needs == "video":
        c["video"] = {**VIDEO, **(c.get("video") or {})}
        if set(c["video"]) != set(VIDEO):
            raise ValueError(f"unknown video options: {sorted(set(c['video']) - set(VIDEO))}")
        only = c["video"].pop("only")
        c["video"] = {**{k: float(x) for k, x in c["video"].items()}, "only": only}
        if only is not None:
            if not isinstance(only, (list, tuple)) or len(only) != 2 or not 0 <= float(only[0]) < float(only[1]):
                raise ValueError("video.only must be [start, end], in seconds of the clip")
            if (c.get("rearrange") or {}).get("mode") != "modelled":
                raise ValueError("video.only needs modelled mode: in unmodelled mode a frame depends on the ones before it")
            c["video"]["only"] = [float(x) for x in only]
        if c["video"]["searches"] < 1 or c["video"]["searches"] % 1:
            raise ValueError("video.searches must be a whole number, 1 or more")
    return c


def load_config(path, command=None):
    """command: structure | modelled | unmodelled | video, refused if the config's mode is another's; None: whichever the mode asks for."""
    c = yaml.safe_load(open(path))
    if not isinstance(c, dict):
        raise ValueError("not a GWarhol config")
    r = c.setdefault("rearrange", {})
    r["mode"] = r.get("mode", command if command in ("modelled", "unmodelled") else "per_channel")
    if r["mode"] not in ("structures", "per_channel", "joint", "modelled", "unmodelled"):
        raise ValueError(f"unknown mode {r['mode']}: structures, unmodelled, modelled, per_channel or joint")
    if r["mode"] == "structures" and (r.get("structures") or {}).get("method", "chunk") != "chunk":
        raise ValueError("method series is now its own mode: rearrange.mode: unmodelled, its options under rearrange.unmodelled, "
                         "run by GWarhol unmodelled")
    needs = r["mode"] if r["mode"] in ("modelled", "unmodelled") else "structure"
    if "video" in (c.get("input") or {}):                             # a clip: a search per frame
        if needs not in ("unmodelled", "modelled"):
            raise ValueError("input.video needs rearrange.mode: unmodelled or modelled")
        needs = "video"
    if command not in (None, needs):
        raise ValueError(f"run GWarhol {needs}" + (" (input.video is a clip)" if needs == "video" else f": its mode is {r['mode']}"))
    if "audio" in (c.get("input") or {}) and needs != "modelled":
        raise ValueError("input.audio needs rearrange.mode: modelled")
    on = c.get("outputs") or {}
    if set(on) - set(OUTPUTS[needs]) or not all(isinstance(v, bool) for v in on.values()):
        raise ValueError(f"outputs takes true or false for: {', '.join(OUTPUTS[needs])}")
    c["outputs"] = {**dict.fromkeys(OUTPUTS[needs], True), **on}
    d, t = c["data"], c["transform"]
    c["rearrange"]["lambda"] = [float(x) for x in c["rearrange"].get("lambda", [0])]
    t["emax"], t["frange"] = float(t.get("emax", 25)), [float(x) for x in t["frange"]]
    t["equalise"] = bool(t.get("equalise", True))
    if r["mode"] == "joint" and 0 in r["lambda"]:
        raise ValueError("joint mode needs lambda > 0 (lambda = 0 is a full 3D assignment, too large at 128 x 128)")
    if r["mode"] == "structures":
        r["structures"] = {**STRUCTURES, **r.get("structures", {})}
        r["structures"].pop("method", None)                            # chunk, the only one left
    if r["mode"] == "unmodelled":                                      # the span is searched, not shown: any length
        r["unmodelled"] = {**UNMODELLED, **r.get("unmodelled", {})}
        if set(r["unmodelled"]) != set(UNMODELLED):
            raise ValueError(f"unknown unmodelled options: {sorted(set(r['unmodelled']) - set(UNMODELLED))}")
        if r["unmodelled"]["contours"] not in ("auto", "adaptive", "ml", "strokes", "silhouette"):
            raise ValueError(f"unknown contours {r['unmodelled']['contours']}: auto, adaptive, ml, strokes or silhouette")
        if r["unmodelled"]["ridge"] not in ("ml", "sato"):
            raise ValueError(f"unknown ridge {r['unmodelled']['ridge']}: ml or sato")
        if "mdc" in d:
            raise ValueError("unmodelled mode reads detector strain only (no data.mdc)")
        t["q"] = 0.0 if t.get("q", "auto") == "auto" else float(t["q"])  # 0: adapted to each piece
        if d["source"] == "event":
            d["event_gps"], d["window"] = float(d["event_gps"]), [float(x) for x in d["window"]]
        else:
            d["interval"] = [float(x) for x in d["interval"]]
        return _video(c, needs)
    n = t["pixels"]
    if r["mode"] == "modelled":
        if "audio" in (c.get("input") or {}):
            _audio(c)
        t["q"] = 0.0 if t.get("q", "auto") == "auto" else float(t["q"])     # 0: adapted to each piece
        # the span is searched, not shown: any length
        r["modelled"] = {**MODELLED, **r.get("modelled", {})}
        if set(r["modelled"]) != set(MODELLED):
            raise ValueError(f"unknown modelled options: {sorted(set(r['modelled']) - set(MODELLED))}")
        if r["modelled"]["contours"] not in ("auto", "ml", "strokes", "silhouette", "subject", "dynamic", "layers"):
            raise ValueError(f"unknown contours {r['modelled']['contours']}: auto, ml, strokes, silhouette, subject, dynamic or layers")
        if r["modelled"]["contours"] in ("dynamic", "layers") and needs != "video":
            raise ValueError(f"contours: {r['modelled']['contours']} works on the frames of a clip: it needs input.video")
        if r["modelled"]["contours"] == "layers" and c["input"].get("kind") != "photo":
            raise ValueError("contours: layers needs input.kind: photo")
        if "mdc" in d:
            raise ValueError("modelled mode reads detector strain only (no data.mdc)")
        if d["source"] == "event":
            d["event_gps"], d["window"] = float(d["event_gps"]), [float(x) for x in d["window"]]
        else:
            d["interval"] = [float(x) for x in d["interval"]]
        return _video(c, needs)
    if d["source"] == "event":
        d["event_gps"], d["window"] = float(d["event_gps"]), [float(x) for x in d["window"]]
        if abs(d["window"][1] - d["window"][0] - n * DT) > 1e-6:
            raise ValueError(f"window {d['window']} spans {d['window'][1] - d['window'][0]} s; with pixels: {n} it must span {n * DT} s")
        if "mdc" in d:                                                 # ET MDC window (data.mdc_strain)
            d["mdc"]["signals"] = [[str(c), float(tc), float(at), float(k)] for c, tc, at, k in d["mdc"].get("signals", [])]
    else:
        d["interval"] = [float(x) for x in d["interval"]]
        if d["interval"][1] - d["interval"][0] < n * DT:
            raise ValueError(f"interval {d['interval']} is shorter than one window ({n * DT} s)")
    return c
