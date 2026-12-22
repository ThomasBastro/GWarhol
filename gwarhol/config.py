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


def load_config(path):
    c = yaml.safe_load(open(path))
    d, t = c["data"], c["transform"]
    c["rearrange"]["lambda"] = [float(x) for x in c["rearrange"]["lambda"]]
    t["emax"], t["frange"] = float(t["emax"]), [float(x) for x in t["frange"]]
    t["equalise"] = bool(t.get("equalise", True))
    r = c["rearrange"]
    r["mode"] = r.get("mode", "per_channel")
    if r["mode"] == "joint" and 0 in r["lambda"]:
        raise ValueError("joint mode needs lambda > 0 (lambda = 0 is a full 3D assignment, too large at 128 x 128)")
    if r["mode"] == "structures":
        r["structures"] = {**STRUCTURES, **r.get("structures", {})}
    n = t["pixels"]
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
