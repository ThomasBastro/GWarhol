"""Strain of one detector over [gps0, gps1]: local rebundled frames first (files named ..._<gps start>-<gps end>_4096Hz_float64.h5,
datasets segments/<gps0>-<gps1>/strain), else a cached GWOSC download (CACHE, files <det>_<gps0>-<gps1>.hdf5), else the public GWOSC
download (gwpy TimeSeries.fetch_open_data, a few minutes), then cached. Returns the series and its source."""
import os
import glob
import math
import re
import h5py
import numpy as np
from gwpy.timeseries import TimeSeries

FRAMES = "/mnt/Storage/data/Frames/*_rebundled/"
FS = 4096               # Hz
CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "gwosc_cache")


def finite(ts, det, gps0, gps1):
    """Trust boundary: GWOSC stores missing or bad-quality data as NaN, which would silently give meaningless colours."""
    if not np.isfinite(ts.value).all():
        raise ValueError(f"{det}: non-finite strain in GPS {gps0}-{gps1} (no valid data there)")
    return ts


def strain(det, gps0, gps1):
    a, b = math.floor(gps0), math.ceil(gps1)
    for f in sorted(glob.glob(f"{FRAMES}{det}_*.h5")):
        f0, f1 = map(int, re.search(r"_(\d+)-(\d+)_4096Hz", f).group(1, 2))
        if f0 <= a and b <= f1:
            with h5py.File(f) as h:
                for k in h["segments"]:
                    g0, n = int(k.split("-")[0]), h["segments"][k]["strain"].shape[0]
                    if g0 <= a and (b - g0) * FS <= n:
                        x = h["segments"][k]["strain"][(a - g0) * FS:(b - g0) * FS]
                        return finite(TimeSeries(x, t0=a, sample_rate=FS), det, a, b), f"local {f.split('/')[-2]}/{f.split('/')[-1]}"
    for f in sorted(glob.glob(f"{CACHE}/{det}_*.hdf5")):
        f0, f1 = map(int, re.search(r"_(\d+)-(\d+)\.hdf5", f).group(1, 2))
        if f0 <= a and b <= f1:
            return finite(TimeSeries.read(f, path="strain").crop(a, b), det, a, b), "GWOSC (public, cached)"
    ts = TimeSeries.fetch_open_data(det, a, b, sample_rate=FS)
    os.makedirs(CACHE, exist_ok=True)
    ts.write(f"{CACHE}/{det}_{a}-{b}.hdf5", path="strain", overwrite=True)
    return finite(ts, det, a, b), "GWOSC (public)"
