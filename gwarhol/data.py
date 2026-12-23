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


def span(d):
    """GPS start and end of the data of the config's data block."""
    return (d["event_gps"] + d["window"][0], d["event_gps"] + d["window"][1]) if d["source"] == "event" else tuple(d["interval"])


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


def valid_segments(det, gps0, gps1):
    """Stretches [a, b] of [gps0, gps1] where the detector has public data (GWOSC timeline <det>_DATA)."""
    from gwosc.timeline import get_segments
    a, b = math.floor(gps0), math.ceil(gps1)
    for f in glob.glob(f"{CACHE}/{det}_*.hdf5"):                       # cached strain was checked finite: no query needed
        f0, f1 = map(int, re.search(r"_(\d+)-(\d+)\.hdf5", f).group(1, 2))
        if f0 <= a and b <= f1:
            return [(a, b)]
    return [(max(a, s), min(b, e)) for s, e in get_segments(f"{det}_DATA", a, b)]


# Einstein Telescope mock data challenge (gwmock, ~/SCOPE/pipelines/cbc/generate_mdc2.py): one day of the Sardinian triangle,
# each component in its own files <dir>/<COMPONENT>/E-<ifo>_SARD_STRAIN_<COMPONENT>-<gps>-4096.hdf5, dataset <ifo>_SARD:STRAIN.
MDC_T0, MDC_FILE = 1000000000, 4096     # GPS start of the day, s per file


def mdc_read(root, comp, ifo, a, b):
    """Component strain of one interferometer (ET1, ET2, ET3) over the whole seconds [a, b), across file boundaries."""
    root, out, t = os.path.expanduser(root), [], a
    while t < b:
        f0 = MDC_T0 + (t - MDC_T0) // MDC_FILE * MDC_FILE
        e = min(b, f0 + MDC_FILE)
        with h5py.File(f"{root}/{comp}/E-{ifo}_SARD_STRAIN_{comp}-{f0}-{MDC_FILE}.hdf5") as h:
            out.append(h[f"{ifo}_SARD:STRAIN"][(t - f0) * FS:(e - f0) * FS])
        t = e
    return np.concatenate(out)


def mdc_strain(ifo, gps0, gps1, mdc, event_gps):
    """A composed MDC window: NOISE + GLITCH as they are over [gps0, gps1], plus each signal [component, merger GPS in the MDC,
    new merger time in s from event_gps, amplitude factor] cut from its component's strain around its MDC merger and moved in time
    (real waveforms and detector responses; only the merger times change)."""
    a, b = math.floor(gps0), math.ceil(gps1)
    x = mdc_read(mdc["dir"], "NOISE", ifo, a, b) + mdc_read(mdc["dir"], "GLITCH", ifo, a, b)
    for comp, tc, at, k in mdc["signals"]:
        shift = round((event_gps + at - tc) * FS)                          # samples the signal moves by
        s0 = a * FS - shift                                                # first sample to take from the component
        y = mdc_read(mdc["dir"], comp, ifo, s0 // FS, -(-(s0 + (b - a) * FS) // FS))
        x = x + k * y[s0 % FS:s0 % FS + (b - a) * FS]
    names = ", ".join(f"{c} {tc} at {at:+g} s x{k:g}" for c, tc, at, k in mdc["signals"])
    return finite(TimeSeries(x, t0=a, sample_rate=FS), ifo, a, b), f"ET MDC {mdc['dir']}: NOISE + GLITCH" + (f" + {names}" if names else "")
