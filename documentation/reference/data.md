# Data and networks

## Strain

The strain of each detector is looked for in this order:

1. **Local HDF5 frames**, at the path `FRAMES` in `gwarhol/data.py`. Without them, this step is skipped.
2. **The cache**, `data/gwosc_cache`.
3. **[GWOSC](https://gwosc.org)**, the public data, then cached. The first download takes a few minutes.

It is read at 4096 Hz, with a margin on each side for the whitening: 256 s in structures mode, 64 s with the method `series` and in modelled mode. `run.json` says where
each detector's data came from.

Missing data are stored by GWOSC as NaN. In structures mode the run stops with an error if there are any in the window or its margin. With the
method `series` and in modelled mode, the stretches without data are skipped.

## Networks

The lines of photos come from two pretrained networks, downloaded on first use:

| Network | Used for | Size | Runs on |
|---|---|---|---|
| [U²-Net](https://github.com/xuebinqin/U-2-Net) (Qin et al. 2020) | the subject's outline | about 176 MB | CPU |
| [DexiNed](https://github.com/xavysp/DexiNed) (Soria et al. 2020) | the inner lines | about 135 MB | CUDA GPU if there is one, else CPU |

The U²-Net weights are kept in `data/models`, and their checksum is verified. Drawings need no network, unless you ask for `contours: ml`.

## Einstein Telescope mock data

In structures mode, with the method `chunk`, a `data.mdc` block replaces the detectors' strain with an ET mock data challenge, with each component (noise, glitches,
BNS, BBH) in its own files.

```yaml
data:
  detectors: [ET1, ET2, ET3]
  source: event
  event_gps: 1000043658.99     # 10 s after a Koi Fish glitch in ET2
  window: [-28, 4]
  mdc:
    dir: ~/MDC_ET/mdc2
    signals:
      - [BNS, 1000016930.3, -17, 1]
      - [BBH, 1000077173.2, -23, 1]
```

The noise and the glitches are taken as they are around `event_gps`. Each signal is
`[component, merger GPS in the mock data, new merger time in s from event_gps, amplitude factor]`: it is cut from its component around its
merger and moved to the new time. Use `structures.chirps` to search for more than one.

These files are not in the repository.
