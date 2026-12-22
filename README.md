# GWarhol

Pop-art portraits made of gravitational-wave data. GWarhol rebuilds an input image (a photo or a drawing) from the pixels of the
Q-transforms of up to three detectors, one per colour channel: **H1 → red, L1 → green, V1 → blue**. Every pixel of the output is a real
Q-transform pixel, each used exactly once, moved only a little, so the event (a chirp, a glitch) stays visible inside the picture.
An animation shows the pixels flying from the Q-transform to the image and back.

The rearrangement follows [obamify](https://github.com/Spu7Nix/obamify) (Spu7Nix, MIT): moving source pixel `s` from position `p` to
target pixel `t` at `q` costs `(s - t)^2 + (lambda |p - q|^2)^2`, solved exactly as a sparse assignment problem (scipy
`min_weight_full_bipartite_matching`) with moves restricted to a radius. Small `lambda`: the image comes out clearly; larger `lambda`:
the Q-transform stays readable.

## Run

```bash
pip install -r requirements.txt
python -m gwarhol examples/jhon_rod/config.yaml       # one folder per example: input, config.yaml, output/
python -m gwarhol.checks                              # self-checks (no pytest)
```

A run (128 x 128, three detectors, one `lambda`) takes about 3-4 minutes, almost all of it in the assignment (three channels in
parallel); every extra `lambda` adds 2-3 minutes; `lambda: [0]` (pure sort, as obamify) is instant.

## Examples

Both around GW170817 (public GWOSC data; H1 and L1 show the chirp, L1 the famous glitch 1.1 s before the merger, Virgo mostly noise).

**jhon_rod**: a white line drawing on a transparent background (`kind: drawing`, `fill: black`), Q = 64, `lambda = 0`.

![jhon_rod summary](examples/jhon_rod/output/summary.png)
![jhon_rod channels](examples/jhon_rod/output/channels_lambda0.png)

**lying_figure_red**: a red silhouette on white (`kind: photo`), Q = 64, `lambda = 0.001`. The white background (85 % of the image)
cannot be made from mostly dark Q-transform noise, so the pixels barely move: the silhouette comes out dark, not red.

![lying_figure_red summary](examples/lying_figure_red/output/summary.png)
![lying_figure_red channels](examples/lying_figure_red/output/channels_lambda0.001.png)

Animations: `examples/*/output/anim_*.gif`.

## The YAML

```yaml
name: gw170817_portrait
input:
  image: images/my_photo.png
  kind: photo                  # photo (colours kept, centre-cropped) | drawing (strokes made bright, padded to a square)
  fill: white                  # colour given to transparent pixels: white | black
output_dir: results/gw170817_portrait
data:
  detectors: [H1, L1, V1]      # -> R, G, B; local frames if found, else public GWOSC data
  source: event                # event | interval
  event_gps: 1187008882.43     # GW170817
  window: [-28, 4]             # s around the event (128 pixels of 0.25 s)
  # interval: [gps0, gps1]     # source: interval -> best 32 s window in the interval
transform:
  q: 64                        # Q-transform quality factor
  frange: [35, 512]            # Hz, log axis
  pixels: 128
  emax: 25                     # colour = sqrt(clip(E / emax, 0, 1)), E the normalised energy
rearrange:
  mode: per_channel            # per_channel (R, G, B rebuilt separately) | joint (each pixel moves as an (H1, L1, V1) triple)
  lambda: [0.001, 0.0005, 0.0002]   # one output per value; 0 = pure sort (per_channel only, ties broken at random)
```

Outputs per `lambda`: `output_*.png`, `anim_*.gif`, `perms_*.npz` (the permutations) and `channels_*.png` (the input, then every
detector's output channel in its official colour, gwpy `GW_OBSERVATORY_COLORS`); plus `source.png`, `target.png`, `summary.png` and
`run.json` (config, data source of every detector, window GPS, fidelity, pixel moves).

## Notes

- Strain is read from local HDF5 frames (`gwarhol/data.py`, path `FRAMES`) when present, otherwise downloaded from
  [GWOSC](https://gwosc.org) (public data). Q-transforms by gwpy (Chatterji et al. 2004).
- Solve time grows with the radius: a few minutes per channel at `lambda` ≈ 0.0005 for 128 × 128 pixels.
