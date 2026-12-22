<p align="center"><img src="docs/logo.png" width="100%" alt="GWarhol logo"></p>

# GWarhol

Pop-art pictures made of gravitational-wave data. GWarhol rebuilds an input image (a photo or a drawing) from the pixels of the
Q-transforms of up to three detectors, one per colour channel: **H1 → red, L1 → green, V1 → blue**. Every output pixel is a real
Q-transform pixel, each used exactly once. The signal and the glitches are not scattered: they are kept whole and bent along the
lines of the image.

<p align="center">
  <img src="examples/jhon_rod/output_deform/anim_lambda0.gif" width="45%" alt="jhon_rod, GW170817">
  <img src="examples/lying_figure_red/output_structures/anim_lambda0.gif" width="45%" alt="lying figure, GW170817">
</p>
<p align="center"><em>The 32 s around GW170817 (H1, L1, Virgo; public GWOSC data). The chirp and the L1 glitch fly whole into the
drawing; every other pixel is the detectors' noise.</em></p>

## How it works

1. **Q-transforms.** The strain of each detector around the event is whitened and Q-transformed (gwpy; Chatterji et al. 2004), on a
   log frequency axis, 128 × 128 pixels of 0.25 s. Each detector's colours are equalised (replaced by their rank), so every channel
   uses the full colour range.
2. **Structures.** The chirp is found by a search over the inspiral track f = A (t_c − t)^(−3/8); the glitches by a Sato ridge filter
   (scikit-image) with a hysteresis threshold.
3. **Placement.** The largest structures are bent along the image's curves: each pixel keeps its position along the structure's centre
   line and its distance to it, so the structure bends without breaking. The curves of a drawing are its outline; those of a photo come
   from two networks: the subject's outline from U²-Net salient-object segmentation (onnxruntime) and the inner lines from the DexiNed
   edge detector (kornia).
   The other structures move rigidly (rotation, translation, scale ≥ 1) to where they match the image best.
4. **Noise.** The remaining pixels are sorted into the free places by brightness, channel by channel (the exact optimum of the
   colour cost, as [obamify](https://github.com/Spu7Nix/obamify), Spu7Nix, MIT).
5. **Animation.** Noise and structures fly together from the Q-transform to the image, each structure whole, on a curved path.

## Examples

All around GW170817: the chirp in H1 and L1, the loud L1 glitch 1.1 s before the merger, Virgo mostly noise.

**jhon_rod** — a line drawing (`examples/jhon_rod/config_deform.yaml`, the reference config). The chirp is bent along the figure's
outline; the two pieces of the glitch move rigidly. Left: the target; middle: the Q-transform with the structures found; right: the
result.

![jhon_rod summary](examples/jhon_rod/output_deform/summary.png)

Each detector's share of the result (the colour it takes in the image):

![jhon_rod channels](examples/jhon_rod/output_deform/channels_lambda0.png)

**lying_figure_red** — a photo (`examples/lying_figure_red/config_structures.yaml`). U²-Net cuts out the silhouette; as it touches
the image's sides, its outline gives two curves: the chirp follows the top of the body, the glitch the bottom.

![lying_figure_red summary](examples/lying_figure_red/output_structures/summary.png)

For comparison, the plain obamify-style rearrangement (`mode: per_channel`, every pixel moved on its own):

<p align="center">
  <img src="examples/jhon_rod/output/anim_lambda0.gif" width="45%" alt="jhon_rod, per_channel">
  <img src="examples/lying_figure_red/output/anim_lambda0.001.gif" width="45%" alt="lying figure, per_channel">
</p>

## Run

```bash
pip install -r requirements.txt
python -m gwarhol examples/jhon_rod/config_deform.yaml   # writes to the config's output_dir
python -m gwarhol.checks                                  # self-checks (no pytest)
```

A structures-mode run takes 10-15 s once the data are local (the first download of Virgo data from GWOSC and of the two networks
takes a few minutes, then both are cached); `mode: per_channel` with `lambda = 0.001` about 1 min.

## The YAML

```yaml
name: jhon_rod
input:
  image: examples/jhon_rod/input.png
  kind: drawing                # photo (colours kept, centre-cropped) | drawing (strokes made bright, padded to a square)
  fill: black                  # colour given to transparent pixels: white | black
output_dir: examples/jhon_rod/output_deform
data:
  detectors: [H1, L1, V1]      # -> R, G, B; local frames if found, else public GWOSC data (cached in data/gwosc_cache)
  source: event                # event | interval
  event_gps: 1187008882.43     # GW170817
  window: [-28, 4]             # s around the event (128 pixels of 0.25 s)
  # interval: [gps0, gps1]     # source: interval -> best 32 s window in the interval
transform:
  q: 64                        # Q-transform quality factor (64-128 follows a long chirp; 8 loses it)
  frange: [35, 512]            # Hz, log axis
  pixels: 128
  emax: 25                     # energy scale: colour = sqrt(clip(E / emax, 0, 1)) before equalisation
  equalise: true               # colours replaced by their rank per detector (full range, no colour cast)
rearrange:
  mode: structures             # structures (in use) | per_channel | joint (each pixel moves as an (H1, L1, V1) triple)
  lambda: [0]                  # displacement penalty; structures mode: 0 (noise sorted); per_channel: one output per value
  structures:                  # structures mode only; defaults shown
    deform: 2                  # the largest structures bent along the image's curves; the others rigid
    contours: auto             # where the curves come from: auto (ml for photos, iso for drawings) | ml | iso
    chirp_z: 6.0               # significance of the chirp track needed to keep it
    ridge_low: 3.0             # glitches: Sato ridge filter, hysteresis thresholds in MAD above its median
    ridge_high: 6.0
    min_pixels: 50             # smallest glitch
    angle_step: 15             # deg, rotations tried for rigid structures
    scales: [1.0, 1.25, 1.5]   # scales tried (>= 1: a permutation cannot shrink a structure)
    lambda_object: 0.1         # stiff displacement penalty of structure pixels
    object_radius: 2           # px, how far a structure pixel may land from its place in the moved block
```

## Outputs

Per `lambda`: `output_*.png`, `anim_*.gif`, `perms_*.npz` (the permutations, `perm[q] = p` per channel) and `channels_*.png` (the
input, then each detector's channel in the colour it takes); plus `source.png`, `target.png`, `summary.png` (target, Q-transform with
time and frequency axes and the structures outlined, results) and `run.json` (config, data source of every detector, window GPS,
structures found and where they went, fidelity r, pixel moves).

## Notes

- Strain comes from local HDF5 frames (`FRAMES` in `gwarhol/data.py`) when present, otherwise from [GWOSC](https://gwosc.org)
  (public data), cached on the first download.
- `lambda > 0` restricts moves to a radius and is solved as a sparse assignment (scipy `min_weight_full_bipartite_matching`) on the
  128 cheapest candidates per pixel: about 1 min per channel at `lambda = 0.001` (5× faster than all candidates, cost 3e-5 above the
  optimum). In structures mode `lambda > 0` is not usable yet (over 20 min per channel: a structure that travels far forces long
  chains of noise moves).
- The ML contours download two pretrained networks on first use (DexiNed ~135 MB; U²-Net ~176 MB, checksum verified, kept in
  `data/models`); DexiNed runs on the GPU if there is one. `contours: ml` also works on drawings
  (`examples/jhon_rod/config_deform_ml.yaml`: U²-Net fills the figure, the chirp follows its outline).
