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

## Modelled mode

`mode: modelled` turns the problem round: the pixels are not moved to the image, the image is **searched for in the data**, as a CBC
signal is. The result does not match the image exactly; it is the detectors' best match to it, on real noise.

<p align="center"><img src="examples/jhon_rod/output_modelled/reconstruction.gif" width="62%" alt="jhon_rod, trigger by trigger">
  <img src="examples/jhon_rod/output_modelled/growth.gif" width="32%" alt="jhon_rod, with more and more data"></p>
<p align="center"><em>One hour of data around GW170817. Left: the best trigger of each template and the image they build. Right: the same
search on more and more data.</em></p>

![jhon_rod modelled summary](examples/jhon_rod/output_modelled/summary.png)

1. **Contours.** The background is dropped (U²-Net) and the image reduced to its lines, strongest first, traced on the full
   resolution edge map (DexiNed) so that eyes, nose and mouth survive; for a drawing, the middle of its strokes. The lines are cut
   into short overlapping pieces.
2. **Templates.** With `dt` seconds per column and a log frequency axis, a piece is a track f(t). It becomes a waveform as a chain of
   wave packets whose phase advances by 2π f dt, so any shape works (flat, vertical, closed), and is coloured by the detector's noise
   spectrum. The templates are short on purpose: a short one gathers its SNR in one loud moment, which can be seen. For the same reason
   the wave packets (and the Q of the spectrogram the piece is shown in) are drawn out along the piece, `q: auto`: at one fixed Q a flat
   piece is spread over dozens of time-frequency tiles and disappears.
3. **Approximant and bank.** `GWarhol` is a PyCBC approximant with parameters (contour, position `lam` along it, frequency shift,
   time stretch): a cubic spline in `lam` that goes exactly through the pieces.
4. **Search.** `pycbc_inspiral` runs on each detector alone. Triggers are ranked by the SNR corrected for the varying noise level and
   reweighted by the chi-squared; the `followup` best ones of each piece are compared with the template's own spectrogram, and
   the most alike is kept, whatever its detector.
5. **Image.** A mosaic of the spectrograms at these triggers, each on its own colour scale and weighing most near its own piece, in
   the colour of its detector. No contour is drawn and nothing is masked: `control.png`, the same recipe at random times, shows no
   line (only the grain of the noise changes from place to place, as the Q does). (The pieces are still chosen among thousands of triggers: this finds shapes in noise and glitches, not signals.)

```bash
python -m gwarhol examples/jhon_rod/config_modelled.yaml
```

```yaml
data:
  detectors: [H1, L1, V1]
  source: event                # event (event_gps + window) | interval ([gps0, gps1]): the data searched, from GWOSC
  event_gps: 1187008882.43
  window: [-1800, 1800]        # any length; stretches without data are skipped
transform:
  q: auto                      # adapted to each piece | a number
  frange: [35, 300]            # Hz; a lower maximum means fewer tiles per piece: clearer, thicker lines (above 500 the top fades)
  pixels: 128                  # 192 (with dt and the lengths in pixels scaled) keeps small features apart
rearrange:
  mode: modelled
  modelled:                    # defaults shown
    dt: 0.03125                # s per pixel (the image spans pixels x dt)
    piece_px: 8                # px, length of a contour piece
    max_duration: 1.0          # s, longer templates are refused
    contours: auto             # auto (ml for photos, strokes for drawings) | ml | strokes
    max_curves: 60             # lines kept
    min_curve: 5               # px, shortest line kept
    edge_level: 0.5            # ml: edge probability of a line (lower: more detail)
    separation: 2.0            # ml: px, least distance between two lines
    subject_only: true         # ml: lines outside the main subject dropped
    lam_step: 0.5              # bank: spacing along a contour, in pieces
    shifts_px: [0]             # bank: frequency shifts, in pixels, e.g. [-1, 0, 1]
    stretches: [1.0]           # bank: time stretches, e.g. [0.9, 1, 1.1]
    snr_threshold: 4.5
    chisq_bins: 4
    tile_stretch: 3.0          # q: auto: most the tiles are drawn out along a piece
    followup: 50               # triggers per piece compared with the template (1: best reweighted SNR alone)
    blend_px: 2.5              # width of the mosaic's seams
    gamma: 1.5                 # > 1 darkens the noise
    growth_steps: 6            # images of growth.gif, each from twice the data of the one before (1: none)
```

`input.crop: [left, top, right, bottom]` (fractions, optional) uses a part of the image: let a face fill it.

| Output | What it shows |
|---|---|
| `output.png`, `output_all.png`, `channels.png` | the image: detectors in colour, summed, one by one |
| `control.png`, `summary.png` | the same recipe at random times; everything side by side |
| `reconstruction.gif` | the image built trigger by trigger |
| `growth.gif` | the search repeated on the middle 2 min, 4 min, ... of the data (`growth_steps`) |
| `quality.png` | every piece coloured by the likeness of the data to its template |
| `templates.png`, `bank.png` | six templates from the contour to the data; all of them |
| `match.png` | match between templates: gaps and redundancy of the bank |
| `timeline.png` | when the triggers are, and which moments draw several pieces |
| `fits.png` | whitened data, fitted template, residual |
| `chisq.png` | SNR against chi-squared, all triggers and those kept |
| `qq.png` | SNR of the triggers against what Gaussian noise gives |
| `templates.wav`, `data.wav` | the pieces heard along the contours: templates, then the data at their triggers (headphones) |
| `run.json`, `search/` | every trigger (detector, GPS time, SNR, chi-squared, template); bank, triggers and logs (not in the repo) |

<p align="center"><img src="examples/jhon_rod/output_modelled/quality.png" width="48%" alt="quality"> <img src="examples/jhon_rod/output_modelled/timeline.png" width="48%" alt="timeline"></p>
<p align="center"><img src="examples/jhon_rod/output_modelled/chisq.png" width="48%" alt="SNR and chi-squared"> <img src="examples/jhon_rod/output_modelled/qq.png" width="48%" alt="QQ plot"></p>

The follow-up can keep a loud glitch with a poor chi-squared if its spectrogram looks like the template: `chisq.png` shows which.

One hour of three detectors takes about 1 min for jhon_rod (141 templates), 2 to 3 min for a photo, once the strain is cached.

## Run

```bash
pip install -r requirements.txt
python -m gwarhol examples/jhon_rod/config_deform.yaml   # writes to the config's output_dir
python -m gwarhol.checks                                  # self-checks (no pytest)
```

### Run time

Wall-clock times for one 128 x 128 image (one GPU for DexiNed, 3 CPU processes for the three channels). There is nothing to compile:
`pip install` is the only setup.

| Run | Time |
|---|---|
| `mode: structures`, `lambda: [0]` (in use), drawing | 10 s |
| `mode: structures`, `lambda: [0]`, photo (U²-Net + DexiNed contours) | 13-14 s |
| `mode: per_channel`, `lambda: [0]` | 7 s |
| `mode: per_channel`, `lambda: [0.001]` | about 1 min |
| `mode: structures`, `lambda > 0` | over 20 min per channel (not usable) |
| First run only: Virgo data from GWOSC, U²-Net (176 MB) and DexiNed weights | a few minutes, then cached |
| `python -m gwarhol.checks` (all checks) | about 2 min |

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
    chirps: 1                  # most CBC tracks searched, loudest first (4 in examples/et_mdc)
    ridge_low: 3.0             # glitches: Sato ridge filter, hysteresis thresholds in MAD above its median
    ridge_high: 6.0
    min_pixels: 50             # smallest glitch
    angle_step: 15             # deg, rotations tried for rigid structures
    scales: [1.0, 1.25, 1.5]   # scales tried (>= 1: a permutation cannot shrink a structure)
    lambda_object: 0.1         # stiff displacement penalty of structure pixels
    object_radius: 2           # px, how far a structure pixel may land from its place in the moved block
```

### Einstein Telescope mock data

`examples/et_mdc/config.yaml` rebuilds jhon_rod from the ET triangle (ET1 -> R, ET2 -> G, ET3 -> B) of an ET mock data
challenge (one simulated day made with gwmock, each component in its own files; not in the repo). A `data.mdc` block replaces the
detector frames: the noise and glitches are taken as they are around `event_gps`, and each listed signal is cut from its component
around its merger in the MDC and moved to a new merger time, with an amplitude factor:

```yaml
data:
  detectors: [ET1, ET2, ET3]
  event_gps: 1000043658.99     # 10 s after a Koi Fish glitch in ET2
  window: [-28, 4]
  mdc:
    dir: ~/MDC_ET/mdc2
    signals:                   # [component, merger GPS in the MDC, new merger time (s from event_gps), amplitude factor]
      - [BNS, 1000016930.3, -17, 1]
      - [BBH, 1000077173.2, -23, 1]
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
