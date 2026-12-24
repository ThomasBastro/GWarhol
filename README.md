<p align="center"><img src="docs/logo.png" width="100%" alt="GWarhol logo"></p>

# GWarhol

Pop-art pictures made of gravitational-wave data. GWarhol rebuilds an input image (a photo or a drawing) from the Q-transforms of up
to three detectors, one per colour channel: **H1 → red, L1 → green, V1 → blue**. It does so in two ways:

| | [Structures, series](#method-series-a-whole-span-piece-by-piece) | [Modelled mode](#modelled-mode) | [Structures, chunk](#method-chunk-one-window-every-pixel-moved) |
|---|---|---|---|
| Idea | the image is **searched for** in the data, without a signal model | the image is **searched for** in the data, as a CBC signal is | the pixels of the Q-transforms are **moved** to form the image |
| Method | unmodelled: the image's lines matched to the ridges (Sato filter) of the spectrograms | matched filter: the image's lines are the templates of a `pycbc_inspiral` search | chirp and glitches found, kept whole and bent along the image's lines, noise sorted around them |
| Data | any length, one hour in the examples | any length, one hour in the examples | 32 s around an event |
| Result | the data's best match to the image, on real noise | the same, with a matched filter | close to the image, every pixel used exactly once |

<p align="center">
  <img src="examples/jhon_rod/output_series/reconstruction.gif" width="48%" alt="jhon_rod, structures mode, series">
  <img src="examples/jhon_rod/output_modelled/reconstruction.gif" width="48%" alt="jhon_rod, modelled mode">
</p>
<p align="center"><em>The same drawing in one hour of data around GW170817 (public GWOSC data). Left: structures mode, method series
(no signal model). Right: modelled mode (matched filter).</em></p>

**Documentation:** <https://thomasbastro.github.io/GWarhol/>, made from `documentation/`; to read it as a site, `pip install -e ".[docs]"` then `zensical serve`.

**Contents:** [Quick start](#quick-start) · [Structures mode](#structures-mode) ([series](#method-series-a-whole-span-piece-by-piece), [chunk](#method-chunk-one-window-every-pixel-moved)) · [Modelled mode](#modelled-mode) ·
[Data and networks](#data-and-networks)

## Quick start

```bash
pip install -e .
```

This installs the `GWarhol` command, with one subcommand per mode:

```bash
GWarhol structure examples/jhon_rod/config_deform.yaml
```

```bash
GWarhol modelled examples/jhon_rod/config_modelled.yaml
```

`GWarhol --help` and `GWarhol modelled --help` list the options; `python -m gwarhol` is the same command. Run it from the
root of the repository: the image paths of the examples are relative to it.

There is nothing to compile. Each run is described by one YAML file and writes to its `output_dir`. The first run also downloads the
strain and, for a photo, the networks' weights (a few minutes, then cached). `python -m gwarhol.checks` runs the self-checks (about
2 min).

### Settings common to both modes

```yaml
name: jhon_rod
input:
  image: examples/jhon_rod/input.png
  kind: drawing                # photo (colours kept, centre-cropped) | drawing (strokes made bright, padded to a square)
  fill: black                  # colour given to transparent pixels: white | black
  # crop: [0.2, 0, 0.8, 0.9]   # optional, modelled mode: part of the image used [left, top, right, bottom], as fractions
output_dir: examples/jhon_rod/output_deform
data:
  detectors: [H1, L1, V1]      # -> R, G, B
  source: event                # event (event_gps + window) | interval ([gps0, gps1])
  event_gps: 1187008882.43     # GW170817
  window: [-28, 4]             # s around the event
transform: ...                 # the Q-transform: see each mode
rearrange:
  mode: structures             # GWarhol structure: structures | per_channel | joint; GWarhol modelled: modelled
outputs:                       # optional: files not to write (all are written by default)
  animation: false
```

### Choosing the outputs

Every output is written by default. Switch some off in the YAML, with `outputs: {name: false}` as above, or for one run, with `--skip`
(repeat it for several; it adds to the YAML's):

```bash
GWarhol modelled examples/jhon_rod/config_modelled.yaml --skip growth --skip sound
```

The names are in the Outputs table of each mode ([structures, series](#method-series-a-whole-span-piece-by-piece), [structures, chunk](#outputs), [modelled](#outputs-1)) and in `--help`; an unknown name is
refused. `run.json` is always written. Files left in `output_dir` by an earlier run are not deleted.

## Structures mode

`mode: structures`, with two methods chosen by `structures.method`:

- `series`: a whole span of data (one hour in the examples) is searched for the image's lines, piece by piece, without a signal
  model. It is the unmodelled counterpart of [modelled mode](#modelled-mode).
- `chunk` (default): one window of 32 s is rebuilt, every pixel moved once.

### Method series: a whole span, piece by piece


`structures.method: series` (default `chunk`, [below](#method-chunk-one-window-every-pixel-moved)) searches a whole span of data instead of rebuilding one window, with
no signal model: the image's contours (U²-Net + DexiNed for photos, the skeleton of the strokes for drawings) are cut into 8 px pieces
as in modelled mode; the spectrogram of each detector's span (Q = 8) goes through the Sato ridge filter, and each piece takes the
place where the ridges follow its track best (time free, no rotation), the most alike of its best candidates; a stretch of data serves
one piece only. The image is the mosaic of the spectrograms at these triggers, as in modelled mode, and the same recipe at random
times (`control.png`) gives no figure. Example `examples/jhon_rod/config_series.yaml` (one hour around GW170817, H1 L1 V1, about 40 s):

```yaml
transform:
  q: auto                      # tiles of the shown spectrograms adapted to each piece | a number
  frange: [35, 300]
  pixels: 128
rearrange:
  mode: structures
  structures:
    method: series             # chunk | series
  series:                      # defaults shown (gwarhol/config.py SERIES)
    dt: 0.03125                # s per pixel: the image spans 4 s
    piece_px: 8
    shifts_px: [0]             # frequency shifts tried for a piece
    followup: 50               # best candidates per piece compared in the spectrogram
    blend_px: 2.5
    gamma: 1.5
    growth_steps: 6
```

Outputs: `output`, `output_all`, `control`, `target`, `channels`, `summary`, `reconstruction` (gif: each trigger's spectrogram, the
piece boxed, and the mosaic growing), `growth` (gif: the same search on more and more data), `pieces` (every piece: the data taken
for it, framed in its detector's colour, and its track coloured by frequency); `run.json` lists every trigger (detector, GPS, ridge z,
likeness).

#### Series against modelled

The same images and the same hour around GW170817 (H1, L1, V1), with the same contour pieces: only the search differs (Sato ridges
against PyCBC matched filter). Likeness is the mean correlation of the data with each piece's track; score is the correlation of the
image with the contours. Random times is the same recipe at random times (the noise level).

| Example | Method | Pieces (H1, L1, V1) | Likeness (random times) | Score (random times) | Run time |
|---|---|---|---|---|---|
| jhon_rod | series | 71 (12, 4, 55) | 0.72 (-0.02) | 0.674 (-0.011) | 35 s |
| jhon_rod | modelled | 71 (13, 21, 37) | 0.75 (0.01) | 0.728 (0.035) | 40 s |
| lying_figure_red | series | 68 (1, 1, 66) | 0.35 (0.01) | 0.403 (0.063) | 37 s |
| lying_figure_red | modelled | 68 (21, 16, 31) | 0.73 (-0.09) | 0.634 (-0.027) | 41 s |

<p align="center">
  <img src="examples/jhon_rod/output_series/output_all.png" width="24%" alt="jhon_rod, series">
  <img src="examples/jhon_rod/output_modelled/output_all.png" width="24%" alt="jhon_rod, modelled">
  <img src="examples/lying_figure_red/output_series/output_all.png" width="24%" alt="lying figure, series">
  <img src="examples/lying_figure_red/output_modelled/output_all.png" width="24%" alt="lying figure, modelled">
</p>
<p align="center"><em>All detectors summed. From left: jhon_rod series, jhon_rod modelled, lying figure series, lying figure modelled.</em></p>

On the drawing the two searches are close. On the lying figure the series method is much weaker: its pieces are long, almost
horizontal lines, and V1's spectrogram is full of such ridges (its spectral lines are not masked), so V1 takes 66 of the 68 pieces
and the result is mostly lines at constant frequency. The matched filter whitens the data first and does not have this bias.

![jhon_rod series summary](examples/jhon_rod/output_series/summary.png)
![jhon_rod series pieces](examples/jhon_rod/output_series/pieces.png)

### Method chunk: one window, every pixel moved

`structures.method: chunk`, the default. Every output pixel is a real Q-transform pixel, each used exactly once. The signal and the glitches are not
scattered: they are kept whole and bent along the lines of the image.

<p align="center">
  <img src="examples/jhon_rod/output_deform/anim_lambda0.gif" width="45%" alt="jhon_rod, GW170817">
  <img src="examples/lying_figure_red/output_structures/anim_lambda0.gif" width="45%" alt="lying figure, GW170817">
</p>
<p align="center"><em>The 32 s around GW170817 (H1, L1, Virgo; public GWOSC data). The chirp and the L1 glitch fly whole into the
drawing; every other pixel is the detectors' noise.</em></p>

#### How it works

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

#### Examples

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

##### Without structures

Two simpler modes are kept for comparison: `per_channel`, the plain obamify-style rearrangement (every pixel moved on its own, below),
and `joint` (each pixel moves as an (H1, L1, V1) triple).

<p align="center">
  <img src="examples/jhon_rod/output/anim_lambda0.gif" width="45%" alt="jhon_rod, per_channel">
  <img src="examples/lying_figure_red/output/anim_lambda0.001.gif" width="45%" alt="lying figure, per_channel">
</p>

#### Options

`window` must span `pixels` × 0.25 s (32 s for 128 pixels); with `source: interval`, the best 32 s window of the interval is used.

```yaml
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

`lambda > 0` limits how far the pixels move. It is solved as a sparse assignment (scipy `min_weight_full_bipartite_matching`) on the
128 cheapest candidates per pixel: 5× faster than all candidates, cost 3e-5 above the optimum. It is meant for `per_channel` and
`joint`; in structures mode it is not usable yet (a structure that travels far forces long chains of noise moves).

`contours: ml` also works on drawings (`examples/jhon_rod/config_deform_ml.yaml`: U²-Net fills the figure, the chirp follows its
outline).

#### Outputs

| Name | File | What it shows |
|---|---|---|
| `output` | `output_*.png` | the image |
| `animation` | `anim_*.gif` | the pixels flying from the Q-transform to the image |
| `permutations` | `perms_*.npz` | the permutations, `perm[q] = p` per channel |
| `channels` | `channels_*.png` | the input, then each detector's channel in the colour it takes |
| `source`, `target` | `source.png`, `target.png` | the Q-transform; the input image as used |
| `summary` | `summary.png` | target, Q-transform with its axes and the structures outlined, results |
| always | `run.json` | config, data source of every detector, window GPS, structures found and where they went, fidelity r, pixel moves |

The first four are written once per `lambda` (the `*`).

#### Run time

One 128 × 128 image, one GPU for DexiNed, 3 CPU processes for the three channels:

| Run | Time |
|---|---|
| `mode: structures`, `lambda: [0]` (in use), drawing | 10 s |
| `mode: structures`, `lambda: [0]`, photo (U²-Net + DexiNed contours) | 13-14 s |
| `mode: per_channel`, `lambda: [0]` | 7 s |
| `mode: per_channel`, `lambda: [0.001]` | about 1 min |
| `mode: structures`, `lambda > 0` | over 20 min per channel (not usable) |

#### Einstein Telescope mock data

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

## Modelled mode

`mode: modelled`. The pixels are not moved to the image: the image is searched for in the data. The result does not match the image
exactly; it is the detectors' best match to it, on real noise. Reference config: `examples/jhon_rod/config_modelled.yaml`.

<p align="center"><img src="examples/jhon_rod/output_modelled/reconstruction.gif" width="62%" alt="jhon_rod, trigger by trigger">
  <img src="examples/jhon_rod/output_modelled/growth.gif" width="32%" alt="jhon_rod, with more and more data"></p>
<p align="center"><em>One hour of data around GW170817. Left: the best trigger of each template and the image they build. Right: the same
search on more and more data.</em></p>

![jhon_rod modelled summary](examples/jhon_rod/output_modelled/summary.png)

### How it works

1. **Contours.** The background is dropped (U²-Net) and the image reduced to its lines, strongest first, traced on the full
   resolution edge map (DexiNed) so that eyes, nose and mouth survive; for a drawing, the middle of its strokes; for a black
   and white image, the borders between dark and light (`contours: silhouette`, see below). The lines are cut into short
   overlapping pieces.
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
   line, only the grain of the noise changing from place to place, as the Q does. The pieces are still chosen among thousands of
   triggers: this finds shapes in noise and glitches, not signals.

### Options

`window` (or `interval`) is the data searched, of any length; stretches without data are skipped. `input.crop` helps with portraits: let
the face fill the image.

```yaml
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
    contours: auto             # auto (ml for photos, strokes for drawings) | ml | strokes | silhouette
    max_curves: 60             # lines kept
    min_curve: 5               # px, shortest line kept
    edge_level: 0.5            # ml: edge probability of a line (lower: more detail)
    separation: 2.0            # ml, silhouette: px, least distance between two lines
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

`contours` sets which lines of the image are searched for:

| Value | Lines | For |
|---|---|---|
| `ml` | DexiNed edges, on the U²-Net subject | photos (`auto` with `kind: photo`) |
| `strokes` | the middle of the bright strokes | line drawings (`auto` with `kind: drawing`) |
| `silhouette` | the borders between dark and light | filled shapes in black and white: silhouettes, logos, shadow plays |

`silhouette` is never chosen by `auto`. It works for dark on light and light on dark, and needs no network. The lines are traced at the
middle of the image's grey range, before the padding to a square: neither the bands added by `kind: drawing` nor the sides of the image
become lines, and a shape cut by a side gives an open line. A uniform image has no line, and the run stops with an error.

```yaml
input:
  image: silhouette.png
  kind: drawing                # padded to a square (photo: cropped)
rearrange:
  mode: modelled
  modelled:
    contours: silhouette
```

### Dry runs

Two ways to stop early and check the settings before the search. Neither reads any strain; both take seconds:

```bash
GWarhol modelled examples/jhon_rod/config_modelled.yaml --dry-run contours
```

```bash
GWarhol modelled examples/jhon_rod/config_modelled.yaml --dry-run templates
```

| Stops | Written in `output_dir/dry_run/` |
|---|---|
| `contours`: once the lines are extracted | `contours.png`: the image as cropped; for a photo, the edge map and the subject's outline; the lines kept, numbered from the strongest |
| `templates`: just before `pycbc_inspiral` | also `ideal.png`, all the templates together without noise: the best image the data could give; `templates.png`, six of them; `waveforms.png`, every one, with the contour numbers of `contours.png`; `match.png`; `bank.hdf` |

What to change after `contours.png`: a missing line that shows in the edge map needs a lower `edge_level` or `separation`; one outside the
subject's outline, `subject_only: false`; a head cut off, another `crop` (it may go beyond the image, which is then padded in black).

### Outputs

The name is the file's, without its extension, except for `sound`:

| Name | What it shows |
|---|---|
| `output`, `output_all`, `channels` | the image: detectors in colour, summed, one by one |
| `target` | the input image as used |
| `control`, `summary` | the same recipe at random times; everything side by side |
| `reconstruction` (gif) | the image built trigger by trigger |
| `growth` (gif) | the search repeated on the middle 2 min, 4 min, ... of the data (`growth_steps`) |
| `quality` | every piece coloured by the likeness of the data to its template |
| `templates`, `bank` | six templates from the contour to the data; all of them |
| `waveforms` | every template of the bank, one by one: its whitened waveform and its piece of contour, coloured by frequency |
| `match` | match between templates: gaps and redundancy of the bank |
| `timeline` | when the triggers are, and which moments draw several pieces |
| `fits` | whitened data, fitted template, residual |
| `chisq` | SNR against chi-squared, all triggers and those kept |
| `qq` | SNR of the triggers against what Gaussian noise gives |
| `sound` | `templates.wav`, `data.wav`: the pieces heard along the contours, templates then data at their triggers (headphones) |
| always | `run.json`: every trigger (detector, GPS time, SNR, chi-squared, template); `search/`: bank, triggers and logs (not in the repo) |

<p align="center"><img src="examples/jhon_rod/output_modelled/quality.png" width="48%" alt="quality"> <img src="examples/jhon_rod/output_modelled/timeline.png" width="48%" alt="timeline"></p>
<p align="center"><img src="examples/jhon_rod/output_modelled/chisq.png" width="48%" alt="SNR and chi-squared"> <img src="examples/jhon_rod/output_modelled/qq.png" width="48%" alt="QQ plot"></p>

The follow-up can keep a loud glitch with a poor chi-squared if its spectrogram looks like the template: `chisq.png` shows which.

### Run time

One hour of three detectors takes about 1 min for jhon_rod (141 templates), 2 min for a photo (450 templates), once the strain is cached.

Most of it is one inverse FFT per template and stretch of data. PyCBC uses FFTW or MKL if it finds them, else numpy, which is slow; in
that case the search takes scipy's FFTs instead and, on a Mac, Apple's Accelerate for the matched filter (jhon_rod on an M5: 38 s -> 24 s).

For many images (the frames of a video), `gwarhol.modelled.main_batch(cfg, paths)` searches them together: the data are read and conditioned
once, the triggers are those of each image searched alone, and each image gets its own folder in `output_dir`. It returns the images
without a contour, which are skipped. On an M5, two processes of 8 images each take about 8 s per image.

## Data and networks

- **Strain** comes from local HDF5 frames (`FRAMES` in `gwarhol/data.py`) when present, otherwise from [GWOSC](https://gwosc.org)
  (public data), cached in `data/gwosc_cache` on the first download.
- **Networks**, for the lines of photos: two pretrained networks, downloaded on first use: DexiNed (~135 MB) and U²-Net (~176 MB,
  checksum verified, kept in `data/models`). DexiNed runs on the GPU if there is one.
