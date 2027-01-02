# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

GWarhol rebuilds an input image from the pixels of gravitational-wave Q-transforms, one detector per colour channel (H1 → R, L1 → G, V1 → B). Each output channel is an exact permutation of that detector's Q-transform pixels. The documentation site (`documentation/`, published from `main`) documents the YAML options and the output files; README.md is only a short introduction.

**The method in use is structures mode** (`rearrange.mode: structures`, `gwarhol/structures.py`): the chirp and the glitches are kept
whole and moved as blocks (one rotation, translation and scale >= 1 for all channels), the `deform` largest ones bent along the
image's curves (`gwarhol/contours.py`: iso-line for drawings; U²-Net subject outline + DexiNed edges for photos), then the noise pixels
sorted into the free places (`lambda: [0]`). The reference config is
`examples/jhon_rod/config_deform.yaml`. `per_channel` and `joint` (plain obamify-style assignment) are kept for comparison.

**Modelled mode** (`rearrange.mode: modelled`, `gwarhol/modelled.py`, `gwarhol/approximant.py`) is a separate path, not a permutation: the
image's contours are the templates of a `pycbc_inspiral` search and the output is a mosaic of the spectrograms at the best triggers.
Reference config `examples/jhon_rod/config_modelled.yaml`; options `MODELLED` in `gwarhol/config.py`.

## Commands

Run everything from the repo root: image paths in the configs and checks are relative to it. On this Mac use the dedicated env `~/anaconda3/envs/gwarhol/bin/python` (everything in `requirements.txt`, PyCBC included) (the `~/venvs/memwb` path in the docstrings belongs to another machine).

```bash
pip install -e .                                          # installs the GWarhol command (`python -m gwarhol` is the same)
GWarhol structure examples/jhon_rod/config_deform.yaml    # structures mode (in use; also per_channel, joint), writes to output_dir
GWarhol modelled examples/jhon_rod/config_modelled.yaml   # modelled mode; --skip <output> to leave an output out
GWarhol unmodelled examples/jhon_rod/config_series.yaml   # unmodelled mode
GWarhol modelled <config> --dry-run contours|templates    # stops before any data is read; figures in output_dir/dry_run
python -m gwarhol.checks                                  # all self-checks (no pytest, no linter)
python -m gwarhol.checks joint exif                       # only check_joint and check_exif
```

- Running an example config overwrites its tracked output folder (`examples/*/output*/`). For a quick end-to-end test, use a copy of a config with another `output_dir` and `lambda: [0]` (instant sort; `lambda > 0` takes minutes).
- The full check run stops at the first failure. `local_data` fails without the local frames under `/mnt/Storage` (see `FRAMES` in `gwarhol/data.py`), hiding every check after it: name the checks to run instead. `outputs` needs at least one earlier run in `results/`.
- `solve_permutation` takes about 1 minute, the others seconds (the whole run about 2 minutes). `ml_curves` downloads DexiNed and
  U²-Net weights on first use (U²-Net into `data/models`, md5 checked) and needs `torch`, `kornia`, `onnxruntime`. To run checks in parallel processes, give each its own `TMPDIR`: several write the same temporary file names.

## Architecture

The command is a Typer app in `gwarhol/_cli` (`core.py`: the app and shared options; one file per subcommand, heavy imports inside the
function so that `--help` stays instant). `structure` calls `rearrange.main`, `modelled` calls `modelled.main`, `unmodelled` calls `series.main`. Optional outputs are
listed in `OUTPUTS` (`gwarhol/config.py`); a new figure needs its name there and its test in `report.write` or `modelled_figures.write`.

`gwarhol/rearrange.py` wires the structures pipeline:

`config.load_config` → `image.load_target` (target) and, per detector, `data.strain` (local frames, else GWOSC, cached in
`data/gwosc_cache`) → `qtransform.colour_map` → `qtransform.equalise` (source colours; structures are detected before it, on the
energy scale) → permutations → `report.write` (PNGs, GIF through `animate`, npz, `run.json`)

Permutations, structures mode (in use): `structures.find_structures` (chirp by a search over the inspiral track f = A (t_c - t)^(-3/8),
glitches by a Sato ridge filter with hysteresis) → `structures.place` (anchors: where each source pixel should land; rigid placement
by FFT cross-correlation, the `deform` largest bent along the best of the curves from `contours.py`, squeezed if longer, rigid if no
curve fits) → `solve.solve_anchored`, the three channels in parallel.
Its defaults are `STRUCTURES` in `gwarhol/config.py`. Other modes: `solve.solve_channels` or `solve_joint`.

**Unmodelled mode** (`rearrange.mode: unmodelled`, `GWarhol unmodelled`, `gwarhol/series.py`, options `UNMODELLED` under
`rearrange.unmodelled`; formerly `structures.method: series`, now refused with a hint): the image's contour pieces matched to the
ridges of a whole span (no PyCBC), mosaic and GIFs as in modelled mode. Ridges: `ridge: ml` (default, `gwarhol/ridge_net.py`, a U-Net on
the spectrograms at Q = 8, 16, 32 and the capped Sato map, weights `gwarhol/weights/ridge_multiq.pt`; training scripts are not in the
repo) or `sato`. Contours: `auto` = `adaptive` for photos (`gwarhol/adaptive.py`: DexiNed lines ranked by strength x subject x texture
up to a length budget, cut at corners into 16 or 6 px pieces), `strokes` for drawings. `series.run` = `prepare` (data, ridge maps) + `search`
(one image; `keep`: earlier triggers reused by pieces within `video.keep_px`, see `reuse`, `carry`). **GWarhol video**
(`gwarhol/video.py`, options `VIDEO`): an unmodelled or modelled config with `input.video`; frames through ffmpeg, `prepare` once, `search` per
frame with the previous frame's `res["keep"]`; outputs output.mp4, side_by_side.mp4, run.json. Modelled configs: `main_batch`, 8 frames per search, `video.searches` at once; `contours: dynamic` (`gwarhol/dynamic.py`): `subject` or `silhouette` per frame, scored against the image and smoothed over the clip before any search (its constants were set by eye on two clips; subject is the default because a free choice did worse on new frames); `contours: layers` (`gwarhol/layers.py`): subject and scenery in two searches per frame, box and window fixed per shot, assembled in `video._layers`; its control must stay without a figure. `video.only`: a part of the clip, chosen as in the whole one, whose partial folder is kept for the full run. Finished frames wait in
`output_dir/partial_<settings>` (`_settings`: a new option that changes the images must be in it), so that a stopped run goes on and gives the same video. It imports modelled mode's helpers and must not change them
(`gwarhol/modelled.py`, `modelled_figures.py` stay as they are). Reference config `examples/jhon_rod/config_series.yaml`.

Conventions shared by all modules:

- Source and target are float32 arrays `(3, n, n)` in [0, 1], with **row 0 at the bottom** (lowest frequency). The flip to image order happens only when loading the image and when rendering. Missing detectors become zero channels.
- A permutation is flat, `perm[q] = p`: source pixel `p` is placed at target pixel `q`. There is always one per channel; joint mode repeats the same one three times.
- One pixel is `DT` = 0.25 s, so an event window must span `pixels * DT` (32 s for 128 pixels). Strain is read with 256 s of padding on each side for the whitening.
- `source: interval` computes the Q-transform over the whole interval, then keeps the window with the best `lambda = 0` fidelity.

Solver details that are easy to break (`gwarhol/solve.py`):

- Costs are rounded to integers because float ties made scipy's matching hang, and `+ 1` is added because explicit zeros are dropped from the sparse matrix.
- `lambda = 0` is a separate path, a sort with seeded random tie-breaking (otherwise flat backgrounds become a gradient). It is per-channel only; the config rejects it in joint mode.
- `lambda > 0` matchings keep only the `CANDIDATES_K` = 128 cheapest candidates per pixel plus the in-place ones (`_match`; 5x faster,
  near-optimal on real data; the in-place candidates matter: without them the pruned matching can be slower than the full one). In
  structures mode `lambda > 0` is still unusable (over 20 min per channel).
- Moves are limited to `radius_for(lambda)`, capped at `RADIUS_MAX` = 40 px. Solve time grows with the radius, so small non-zero `lambda` is the slowest case. `share_at_radius_cap` in `run.json` shows whether the limit matters.

**Sound input** (`input.audio`, modelled mode, `gwarhol/audio.py`): partials followed in the spectrogram and attacks (vertical lines, `attacks`) take the place of the contours, then
the same `cut` and `write_bank`; the columns cover the whole sound, beyond `pixels`. Search by `modelled.scan`; `audio.mosaic` makes the
sound as the image is made. No loudness nor filter of the sound may enter it by
default: `control.wav` must stay without the melody (`input.loudness` breaks this on purpose, for comparison). Reference
configs `examples/ode_to_joy/config_audio.yaml` (partials) and `examples/drums/config_audio.yaml` (attacks).

Modelled mode details that are easy to break:

- `python -m gwarhol.approximant <args>` is `pycbc_inspiral` with the `GWarhol` approximant registered; nodes, Q and the detector's ASD
  reach it through the npz named by `GWARHOL_NODES`. t = 0 of a template is the centroid of its track, so a trigger's GPS time is the
  centroid's column (`column` in `run.json`).
- `approximant.whitened` and `modelled.amplitude` use the same wave packet (sigma_t = q / 4 pi f) and the same q (`tile_q`, per piece,
  when `q: auto`; stored as 0); change both or neither.
- `contours.feature_curves` (modelled) traces at `ML_PX`; `ml_curves` (structures) at the output's resolution, unchanged on purpose.
- `score` in `run.json` is the correlation of the image with the 1 px wide contours, then the control's (about 0). Compare it only between
  runs with the same contours and `pixels`.
- A median or mean over the triggers' spectrograms erases the image (each trigger is in one of them only), hence the mosaic weights.
- Any change to the ranking or the mosaic must keep `control.png` (same recipe, random times) without lines.

To add a check, define a `check_<name>` function in `gwarhol/checks.py`; it is found by name.

## Documentation site

`mkdocs.yml` and `documentation/` (not `docs/`, which is git-ignored). `pip install -e ".[docs]"`, then `zensical build --strict` must pass. `.github/workflows/docs.yml` runs it on
every pull request and publishes the site to GitHub Pages from `main`.
Pages show the tracked files of `examples/` through links in `documentation/examples/`, one per figure (never link a whole folder: it
can hold local portraits). The tables of options and outputs are written by
hand: a new option or output goes there.

## What stays local

`.gitignore` keeps photos of people, images of unknown origin, `results/`, `data/`, `archive/` and `docs/` out of the repo; `archive/` and `data/` can hold LIGO-internal O3 data. Only the `jhon_rod` and `lying_figure_red` examples are shared, and the synthetic sounds `ode_to_joy` and `drums` (without their outputs). The `configs/gw170817_portrait*.yaml` files point to an ignored image (`images/portrait_test.png`), so they fail on a clone without it.
