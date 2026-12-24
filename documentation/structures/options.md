# Structures mode: options

These are the blocks specific to this mode, with the method `chunk`. Those of `series` are on [its page](series.md#options). `input`, `data` and `outputs` are in
[Common settings](../reference/configuration.md).

## A full config

The reference config, `examples/jhon_rod/config_deform.yaml`:

```yaml
--8<-- "examples/jhon_rod/config_deform.yaml"
```

## `transform`

| Option | Default | Meaning |
|---|---|---|
| `q` | required | Q-transform quality factor. 64 to 128 follows a long chirp; 8 loses it |
| `frange` | required | frequency range in Hz, on a log axis |
| `pixels` | required | side of the image. The data window must span `pixels` × 0.25 s |
| `emax` | `25` | energy scale: colour = √(clip(E / emax, 0, 1)), before the equalisation |
| `equalise` | `true` | colours replaced by their rank, detector by detector |

With curves from the networks (photos), `pixels` must divide 512: 64, 128 or 256.

## `rearrange`

| Option | Default | Meaning |
|---|---|---|
| `mode` | `per_channel` | `structures`, `per_channel` or `joint`. **Set it to `structures`**: it is not the default |
| `lambda` | `[0]` | displacement penalties, one output per value |

`lambda` limits how far the pixels move:

- `0` sorts the pixels, instantly. Use it in structures mode.
- Above `0`, the pixels stay closer to where they were. It is solved as a sparse assignment on the 128 cheapest candidates per pixel. It is
  meant for `per_channel` and `joint`; `joint` refuses 0.

!!! failure "Do not use `lambda` > 0 in structures mode"

    A structure that travels far forces long chains of noise moves: over 20 minutes per channel.

## `rearrange.structures`

All optional.

| Option | Default | Meaning |
|---|---|---|
| `method` | `chunk` | `chunk` (one window rebuilt) or [`series`](series.md) (a whole span searched) |
| `deform` | `2` | how many of the largest structures are bent along the image's curves; the others move rigidly |
| `contours` | `auto` | where the curves come from: `ml` (networks), `iso` (iso-line of the luminance) or `auto` (`ml` for photos, `iso` for drawings) |
| `chirp_z` | `6.0` | significance a chirp track needs to be kept |
| `chirps` | `1` | most CBC tracks searched for, loudest first |
| `ridge_low`, `ridge_high` | `3.0`, `6.0` | hysteresis thresholds of the glitch filter, in MAD above its median |
| `min_pixels` | `50` | smallest glitch kept |
| `angle_step` | `15` | degrees between the rotations tried for a rigid structure |
| `scales` | `[1.0, 1.25, 1.5]` | scales tried. At least 1: a permutation cannot shrink a structure |
| `lambda_object` | `0.1` | displacement penalty of the structures' pixels |
| `object_radius` | `2` | how far, in pixels, a structure's pixel may land from its place in the moved block |

`contours: ml` also works on drawings: U²-Net fills the figure and the chirp follows its outline
(`examples/jhon_rod/config_deform_ml.yaml`).

## What to change

| You see | Try |
|---|---|
| the chirp is not found | a lower `chirp_z`, or a higher `q` |
| noise is taken for glitches | higher `ridge_low` and `ridge_high`, or a higher `min_pixels` |
| only part of a glitch is outlined | a lower `ridge_low` |
| a structure lies across the image, off its lines | a higher `deform`, so that it is bent too |
| the chirp follows the wrong line of a drawing | `contours: ml` |
