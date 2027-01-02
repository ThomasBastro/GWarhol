# Modelled mode: options

These are the blocks specific to this mode. `input`, `data` and `outputs` are in
[Common settings](../reference/configuration.md).

## A full config

The reference config, `examples/jhon_rod/config_modelled.yaml`:

```yaml
--8<-- "examples/jhon_rod/config_modelled.yaml"
```

The data searched (`window` or `interval`) can have any length. Stretches without data are skipped, and so are those shorter than 192 s.

## `transform`

| Option | Default | Meaning |
|---|---|---|
| `q` | `auto` | adapted to each piece, or one number for all |
| `frange` | required | frequency range in Hz, on a log axis. A lower maximum gives thicker, clearer lines; above 500 Hz the top of the image fades |
| `pixels` | required | side of the image. 192 keeps small features apart; scale `dt` and the lengths in pixels with it |

## `rearrange.modelled`

All optional. An unknown name is refused.

### Lines

| Option | Default | Meaning |
|---|---|---|
| `contours` | `auto` | which lines are searched for, [see below](#which-lines-are-searched-for) |
| `max_curves` | `60` | most lines kept, strongest first |
| `min_curve` | `5` | shortest line kept, in pixels |
| `edge_level` | `0.5` | `ml` and `subject`: edge probability of a line. Lower gives more detail |
| `separation` | `2.0` | `ml`, `subject` and `silhouette`: least distance between two lines, in pixels |
| `subject_only` | `true` | `ml` only: drop the lines outside the main subject |
| `scenery_px` | `450` | `subject` only: lines outside the subject are added, strongest first, until all the lines make this length, in pixels |
| `scenery_level` | `0.5` | `layers` only: brightness of the scenery, the subject being at 1 |

### Templates and bank

| Option | Default | Meaning |
|---|---|---|
| `dt` | `0.03125` | seconds per pixel. The image spans `pixels` × `dt`, 4 s by default |
| `piece_px` | `8` | length of a piece, in pixels |
| `max_duration` | `1.0` | longest template allowed, in seconds. A longer one stops the run |
| `tile_stretch` | `3.0` | with `q: auto`, how much the time-frequency tiles may be drawn out along a piece |
| `lam_step` | `0.5` | spacing of the templates along a contour, in pieces |
| `shifts_px` | `[0]` | frequency shifts tried, in pixels, such as `[-1, 0, 1]` |
| `stretches` | `[1.0]` | time stretches tried, such as `[0.9, 1, 1.1]` |

The number of templates is multiplied by the number of shifts and by the number of stretches, and so is most of the run time.

### Search

| Option | Default | Meaning |
|---|---|---|
| `snr_threshold` | `4.5` | lowest SNR of a trigger |
| `chisq_bins` | `4` | bins of the chi-squared test; 0 or 1 turns it off |
| `followup` | `50` | triggers per piece compared with the template in the spectrogram. 1 keeps the best reweighted SNR alone |

### Image

| Option | Default | Meaning |
|---|---|---|
| `blend_px` | `2.5` | width of the mosaic's seams, in pixels |
| `gamma` | `1.5` | tone curve. Above 1, the noise is darker |
| `growth_steps` | `6` | images of `growth.gif`, each from twice the data of the one before; 1 for none |

## Which lines are searched for

| `contours` | Lines | For |
|---|---|---|
| `ml` | DexiNed edges, on the U²-Net subject | photos (`auto` with `kind: photo`) |
| `strokes` | the middle of the bright strokes | line drawings (`auto` with `kind: drawing`) |
| `silhouette` | the borders between dark and light | filled black and white shapes: silhouettes, logos, shadow plays |
| `subject` | those of `ml`, then the strongest ones outside the subject, up to `scenery_px` in all | scenes: a small subject, or none that U²-Net finds |
| `dynamic` | `subject` or `silhouette`, chosen for every frame | clips only, see [Video](../video.md#contours-chosen-frame-by-frame) |
| `layers` | the main subject and the scenery, searched apart | clips of photos only, see [Video](../video.md#subject-and-scenery-apart) |

`auto` never chooses `silhouette`, `subject`, `dynamic` nor `layers`; ask for them:

```yaml
input:
  image: silhouette.png
  kind: drawing                # padded to a square (photo: cropped)
rearrange:
  mode: modelled
  modelled:
    contours: silhouette
```

It works for dark on light and for light on dark, and needs no network. Neither the padding nor the sides of the image become lines, so a
shape cut by a side gives an open line. A uniform image has no line, and the run stops with an error.
