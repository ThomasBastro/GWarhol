# Unmodelled mode

With `rearrange.mode: unmodelled`, a whole span of data is searched for the image's lines, piece by piece, **without a signal model**. It is
the counterpart of the [modelled mode](modelled/index.md): the result is the data's best match to the image, on real noise.

```bash
GWarhol unmodelled examples/jhon_rod/config_series.yaml
```

![jhon_rod: target, pieces by detector, image, all detectors, control](examples/jhon_rod/output_series/summary.png)

*From left to right: the target; the pieces, in the colour of the detector they were found in; the image; the detectors summed; the same
recipe at random times.*

## How it works

1. **Pieces.** The image is reduced to its lines, cut into short overlapping pieces. For photos (`contours: adaptive`), every DexiNed line
   is ranked by its strength, by how much of it lies on the main subject found by U²-Net, and down for dense texture (grass, fur); the
   strongest are kept up to a fixed length of contour per image, so that a frame with a small subject still gets its lines. Lines are cut at
   their corners; straight runs in 16 px pieces, the rest in 6 px pieces. For drawings, the middle of the strokes in `piece_px` pieces.
2. **Ridges.** The spectrogram of each detector's whole span goes through a small network (`ridge: ml`). It sees the spectrogram at
   Q = 8, 16 and 32 and the Sato ridge filter's response, and was trained on public O1/O2 data with tracks of random shapes injected, to
   light up thin tracks and stay dark on noise and glitches. It never sees the image. `ridge: sato` is the Sato filter at Q = 8 alone.
3. **Search.** Each piece is placed at the times where the ridges follow its track best. It is not rotated. The `followup` best places are
   compared with the piece in the spectrogram, and the most alike is kept. A stretch of data serves one piece only.
4. **Image.** A mosaic of the spectrograms at these places, as in modelled mode. The same recipe at random times (`control.png`) gives no
   figure.

## Options

```yaml
--8<-- "examples/jhon_rod/config_series.yaml"
```

The data searched can have any length. Stretches shorter than 192 s are skipped. `transform` takes `q` (`auto` by default, or a number),
`frange` and `pixels`, as in [modelled mode](modelled/options.md#transform). The mock data (`data.mdc`) are not accepted.

The other options go under `rearrange.unmodelled`. All are optional, and an unknown name is refused.

| Option | Default | Meaning |
|---|---|---|
| `dt` | `0.03125` | seconds per pixel. The image spans `pixels` × `dt`, 4 s by default |
| `piece_px` | `8` | length of a piece, in pixels (not with `adaptive` contours, which choose their own) |
| `max_duration` | `1.0` | longest piece allowed, in seconds. A longer one stops the run |
| `contours` | `auto` | `adaptive` (DexiNed lines ranked by strength and subject), `ml` (DexiNed lines on the U²-Net subject only), `strokes` (middle of the strokes), `silhouette` (borders between dark and light) or `auto` (`adaptive` for photos, `strokes` for drawings) |
| `ridge` | `ml` | `ml` (the network above) or `sato` (Sato filter at Q = 8) |
| `max_curves` | `60` | most lines kept, strongest first |
| `min_curve` | `5` | shortest line kept, in pixels |
| `edge_level` | `0.5` | `adaptive` and `ml`: edge probability of a line. Lower gives more detail |
| `separation` | `2.0` | `adaptive` and `ml`: least distance between two lines, in pixels |
| `subject_only` | `true` | `ml` only: drop the lines outside the main subject |
| `shifts_px` | `[0]` | frequency shifts tried for a piece, in pixels |
| `tile_stretch` | `3.0` | with `q: auto`, how much the time-frequency tiles may be drawn out along a piece |
| `followup` | `50` | best places per piece compared in the spectrogram |
| `blend_px` | `2.5` | width of the mosaic's seams, in pixels |
| `gamma` | `1.5` | tone curve. Above 1, the noise is darker |
| `growth_steps` | `6` | images of `growth.gif`, each from twice the data of the one before; 1 for none |

## Outputs

| Name | What it shows |
|---|---|
| `output`, `output_all`, `channels` | the image: detectors in colour, summed, one by one |
| `target` | the input image as used |
| `control`, `summary` | the same recipe at random times; everything side by side |
| `reconstruction` (GIF) | the image built trigger by trigger, the current piece boxed |
| `growth` (GIF) | the same search on more and more data |
| `pieces` | every piece: the data taken for it, framed in the colour of its detector, and its track coloured by frequency |
| always | `run.json`: `score`, `likeness` and `growth` as in [modelled mode](modelled/outputs.md#runjson), and every trigger with its detector, GPS time and ridge significance `z` |

<div class="side" markdown>
<figure markdown>
![reconstruction](examples/jhon_rod/output_series/reconstruction.gif){ loading=lazy }
<figcaption>reconstruction</figcaption>
</figure>
<figure markdown>
![growth](examples/jhon_rod/output_series/growth.gif){ loading=lazy }
<figcaption>growth: from 2 min to 1 h of data</figcaption>
</figure>
</div>

??? example "All the pieces of jhon_rod"

    ![pieces](examples/jhon_rod/output_series/pieces.png){ loading=lazy }

## Unmodelled or modelled?

The same images and the same hour around GW170817; on the drawing the same pieces too (the photo's unmodelled pieces are its adaptive
contours). The search differs: learned ridge map against a matched filter. In brackets, the same recipe at random times.

| Example | Search | Pieces from H1, L1, V1 | Likeness | Score | Run time |
|---|---|---|---|---|---|
| jhon_rod | unmodelled | 17, 10, 44 | 0.66 (-0.02) | 0.73 (0.02) | 93 s (CPU) |
| jhon_rod | modelled | 13, 21, 37 | 0.75 (0.01) | 0.73 (0.04) | 40 s |
| lying_figure_red | unmodelled | 4, 3, 31 | 0.51 (-0.05) | 0.45 (-0.03) | 87 s (CPU) |
| lying_figure_red | modelled | 21, 16, 31 | 0.73 (-0.09) | 0.63 (-0.03) | 41 s |

*Likeness: median correlation of the data with each piece. Score: correlation of the image with its contours.*

<div class="side" markdown>
<figure markdown>
![lying_figure_red, unmodelled](examples/lying_figure_red/output_series/output_all.png){ .pixels loading=lazy }
<figcaption>lying_figure_red, unmodelled</figcaption>
</figure>
<figure markdown>
![lying_figure_red, modelled](examples/lying_figure_red/output_modelled/output_all.png){ .pixels loading=lazy }
<figcaption>lying_figure_red, modelled</figcaption>
</figure>
</div>

On the drawing the two reach the same score. On the lying figure the unmodelled mode is weaker: the pieces are long, almost horizontal
lines, and Virgo's spectrogram is full of such ridges, its spectral lines. Prefer the modelled mode for pictures made of horizontal lines.
[The same comparison over three hours of data](comparison.md).
