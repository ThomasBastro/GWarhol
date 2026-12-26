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

## How the search sees the data

![a piece slid along the ridge maps around GW170817](assets/unmodelled/search.gif){ loading=lazy }

*One piece of jhon_rod (orange, the top of the head) slid along the ridge maps of H1, L1 and V1, 60 s around GW170817. The curves are its
track score at every time: the mean of the map along the track. Its best place is the end of the GW170817 chirp in H1, 0.2 s before
the merger. In a run, the 50 best places of every piece over the whole hour are then compared with the piece in the spectrogram, and the
most alike is kept.*

### The ridge network

The ridge map (`ridge: ml`, the default) says, for every pixel of a detector's time-frequency plane, how much a thin coherent track passes
there. A Sato ridge filter alone answers this badly: it also lights up every short blob of noise and every glitch, and one loud blob
crossing a track is enough to make the track win. The network is trained to keep the tracks and drop the rest. It sees only the data,
never the image.

![architecture of the ridge network](assets/unmodelled/ridge_net_architecture.png){ loading=lazy }

**Input**, 4 channels of `pixels` rows (log-spaced frequencies) by one column per `dt`:

- the whitened data's spectrogram at Q = 8, 16 and 32, each row divided by its noise median, clipped at 50, then `log1p`. Low Q is
  sharp in time, high Q in frequency: a long slow track and a short steep one each stand out at one of them;
- the Sato ridge filter (scales of 1 and 2 px) of each of these spectrograms, in robust z-scores (median, MAD), capped at 4, the highest
  over the three Q.

**Architecture**: a U-Net, fully convolutional, 1 097 881 parameters (`gwarhol/ridge_net.py`).

| Stage | Size (rows × columns, for a training crop) | Channels | Layers |
|---|---|---|---|
| encoder 1 | 128 × 256 | 24 | 2 × (conv 3×3, BatchNorm, ReLU) |
| encoder 2 | 64 × 128 | 48 | max-pool 2×2, 2 × (conv 3×3, BatchNorm, ReLU) |
| encoder 3 | 32 × 64 | 96 | same |
| bottom | 16 × 32 | 192 | same |
| decoder 3, 2, 1 | 32 × 64 to 128 × 256 | 96, 48, 24 | bilinear upsampling ×2, concatenation with the encoder's map of the same size, 2 × (conv 3×3, BatchNorm, ReLU) |
| output | 128 × 256 | 1 | conv 1×1, no activation |

Bilinear upsampling rather than transposed convolutions avoids checkerboard patterns in the map. A whole span is run 1024 columns
(32 s) at a time, with 64 columns of overlap on each side; the width must be a multiple of 8, the input is padded by reflection.

**Training** (about 1 hour on CPU):

- data: 13 stretches of 15 min of public O1/O2 data from GWOSC (6 of H1, 5 of L1, 2 of V1), one of them kept for validation (L1,
  GPS 1180470585). The GW170817 hour is never used;
- injections: smooth random tracks (5 to 30 px of arc, any direction, random curvature) made as the GWarhol wave packets of modelled
  mode, at SNR 4 to 12, 0.7 per second, 4 independent sets per stretch so that the network cannot learn the noise by heart;
- target: the same Sato map for the injected tracks alone (normalised as the data's), capped at 4. A pure segmentation of the tracks'
  pixels was tried first: it learned the training noise and did worse than Sato on new data;
- loss: squared error, 5 times heavier on the target's pixels above 1 (about 9 % of them); AdamW, learning rate 2 × 10⁻³ on a one-cycle
  schedule, weight decay 10⁻⁴; 3000 steps of 16 crops of 128 × 256; 30 % of the crops centred on a glitch of the data (Sato z-score
  above 8 before injection); half the crops reversed in time.

![inputs, output and target on a stretch never trained on](assets/unmodelled/ridge_net_example.png){ loading=lazy }

*8 s of L1 data never seen in training (GPS 1170132950 onwards), with tracks injected as in training. The Sato input lights up the noise
everywhere and the glitch (dashed) over the whole band; the network keeps the injected tracks only.*

**Results.** On the validation stretch, the network's map correlates at 0.93 with the target, the capped Sato input at 0.30. On a
stretch never trained on, tracks injected every 4 s are told from the same tracks at other times with an AUC of 1.000 (Sato at Q = 8:
0.991), and from the same tracks placed on a glitch with 0.995 (Sato: 0.974). On jhon_rod in the GW170817 hour the image's score goes
from 0.67 to 0.73, the modelled mode's.

**Limits.**

- The map saturates near 4, the cap of its target: the ridge significance `z` of `run.json` no longer singles out an event.
- It was trained at `pixels: 128`, `frange: [35, 300]` and `dt: 0.03125`, the defaults. Being convolutional it runs at any other size,
  but it was not tested there.
- The 15 min of H1, L1 and V1 around GW170814 (GPS 1186741400 to 1186742300) were training data: the GW170814 hour of
  [the comparison](comparison.md) is not independent of it. GW170814 itself was noise to the network, its target held only the injections.
- The weights ship with the package (`gwarhol/weights/ridge_multiq.pt`); the scripts that made the training data and trained it are not
  in the repository.

### Adaptive contours

![adaptive contours on a photo](assets/unmodelled/adaptive_contours.png){ loading=lazy }

*`contours: adaptive` on a photo with texture (Chelsea the cat, scikit-image, CC0). U²-Net's subject is a weight: here it covers one eye
and part of the head only, and `contours: ml` would keep those lines alone. Every DexiNed line (grey) is ranked by its strength × (0.3 +
0.7 × its share on the subject) × 0.3 if it lies in dense texture; the strongest (red) are kept up to 1500 px of contour per image. Then
each line is cut at its corners (ticks): runs of more than 16 px are cut into 16 px pieces (blue), the others into 6 px pieces (orange).*

A fixed budget gives every image about the same amount of structure: a video frame whose subject is small still gets its lines. Long
pieces on straight runs are long tracks in the data, seen best at high Q; short pieces follow the bends.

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
