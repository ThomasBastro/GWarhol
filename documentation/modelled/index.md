# Modelled mode

The pixels are not moved to the image: **the image is searched for in the data**. The result does not match the image exactly. It is the
detectors' best match to it, on real noise.

```bash
GWarhol modelled examples/jhon_rod/config_modelled.yaml
```

![jhon_rod: target, templates, image, all detectors, control](../examples/jhon_rod/output_modelled/summary.png)

*From left to right: the target; the templates, in the colour of the detector that matched them best; the image; the detectors summed; the
same recipe at random times.*

## How it works

```mermaid
flowchart LR
  I[Image] --> L[Lines]
  L --> T[Short pieces:<br>the templates]
  T --> M[pycbc_inspiral<br>on each detector]
  D[Strain] --> M
  M --> R[Best trigger<br>of each piece]
  R --> O[Mosaic of their<br>spectrograms]
```

### 1. Contours

The image is reduced to its lines, the strongest first. The lines of a photo come from an edge detector (DexiNed), once the background is
dropped (U²-Net); those of a drawing are the middle of its strokes. They are cut into short pieces that overlap by half.

### 2. Templates

With `dt` seconds per column and a log frequency axis, a piece is a track \(f(t)\). It becomes a waveform as a chain of wave packets whose
phase advances by \(2\pi f\,\mathrm{d}t\), so any shape works: flat, vertical or closed. The waveform is coloured by the detector's noise
spectrum.

The templates are short on purpose: a short one gathers its SNR in one loud moment, which can be seen. For the same reason the wave packets
are drawn out along the piece (`q: auto`). At one fixed Q, a flat piece is spread over dozens of time-frequency tiles and disappears.

### 3. Approximant and bank

`GWarhol` is a PyCBC approximant with four parameters: the contour, the position `lam` along it, a frequency shift and a time stretch.
Between the pieces, a cubic spline in `lam` interpolates the track and goes exactly through each piece.

### 4. Search

`pycbc_inspiral` runs on each detector alone. Triggers are ranked by their SNR, corrected for the varying noise level and reweighted by the
chi-squared. The `followup` best ones of each piece are then compared with the template's own spectrogram, and the most alike is kept,
whatever its detector.

### 5. Image

The image is a mosaic of the spectrograms at these triggers. Each has its own colour scale, takes the colour of its detector and weighs most
near its own piece. No contour is drawn and nothing is masked.

## Is it real?

`control.png` is the same recipe at random times. It shows no line, only the grain of the noise:

<div class="side" markdown>
<figure markdown>
![Detectors summed, at the triggers](../examples/jhon_rod/output_modelled/output_all.png){ .pixels loading=lazy }
<figcaption>At the best triggers</figcaption>
</figure>
<figure markdown>
![Detectors summed, at random times](../examples/jhon_rod/output_modelled/control.png){ .pixels loading=lazy }
<figcaption>At random times</figcaption>
</figure>
</div>

So the lines are in the data. But each piece is chosen among thousands of triggers.

!!! note "This is not a detection"

    The search finds shapes in noise and glitches, not signals. In the example, ten pieces come from the same second of L1: the loud glitch
    just before the merger of GW170817.

## Run time

Once the strain is cached, one hour of three detectors takes about 1 min for jhon_rod (141 templates) and 2 min for a photo (450
templates).

Most of it is one inverse FFT per template and stretch of data. PyCBC uses FFTW or MKL if it finds them. Otherwise GWarhol replaces PyCBC's
slow numpy fallback with SciPy's FFTs and, on a Mac, Apple's Accelerate for the matched filter.

The method [`series`](../structures/series.md#series-or-modelled) of the structures mode does the same without a matched filter; the two are compared there.

For many pictures, see [Many images at once](batch.md).
