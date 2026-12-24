# Structures mode

Two methods, chosen by `rearrange.structures.method`:

- **`chunk`**, the default: one window of data is rebuilt, every pixel moved once. This page describes it.
- **[`series`](series.md)**: a whole span of data is searched for the image's lines, piece by piece.

## Method chunk

Every output pixel is a real Q-transform pixel, and each is used exactly once. The signal and the glitches are not scattered: they are kept
whole and bent along the lines of the image. The noise is sorted around them.

```bash
GWarhol structure examples/jhon_rod/config_deform.yaml
```

![jhon_rod: target, Q-transform with the structures outlined, result](../examples/jhon_rod/output_deform/summary.png)

*Left: the target. Middle: the 32 s around GW170817 with the structures found, the chirp and a loud L1 glitch. Right: the result.*

## How it works

```mermaid
flowchart LR
  S[Strain] --> Q[Q-transform<br>per detector]
  Q --> F[Find chirp<br>and glitches]
  I[Image] --> C[Curves]
  F --> P[Place and bend]
  C --> P
  P --> N[Sort the noise<br>around them]
  N --> O[Image, GIF]
```

### 1. Q-transforms

The strain of each detector is whitened and Q-transformed (GWpy; Chatterji et al. 2004) on a log frequency axis, as 128 × 128 pixels of
0.25 s. Colours are then equalised: each is replaced by its rank, so every channel uses the full colour range and no detector gives the
image a cast.

### 2. Structures

**The chirp** is found by a search over the leading-order inspiral track

\[ f(t) = A\,(t_c - t)^{-3/8} \]

for the merger time \(t_c\) and the amplitude \(A\) with the highest mean colour along the track. It is kept if its significance exceeds
`chirp_z`. Ridge filters alone would break a faint chirp into pieces.

**The glitches** are found by a Sato ridge filter (scikit-image) with a hysteresis threshold, outside the chirp.

Both are searched for before the equalisation, on the energy scale.

### 3. Placement

The `deform` largest structures are **bent** along the image's curves. Each pixel keeps its position along the structure's centre line and
its distance to it, so the structure bends without breaking. One longer than the curve is squeezed along it.

The others move **rigidly**, with the rotation, translation and scale (≥ 1) that match the image best. A structure that fits no curve does
too.

The curves depend on the picture:

| Picture | Curves |
|---|---|
| Drawing | its outline, the longest iso-line of the luminance |
| Photo | the subject's outline (U²-Net), then the inner lines (DexiNed edge detector) |

### 4. Noise

The remaining pixels are sorted into the free places by brightness, channel by channel. This is the exact optimum of the colour cost, the
one used by [obamify](https://github.com/Spu7Nix/obamify).

### 5. Animation

Noise and structures fly together from the Q-transform to the image, each structure whole, on a curved path.

## Without structures

Two simpler modes are kept for comparison. Both run with `GWarhol structure`:

- **`per_channel`**: the plain obamify-style rearrangement, where every pixel moves on its own.
- **`joint`**: each pixel moves as an (H1, L1, V1) triple, with one permutation for the three channels. It needs `lambda` > 0.

<div class="side" markdown>
<figure markdown>
![jhon_rod, per_channel](../examples/jhon_rod/output/output_lambda0.png){ .pixels loading=lazy }
<figcaption>per_channel: the chirp is scattered</figcaption>
</figure>
<figure markdown>
![jhon_rod, structures](../examples/jhon_rod/output_deform/output_lambda0.png){ .pixels loading=lazy }
<figcaption>structures: the chirp draws the outline</figcaption>
</figure>
</div>

## Run time

One 128 × 128 image, with a GPU for DexiNed and three CPU processes for the channels:

| Run | Time |
|---|---|
| `structures`, `lambda: [0]`, drawing | 10 s |
| `structures`, `lambda: [0]`, photo | 13-14 s |
| `per_channel`, `lambda: [0]` | 7 s |
| `per_channel`, `lambda: [0.001]` | about 1 min |
| `structures`, `lambda` > 0 | over 20 min per channel, not usable |
