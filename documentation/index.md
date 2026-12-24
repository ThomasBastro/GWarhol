---
title: GWarhol
hide: [navigation, toc]
---

![GWarhol logo](assets/logo.svg){ width="100%" }

# GWarhol

**Pop-art pictures made of gravitational-wave data.** GWarhol rebuilds an input image, a photo or a drawing, from the Q-transforms of up
to three detectors, one per colour channel: **H1 → red, L1 → green, V1 → blue**.

<div class="side" markdown>
<figure markdown>
![jhon_rod, structures mode](examples/jhon_rod/output_deform/anim_lambda0.gif){ .pixels loading=lazy width="360" }
<figcaption>Structures mode: the pixels of 32 s of data fly into the drawing.</figcaption>
</figure>
<figure markdown>
![jhon_rod, modelled mode](examples/jhon_rod/output_modelled/reconstruction.gif){ loading=lazy width="640" }
<figcaption>Modelled mode: the drawing is searched for in one hour of data.</figcaption>
</figure>
</div>

Both use the same drawing and the public data around GW170817.

## Two ways to make a picture

| | [Structures mode](structures/index.md) | [Modelled mode](modelled/index.md) |
|---|---|---|
| Idea | the pixels of the Q-transforms are **moved** to form the image | the image is **searched for** in the data, as a CBC signal is |
| Method | unmodelled: chirp and glitches found, kept whole and bent along the image's lines, noise sorted around them | matched filter: the image's lines are the templates of a `pycbc_inspiral` search |
| Data | 32 s around an event | any length, one hour in the example |
| Result | close to the image, every pixel used exactly once | the data's best match to the image, on real noise |
| Command | `GWarhol structure` | `GWarhol modelled` |

Structures mode has a second method, [`series`](structures/series.md). It searches any length of data for the image, as the modelled mode
does, but without a signal model.

## Where to go next

<div class="grid cards" markdown>

- :material-download: **[Installation](getting-started/installation.md)**

    Install the package and check that it works.

- :material-image-plus: **[First image](getting-started/first-image.md)**

    Run an example, then use your own picture.

- :material-image-multiple: **[Examples](gallery.md)**

    What each mode gives, on a drawing and on a photo.

- :material-tune: **[Common settings](reference/configuration.md)**

    The YAML file that describes a run.

</div>
