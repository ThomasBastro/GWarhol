# Examples

All but et_mdc use the public data around GW170817: the chirp in H1 and L1, a loud L1 glitch 1.1 s before the merger, and Virgo, mostly
noise.

## jhon_rod, a line drawing

### Structures mode

```bash
GWarhol structure examples/jhon_rod/config_deform.yaml
```

The chirp is bent along the figure's outline; the two pieces of the glitch move rigidly.

![jhon_rod, structures mode](examples/jhon_rod/output_deform/summary.png){ loading=lazy }

### Structures mode, method series

```bash
GWarhol structure examples/jhon_rod/config_series.yaml
```

One hour of data searched for the drawing, [without a signal model](structures/series.md).

![jhon_rod, method series](examples/jhon_rod/output_series/summary.png){ loading=lazy }

### Modelled mode

```bash
GWarhol modelled examples/jhon_rod/config_modelled.yaml
```

The same hour, searched with a matched filter. [Every figure of this run](modelled/outputs.md) is explained.

![jhon_rod, modelled mode](examples/jhon_rod/output_modelled/summary.png){ loading=lazy }

## lying_figure_red, a photo

```bash
GWarhol structure examples/lying_figure_red/config_structures.yaml
```

U²-Net cuts out the silhouette. As it touches the image's sides, its outline gives two curves: the chirp follows the top of the body, the
glitch the bottom.

![lying_figure_red summary](examples/lying_figure_red/output_structures/summary.png){ loading=lazy }

<figure markdown>
![lying_figure_red animation](examples/lying_figure_red/output_structures/anim_lambda0.gif){ .pixels loading=lazy width="420" }
</figure>

The same photo, searched for in one hour of data by the modelled mode (`examples/lying_figure_red/config_modelled.yaml`):

![lying_figure_red, modelled mode](examples/lying_figure_red/output_modelled/summary.png){ loading=lazy }

## et_mdc, Einstein Telescope mock data

```bash
GWarhol structure examples/et_mdc/config.yaml
```

jhon_rod again, from the three interferometers of the ET triangle, in one simulated day made with gwmock. Several chirps and glitches are in
the window, and four structures are bent along the drawing.

![et_mdc summary](examples/et_mdc/output/summary.png){ loading=lazy }

!!! note

    The mock data are not in the repository, so this example does not run on a fresh clone. The `data.mdc` block is described in
    [Data and networks](reference/data.md#einstein-telescope-mock-data).

## Without structures

`mode: per_channel`, where every pixel moves on its own:

<div class="side" markdown>
<figure markdown>
![jhon_rod, per_channel](examples/jhon_rod/output/output_lambda0.png){ .pixels loading=lazy }
<figcaption>examples/jhon_rod/config.yaml</figcaption>
</figure>
<figure markdown>
![lying_figure_red, per_channel](examples/lying_figure_red/output/output_lambda0.001.png){ .pixels loading=lazy }
<figcaption>examples/lying_figure_red/config.yaml</figcaption>
</figure>
</div>
