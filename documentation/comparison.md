# Unmodelled and modelled over three hours

The two shared examples, searched by the [unmodelled mode](unmodelled.md) (learned ridge map, no signal model) and by the
[modelled mode](modelled/index.md) (matched filter) in three hours of public O2 data, all with H1, L1 and V1 observing:

| Hour | `event_gps` | In the data |
|---|---|---|
| GW170817 | `1187008882.43` | the binary neutron star chirp in H1 and L1, a loud L1 glitch 1.1 s before the merger |
| GW170814 | `1186741861.5` | a binary black hole merger, the first seen by Virgo too |
| quiet | `1186963218` | no known event (12.7 hours before GW170817) |

Each run is the example's own config (`config_series.yaml` or `config_modelled.yaml`) with only `event_gps` and `output_dir` changed:
same image, `window: [-1800, 1800]`. On the drawing both searches use the same contour pieces; on the photo the unmodelled mode cuts its
own (`contours: adaptive`: longer pieces on straight runs, 38 against 68), so its score is measured against other contours. The figures are in `examples/<name>/segments/<hour>_<search>/`.

## Numbers

In brackets, the same recipe at random times (the control, about 0). *Likeness: median correlation of the data with each piece.
Score: correlation of the image with its contours.* The strongest trigger is the highest SNR among the pieces kept (modelled). The
unmodelled ridge map saturates at 4 (the network was trained on a capped target), so it no longer singles out an event.

| Example | Hour | Search | Pieces from H1, L1, V1 | Likeness | Score | Strongest |
|---|---|---|---|---|---|---|
| jhon_rod | GW170817 | unmodelled | 17, 10, 44 | 0.66 (-0.02) | 0.73 (0.02) | – |
| jhon_rod | GW170817 | modelled | 13, 21, 37 | 0.75 (0.01) | 0.73 (0.04) | SNR 107 |
| jhon_rod | GW170814 | unmodelled | 6, 13, 52 | 0.65 (-0.05) | 0.65 (-0.01) | – |
| jhon_rod | GW170814 | modelled | 11, 25, 35 | 0.76 (-0.04) | 0.71 (-0.02) | SNR 97 |
| jhon_rod | quiet | unmodelled | 14, 22, 35 | 0.63 (-0.03) | 0.68 (-0.04) | – |
| jhon_rod | quiet | modelled | 13, 35, 23 | 0.75 (-0.05) | 0.75 (-0.03) | SNR 33 |
| lying_figure_red | GW170817 | unmodelled | 4, 3, 31 | 0.51 (-0.05) | 0.45 (-0.03) | – |
| lying_figure_red | GW170817 | modelled | 21, 16, 31 | 0.73 (-0.09) | 0.63 (-0.03) | SNR 13 |
| lying_figure_red | GW170814 | unmodelled | 3, 4, 31 | 0.46 (-0.06) | 0.45 (-0.03) | – |
| lying_figure_red | GW170814 | modelled | 18, 19, 31 | 0.68 (-0.04) | 0.60 (-0.05) | SNR 9 |
| lying_figure_red | quiet | unmodelled | 3, 2, 33 | 0.46 (0.02) | 0.44 (0.05) | – |
| lying_figure_red | quiet | modelled | 7, 25, 36 | 0.68 (-0.06) | 0.65 (0.00) | SNR 10 |

A modelled run takes 35 to 45 s, an unmodelled one 75 to 115 s on CPU (the ridge network), plus 2 to 4 min the first time an hour's
Virgo data are downloaded from GWOSC.

- **The hour hardly matters.** Likeness and score change by a few hundredths from one hour to the next, the quiet hour included: the
  pictures are drawn with the noise's fluctuations, not with the events. An event or a glitch gives only a few very bright pieces (the
  strongest triggers).
- **On the drawing the two searches are close**: tied on the GW170817 hour (score 0.73), modelled ahead by 0.06 to 0.07 on the two others.
- **On the photo the unmodelled mode stays behind in every hour** (score 0.44 to 0.45, modelled 0.60 to 0.65), and most of its pieces still
  come from V1 (31 to 33 of 38). The photo's contours are long, nearly horizontal lines, and Virgo's spectrogram is full of such ridges,
  its spectral lines.

## The images

The output of each search, then its split by detector (H1 red, L1 green, V1 blue), unmodelled above, modelled below. Under it, every piece of the unmodelled search framed in the
colour of its detector (`pieces.png`); for the modelled mode, six templates with the data they matched (`templates.png`) and the time of
every trigger per detector (`timeline.png`).

### jhon_rod

=== "GW170817"

    <div class="side" markdown>
    <figure markdown>
    ![jhon_rod, GW170817, unmodelled](examples/jhon_rod/segments/gw170817_series/output_all.png){ .pixels loading=lazy }
    <figcaption>unmodelled</figcaption>
    </figure>
    <figure markdown>
    ![jhon_rod, GW170817, modelled](examples/jhon_rod/segments/gw170817_modelled/output_all.png){ .pixels loading=lazy }
    <figcaption>modelled</figcaption>
    </figure>
    </div>

    ![jhon_rod, GW170817, unmodelled by detector](examples/jhon_rod/segments/gw170817_series/channels.png){ loading=lazy }
    ![jhon_rod, GW170817, modelled by detector](examples/jhon_rod/segments/gw170817_modelled/channels.png){ loading=lazy }

    ??? "Pieces and detectors, unmodelled"
        ![jhon_rod, GW170817, unmodelled pieces](examples/jhon_rod/segments/gw170817_series/pieces.png){ loading=lazy }

    ??? "Templates and triggers, modelled"
        ![jhon_rod, GW170817, modelled templates](examples/jhon_rod/segments/gw170817_modelled/templates.png){ loading=lazy }
        ![jhon_rod, GW170817, modelled timeline](examples/jhon_rod/segments/gw170817_modelled/timeline.png){ loading=lazy }

=== "GW170814"

    <div class="side" markdown>
    <figure markdown>
    ![jhon_rod, GW170814, unmodelled](examples/jhon_rod/segments/gw170814_series/output_all.png){ .pixels loading=lazy }
    <figcaption>unmodelled</figcaption>
    </figure>
    <figure markdown>
    ![jhon_rod, GW170814, modelled](examples/jhon_rod/segments/gw170814_modelled/output_all.png){ .pixels loading=lazy }
    <figcaption>modelled</figcaption>
    </figure>
    </div>

    ![jhon_rod, GW170814, unmodelled by detector](examples/jhon_rod/segments/gw170814_series/channels.png){ loading=lazy }
    ![jhon_rod, GW170814, modelled by detector](examples/jhon_rod/segments/gw170814_modelled/channels.png){ loading=lazy }

    ??? "Pieces and detectors, unmodelled"
        ![jhon_rod, GW170814, unmodelled pieces](examples/jhon_rod/segments/gw170814_series/pieces.png){ loading=lazy }

    ??? "Templates and triggers, modelled"
        ![jhon_rod, GW170814, modelled templates](examples/jhon_rod/segments/gw170814_modelled/templates.png){ loading=lazy }
        ![jhon_rod, GW170814, modelled timeline](examples/jhon_rod/segments/gw170814_modelled/timeline.png){ loading=lazy }

=== "quiet"

    <div class="side" markdown>
    <figure markdown>
    ![jhon_rod, quiet hour, unmodelled](examples/jhon_rod/segments/quiet_series/output_all.png){ .pixels loading=lazy }
    <figcaption>unmodelled</figcaption>
    </figure>
    <figure markdown>
    ![jhon_rod, quiet hour, modelled](examples/jhon_rod/segments/quiet_modelled/output_all.png){ .pixels loading=lazy }
    <figcaption>modelled</figcaption>
    </figure>
    </div>

    ![jhon_rod, quiet hour, unmodelled by detector](examples/jhon_rod/segments/quiet_series/channels.png){ loading=lazy }
    ![jhon_rod, quiet hour, modelled by detector](examples/jhon_rod/segments/quiet_modelled/channels.png){ loading=lazy }

    ??? "Pieces and detectors, unmodelled"
        ![jhon_rod, quiet hour, unmodelled pieces](examples/jhon_rod/segments/quiet_series/pieces.png){ loading=lazy }

    ??? "Templates and triggers, modelled"
        ![jhon_rod, quiet hour, modelled templates](examples/jhon_rod/segments/quiet_modelled/templates.png){ loading=lazy }
        ![jhon_rod, quiet hour, modelled timeline](examples/jhon_rod/segments/quiet_modelled/timeline.png){ loading=lazy }

### lying_figure_red

=== "GW170817"

    <div class="side" markdown>
    <figure markdown>
    ![lying_figure_red, GW170817, unmodelled](examples/lying_figure_red/segments/gw170817_series/output_all.png){ .pixels loading=lazy }
    <figcaption>unmodelled</figcaption>
    </figure>
    <figure markdown>
    ![lying_figure_red, GW170817, modelled](examples/lying_figure_red/segments/gw170817_modelled/output_all.png){ .pixels loading=lazy }
    <figcaption>modelled</figcaption>
    </figure>
    </div>

    ![lying_figure_red, GW170817, unmodelled by detector](examples/lying_figure_red/segments/gw170817_series/channels.png){ loading=lazy }
    ![lying_figure_red, GW170817, modelled by detector](examples/lying_figure_red/segments/gw170817_modelled/channels.png){ loading=lazy }

    ??? "Pieces and detectors, unmodelled"
        ![lying_figure_red, GW170817, unmodelled pieces](examples/lying_figure_red/segments/gw170817_series/pieces.png){ loading=lazy }

    ??? "Templates and triggers, modelled"
        ![lying_figure_red, GW170817, modelled templates](examples/lying_figure_red/segments/gw170817_modelled/templates.png){ loading=lazy }
        ![lying_figure_red, GW170817, modelled timeline](examples/lying_figure_red/segments/gw170817_modelled/timeline.png){ loading=lazy }

=== "GW170814"

    <div class="side" markdown>
    <figure markdown>
    ![lying_figure_red, GW170814, unmodelled](examples/lying_figure_red/segments/gw170814_series/output_all.png){ .pixels loading=lazy }
    <figcaption>unmodelled</figcaption>
    </figure>
    <figure markdown>
    ![lying_figure_red, GW170814, modelled](examples/lying_figure_red/segments/gw170814_modelled/output_all.png){ .pixels loading=lazy }
    <figcaption>modelled</figcaption>
    </figure>
    </div>

    ![lying_figure_red, GW170814, unmodelled by detector](examples/lying_figure_red/segments/gw170814_series/channels.png){ loading=lazy }
    ![lying_figure_red, GW170814, modelled by detector](examples/lying_figure_red/segments/gw170814_modelled/channels.png){ loading=lazy }

    ??? "Pieces and detectors, unmodelled"
        ![lying_figure_red, GW170814, unmodelled pieces](examples/lying_figure_red/segments/gw170814_series/pieces.png){ loading=lazy }

    ??? "Templates and triggers, modelled"
        ![lying_figure_red, GW170814, modelled templates](examples/lying_figure_red/segments/gw170814_modelled/templates.png){ loading=lazy }
        ![lying_figure_red, GW170814, modelled timeline](examples/lying_figure_red/segments/gw170814_modelled/timeline.png){ loading=lazy }

=== "quiet"

    <div class="side" markdown>
    <figure markdown>
    ![lying_figure_red, quiet hour, unmodelled](examples/lying_figure_red/segments/quiet_series/output_all.png){ .pixels loading=lazy }
    <figcaption>unmodelled</figcaption>
    </figure>
    <figure markdown>
    ![lying_figure_red, quiet hour, modelled](examples/lying_figure_red/segments/quiet_modelled/output_all.png){ .pixels loading=lazy }
    <figcaption>modelled</figcaption>
    </figure>
    </div>

    ![lying_figure_red, quiet hour, unmodelled by detector](examples/lying_figure_red/segments/quiet_series/channels.png){ loading=lazy }
    ![lying_figure_red, quiet hour, modelled by detector](examples/lying_figure_red/segments/quiet_modelled/channels.png){ loading=lazy }

    ??? "Pieces and detectors, unmodelled"
        ![lying_figure_red, quiet hour, unmodelled pieces](examples/lying_figure_red/segments/quiet_series/pieces.png){ loading=lazy }

    ??? "Templates and triggers, modelled"
        ![lying_figure_red, quiet hour, modelled templates](examples/lying_figure_red/segments/quiet_modelled/templates.png){ loading=lazy }
        ![lying_figure_red, quiet hour, modelled timeline](examples/lying_figure_red/segments/quiet_modelled/timeline.png){ loading=lazy }
