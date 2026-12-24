# Modelled mode: outputs

Everything is written to `output_dir`. Each name below can be [switched off](../reference/configuration.md#outputs). The file has the name
of the output, except for `sound`.

| Name | What it shows |
|---|---|
| `output`, `output_all`, `channels` | the image: detectors in colour, summed, one by one |
| `target` | the input image as used |
| `control` | the same recipe at random times |
| `summary` | everything side by side |
| [`reconstruction`](#reconstruction-and-growth) (GIF) | the image built trigger by trigger |
| [`growth`](#reconstruction-and-growth) (GIF) | the same search on more and more data |
| [`quality`](#quality) | each piece coloured by the likeness of the data to its template |
| [`templates`](#templates), [`bank`](#bank) | six templates, from the contour to the data; all of them |
| [`waveforms`](#waveforms) | every template of the bank, one by one |
| [`match`](#match) | the match between templates |
| [`timeline`](#timeline) | when the triggers are |
| [`fits`](#fits) | whitened data, fitted template and residual |
| [`chisq`](#chisq) | SNR against chi-squared |
| [`qq`](#qq) | SNR of the triggers against what Gaussian noise gives |
| [`sound`](#sound) | `templates.wav` and `data.wav` |
| always | [`run.json`](#runjson), and `search/`: the bank, the triggers and the logs |

All the figures below come from `examples/jhon_rod/config_modelled.yaml`.

## The picture

### `reconstruction` and `growth`

<div class="side" markdown>
<figure markdown>
![reconstruction](../examples/jhon_rod/output_modelled/reconstruction.gif){ loading=lazy }
<figcaption>reconstruction: the trigger, then the image so far</figcaption>
</figure>
<figure markdown>
![growth](../examples/jhon_rod/output_modelled/growth.gif){ loading=lazy }
<figcaption>growth: from 2 min to 1 h of data</figcaption>
</figure>
</div>

### `quality`

Left: the pieces at their place, coloured by likeness, the correlation of the data's spectrogram with the template's own. Right: the image.
It shows which lines the data did not give.

![quality](../examples/jhon_rod/output_modelled/quality.png){ loading=lazy }

## The templates

### `templates`

Six templates, one per column. From top to bottom: the piece of contour, its whitened waveform, its spectrogram, and the data at its
trigger, framed in the colour of the detector.

![templates](../examples/jhon_rod/output_modelled/templates.png){ loading=lazy }

### `bank`

Left: the spectrograms of all the templates together, without noise. Right: the SNR of each piece's trigger against its likeness.

![bank](../examples/jhon_rod/output_modelled/bank.png){ loading=lazy }

### `waveforms`

Each template of the bank: its whitened waveform and its piece of contour, coloured by frequency.

??? example "All the templates of jhon_rod"

    ![waveforms](../examples/jhon_rod/output_modelled/waveforms.png){ loading=lazy }

### `match`

Left: the match of every pair of templates. Right: the match between neighbours along a contour. Too low, there are gaps in the bank; too
high, templates are redundant.

![match](../examples/jhon_rod/output_modelled/match.png){ loading=lazy }

## The search

### `timeline`

When the triggers of the image are, per detector. A larger disc has a higher SNR. A number counts the pieces found at the same moment.

![timeline](../examples/jhon_rod/output_modelled/timeline.png){ loading=lazy }

### `fits`

The whitened data (grey) with the fitted template (red), and below what is left once it is removed.

![fits](../examples/jhon_rod/output_modelled/fits.png){ loading=lazy }

### `chisq`

All the triggers (grey) and those of the image (in colour). The dashed lines join points of equal reweighted SNR.

![chisq](../examples/jhon_rod/output_modelled/chisq.png){ loading=lazy }

The follow-up can keep a loud glitch with a poor chi-squared if its spectrogram looks like the template. Here, these are the L1 points at
high SNR.

### `qq`

The SNR of the triggers against the SNR expected in Gaussian noise, before and after the correction for the varying noise level. Points
above the dashed line are louder than Gaussian noise.

![qq](../examples/jhon_rod/output_modelled/qq.png){ loading=lazy }

## `sound`

The pieces heard one after the other along the contours, best with headphones: first the templates, then the data at their triggers.

<figure>
<figcaption>templates.wav</figcaption>
<audio controls preload="none" src="../examples/jhon_rod/output_modelled/templates.wav"></audio>
<figcaption>data.wav</figcaption>
<audio controls preload="none" src="../examples/jhon_rod/output_modelled/data.wav"></audio>
</figure>

## `run.json`

| Key | Content |
|---|---|
| `config` | the settings, defaults included |
| `sources` | where each detector's strain came from |
| `templates` | number of templates in the bank |
| `score` | correlation of the image with its contours, then the same for the control (about 0) |
| `likeness` | median likeness of the triggers, then at random times |
| `triggers` | for each piece: detector, GPS time, SNR, chi-squared, template and likeness |
| `growth` | seconds of data, number of pieces and score of each image of `growth.gif` |

Compare the `score` of two runs only if they have the same contours and the same `pixels`. For jhon_rod it is 0.73, and 0.04 for the
control.

The GPS time of a trigger is that of the centre of its piece, at the column `column` of the image.
