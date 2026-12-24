# Structures mode: outputs

These are the outputs of the method `chunk`; those of `series` are on [its page](series.md#outputs). Everything is written to `output_dir`. Each name below can be [switched off](../reference/configuration.md#outputs).

| Name | File | What it shows |
|---|---|---|
| `output` | `output_*.png` | the image |
| `animation` | `anim_*.gif` | the pixels flying from the Q-transform to the image |
| `permutations` | `perms_*.npz` | the permutations, one per channel |
| `channels` | `channels_*.png` | the input, then each detector's channel in the colour it takes |
| `source` | `source.png` | the Q-transform |
| `target` | `target.png` | the input image as used |
| `summary` | `summary.png` | target, Q-transform with its axes and the structures outlined, results |
| always | `run.json` | the settings and the numbers of the run |

The first four are written once per value of `lambda`: the `*` is `lambda0`, `lambda0.001`…

## `channels`

What each detector brings to the image:

![channels of jhon_rod](../examples/jhon_rod/output_deform/channels_lambda0.png)

## `permutations`

Arrays `arr_0`, `arr_1`, `arr_2`, for red, green and blue. `perm[q] = p` puts the source pixel `p` at the target pixel `q`. Indices are flat,
and **row 0 is the bottom of the image**, the lowest frequency.

```python
import numpy as np

perms = np.load("examples/jhon_rod/output_deform/perms_lambda0.npz")
red = perms["arr_0"]
assert (np.sort(red) == np.arange(red.size)).all()     # every pixel is used exactly once
```

## `run.json`

| Key | Content |
|---|---|
| `config` | the settings, defaults included |
| `sources` | where each detector's strain came from |
| `window_gps`, `event_gps` | GPS times of the window and of the event |
| `structures` | each structure found: its kind, size and significance, and where it went |
| `results` | per `lambda`, the numbers below |

| Result | Meaning |
|---|---|
| `r` | fidelity: correlation of the image with the target, both blurred by 2 px (as seen from afar) |
| `mean_move_px` | mean distance travelled by a pixel |
| `share_at_radius_cap` | with `lambda` > 0, share of the pixels stopped by the limit on the moves. If it is not small, the limit matters |
