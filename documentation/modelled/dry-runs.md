# Dry runs

Two ways to stop early and check the settings before the search. Neither reads any strain, and both take seconds. The figures go to
`output_dir/dry_run/`.

## Check the lines

```bash
GWarhol modelled examples/jhon_rod/config_modelled.yaml --dry-run contours
```

This stops once the lines are extracted and writes `contours.png`: the image as cropped, the lines kept, numbered from the strongest, and
for a photo the edge map with the subject's outline.

| In `contours.png` | Change |
|---|---|
| a line is missing but shows in the edge map | a lower `edge_level` or `separation` |
| a line is missing because it is outside the subject's outline | `subject_only: false` |
| a head is cut off | another `crop`. It may go beyond the image, which is then padded in black |
| `max_curves reached` is printed | a higher `max_curves`, if the lines dropped matter |

## Check the templates

```bash
GWarhol modelled examples/jhon_rod/config_modelled.yaml --dry-run templates
```

This stops just before `pycbc_inspiral`. It writes `contours.png` as above, and:

| File | What it shows |
|---|---|
| `ideal.png` | all the templates together, without noise: the best image the data could give |
| `templates.png` | six of the templates |
| `waveforms.png` | every template, with the contour numbers of `contours.png` |
| `match.png` | the match between templates: gaps and redundancy of the bank |
| `bank.hdf` | the template bank |

If `ideal.png` is not readable, the final image will not be either. Fix it first: more pixels, a narrower `frange`, or a `crop` closer to
the subject.
