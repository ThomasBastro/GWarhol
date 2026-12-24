# Common settings

A run is one YAML file. These blocks are the same in both modes; `transform` and `rearrange` are described with each mode
([structures](../structures/options.md), [modelled](../modelled/options.md)).

```yaml
name: jhon_rod
input: ...
output_dir: examples/jhon_rod/output_deform
data: ...
transform: ...
rearrange: ...
outputs: ...                   # optional
```

`output_dir` is created if needed. Files left there by an earlier run are not deleted.

## `input`

| Option | Default | Meaning |
|---|---|---|
| `image` | required | path of the picture |
| `kind` | required | `photo` or `drawing` |
| `fill` | `white` | colour given to transparent pixels, and to the padding of a drawing: `white` or `black` |
| `crop` | whole image | modelled mode and method `series`: part of the image used, `[left, top, right, bottom]` as fractions |

- **`photo`**: colours kept, cropped to a centred square, contrast stretched between the 1st and 99th percentiles.
- **`drawing`**: padded to a square, so the whole drawing is kept. Strokes are made bright whatever their colour, in all three channels.

```yaml
input:
  image: portrait.jpg
  kind: photo
  crop: [0.2, 0, 0.8, 0.9]
```

## `data`

| Option | Meaning |
|---|---|
| `detectors` | up to three, taken as red, green and blue in this order. With fewer, the other channels stay empty |
| `source` | `event` or `interval` |
| `event_gps`, `window` | with `event`: a GPS time, and the seconds `[before, after]` around it |
| `interval` | with `interval`: `[gps0, gps1]` |
| `mdc` | structures mode, method `chunk`: [mock data](data.md#einstein-telescope-mock-data) in place of the detectors' |

=== "Around an event"

    ```yaml
    data:
      detectors: [H1, L1, V1]
      source: event
      event_gps: 1187008882.43
      window: [-28, 4]
    ```

=== "An interval"

    ```yaml
    data:
      detectors: [H1, L1]
      source: interval
      interval: [1187008800, 1187009000]
    ```

The data are used differently:

| | Structures mode, `chunk` | Structures mode, `series`; modelled mode |
|---|---|---|
| `event` | the window is the source image: it must span `pixels` × 0.25 s | the window is the data searched, of any length |
| `interval` | the window of the interval that gives the best fidelity is used | the interval is the data searched |

## `outputs`

Every output is written by default. Switch some off in the YAML:

```yaml
outputs:
  animation: false
```

or for one run, on top of those of the YAML:

```bash
GWarhol modelled examples/jhon_rod/config_modelled.yaml --skip growth --skip sound
```

The names are listed per mode ([structures](../structures/outputs.md), [series](../structures/series.md#outputs), [modelled](../modelled/outputs.md)) and by `--help`. `run.json` is
always written.
