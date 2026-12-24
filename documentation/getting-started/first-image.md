# First image

## Run an example

Each run is described by one YAML file and writes to the `output_dir` it names.

=== "Structures mode"

    ```bash
    GWarhol structure examples/jhon_rod/config_deform.yaml
    ```

    About 10 s once the strain is cached. The image is `output_lambda0.png`; `summary.png` puts the target, the data and the result side by
    side.

=== "Modelled mode"

    ```bash
    GWarhol modelled examples/jhon_rod/config_modelled.yaml
    ```

    About 1 min once the strain is cached (one hour of three detectors). The image is `output.png`; `summary.png` compares it with the same
    recipe at random times.

!!! warning

    The outputs of the examples are tracked by git, and running an example overwrites them. Copy the config and change `output_dir` to keep
    them as they are.

## Use your own picture

Save this as `my_image.yaml` at the root of the repository, with the path of your picture:

```yaml
name: my_image
input:
  image: my_image.png
  kind: photo                  # (1)!
output_dir: results/my_image
data:
  detectors: [H1, L1, V1]      # (2)!
  source: event
  event_gps: 1187008882.43     # GW170817
  window: [-28, 4]             # (3)!
transform:
  q: 64
  frange: [35, 512]
  pixels: 128
rearrange:
  mode: structures
```

1.  `photo` keeps the colours and crops to a centred square; `drawing` makes the strokes bright and pads to a square.
2.  In order: red, green, blue.
3.  Seconds around the event. In structures mode it must span `pixels` × 0.25 s, so 32 s here.

```bash
GWarhol structure my_image.yaml
```

For the modelled mode, change three blocks:

```yaml
data:
  detectors: [H1, L1, V1]
  source: event
  event_gps: 1187008882.43
  window: [-1800, 1800]        # any length: more data, more chances to find each line
transform:
  q: auto
  frange: [35, 300]
  pixels: 128
rearrange:
  mode: modelled
```

Look at the lines it will search for before you start the search. This reads no strain and takes seconds:

```bash
GWarhol modelled my_image.yaml --dry-run contours
```

## Which pictures work

- **Drawings**: clear strokes on a plain background, or on a transparent one (`fill` sets its colour).
- **Photos**: one main subject that stands out from the background. In modelled mode, crop portraits so that the face fills the image
  ([`input.crop`](../reference/configuration.md#input)).
- **Black and white shapes** (silhouettes, logos): in modelled mode, use
  [`contours: silhouette`](../modelled/options.md#which-lines-are-searched-for).
