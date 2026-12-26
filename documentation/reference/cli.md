# Command line

```bash
GWarhol [--version] [--help] COMMAND CONFIG [OPTIONS]
```

`python -m gwarhol` is the same command. Run it from the root of the repository if the paths in your config are relative to it.

## `GWarhol structure`

```bash
GWarhol structure CONFIG [--skip OUTPUT]...
```

Moves the Q-transform's pixels to form the image. For the modes `structures`, `per_channel` and `joint`.

| Argument | Meaning |
|---|---|
| `CONFIG` | YAML file of the run |
| `--skip OUTPUT` | output not to write; repeat it for several. Names in [Outputs](../structures/outputs.md) |

## `GWarhol unmodelled`

```bash
GWarhol unmodelled CONFIG [--skip OUTPUT]...
```

Searches the data for the image without a signal model. For the mode `unmodelled`.

| Argument | Meaning |
|---|---|
| `CONFIG` | YAML file of the run |
| `--skip OUTPUT` | output not to write; repeat it for several. Names in [Outputs](../unmodelled.md#outputs) |

## `GWarhol video`

```bash
GWarhol video CONFIG [--skip OUTPUT]...
```

Rebuilds a clip (`input.video`) frame by frame with the unmodelled or the modelled mode. Run again after an interruption, it goes on
from the frames already done. See [Video](../video.md).

## `GWarhol modelled`

```bash
GWarhol modelled CONFIG [--skip OUTPUT]... [--dry-run contours|templates]
```

Searches the data for the image.

| Argument | Meaning |
|---|---|
| `CONFIG` | YAML file of the run |
| `--skip OUTPUT` | output not to write; repeat it for several. Names in [Outputs](../modelled/outputs.md) |
| `--dry-run contours` | stop once the image's lines are extracted |
| `--dry-run templates` | stop just before `pycbc_inspiral` |

See [Dry runs](../modelled/dry-runs.md).

## Examples

```bash
GWarhol modelled examples/jhon_rod/config_modelled.yaml --skip growth --skip sound
```

A config whose mode belongs to the other command is refused, with the command to use. So is an unknown output name.

## Shell completion

```bash
GWarhol --install-completion
```
