# Video

A clip is rebuilt frame by frame by the [unmodelled mode](unmodelled.md). The data are read and ridge-filtered once for the whole clip, and
a piece of contour that barely moves keeps its data from one frame to the next, so the video does not flicker.

```bash
GWarhol video CONFIG
```

The config is an unmodelled or a [modelled](modelled/index.md) one with `input.video` in place of `input.image`, and an optional `video`
block:

```yaml
name: my_clip
input:
  video: examples/my_clip/clip.mp4     # any format ffmpeg reads
  kind: photo                          # photo | drawing, as for an image
output_dir: examples/my_clip/output
data:
  detectors: [H1, L1, V1]
  source: event
  event_gps: 1187008882.43
  window: [-1800, 1800]
transform:
  frange: [35, 300]
  pixels: 128
rearrange:
  mode: unmodelled
video:
  fps: 15
```

| Option | Default | Meaning |
|---|---|---|
| `fps` | `15` | frames taken per second of the clip |
| `max_seconds` | `20` | longest clip accepted; a longer one is refused before any data is read |
| `keep_px` | `1.5` | unmodelled only: a piece keeps the previous frame's data while its track lies within this mean distance of where those data are, in pixels |

The options of the mode (`rearrange.unmodelled` or `rearrange.modelled`) apply to every frame. `ffmpeg` and `ffprobe` must be installed.

## How it works

1. **Once.** The frames are taken at `fps`; every detector's span is read, whitened and put through the Sato filter, as in the
   unmodelled mode.
2. **Every frame.** The frame's lines are cut into pieces. A piece close to one of the previous frame's keeps its data, moved in time to
   follow it; a piece that moved more than `keep_px` in frequency, or that is new, is searched for as in the unmodelled mode.
3. **Frames without lines** (black, fades) repeat the previous image.

With `mode: modelled` the frames go 8 at a time through one matched-filter search (`main_batch`, see
[Many images at once](modelled/batch.md)). Each frame is searched on its own: there is no continuity, so the noise changes from one frame
to the next, and it is several times slower.

The time of the first frame is printed with the expected total. With a drawing, about 1 s per frame once the data are read.

## Outputs

| Name | What it is |
|---|---|
| `video` | `output.mp4`, the clip rebuilt |
| `side_by_side` | `side_by_side.mp4`, the input as used on the left, the result on the right |
| always | `run.json`: per frame, the pieces, the share of them that kept their data (`reused`) and the `score` |

Switch one off with `--skip` or under `outputs:`, as for the other commands.
