# Video

A clip is rebuilt frame by frame, by the [unmodelled mode](unmodelled.md) or the [modelled mode](modelled/index.md). In unmodelled mode the data are read and ridge-filtered once for the whole clip, and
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
| `searches` | `2` | modelled only: searches of 8 frames run at once, each of one process per detector; lower it if memory is short |

The options of the mode (`rearrange.unmodelled` or `rearrange.modelled`) apply to every frame. `ffmpeg` and `ffprobe` must be installed.

## How it works

1. **Once.** The frames are taken at `fps`; every detector's span is read, whitened and put through the Sato filter, as in the
   unmodelled mode.
2. **Every frame.** The frame's lines are cut into pieces. A piece close to one of the previous frame's keeps its data, moved in time to
   follow it; a piece that moved more than `keep_px` in frequency, or that is new, is searched for as in the unmodelled mode.
3. **Frames without lines** (black, fades) repeat the previous image.
4. **At the end.** One brightness factor for the whole clip brings its images to white: a factor per frame would flicker.

With `mode: modelled` the frames go 8 at a time through one matched-filter search (`main_batch`, see
[Many images at once](modelled/batch.md)). Each frame is searched on its own: there is no continuity, so the noise changes from one frame
to the next, and it is several times slower. `searches` of them run at once.

The time per frame is printed after the first ones, with the expected total. On an M5, for one hour of three detectors and a
black and white clip of about 110 pieces per frame: 2 to 3 s per frame in unmodelled mode once the data are read, 9 s in modelled mode
(14 s with `searches: 1`).

## Stopping and going on

Every finished frame is kept in `output_dir/partial_<settings>/` until the videos are written. After an interruption (Ctrl-C, a crash, the
computer turned off), run the same command again: it goes on from the frames already done, and the result is the one a run in one go
would have given. If the clip or an option that changes the images has changed, the name of the folder changes too and the run starts
from the first frame; the old folder is left there, to delete by hand.

In modelled mode, when a search fails its 8 frames are searched one by one. If some still fail, the others are finished first and the
command ends with the list; run again, it retries only those.

## Outputs

| Name | What it is |
|---|---|
| `video` | `output.mp4`, the clip rebuilt |
| `side_by_side` | `side_by_side.mp4`, the input as used on the left, the result on the right |
| always | `run.json`: per frame, the pieces, the share of them that kept their data (`reused`) and the `score` |

Switch one off with `--skip` or under `outputs:`, as for the other commands.
