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
| `only` | none | modelled only: `[start, end]` in seconds, the part of the clip to make now, see [below](#a-part-of-the-clip-first); `max_seconds` applies to it |

The options of the mode (`rearrange.unmodelled` or `rearrange.modelled`) apply to every frame. `ffmpeg` and `ffprobe` must be installed.

## How it works

1. **Once.** The frames are taken at `fps`; every detector's span is read, whitened and turned into a ridge map, as in the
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

## Contours chosen frame by frame

One setting rarely suits a whole clip: a title card, a landscape and a fight have different lines. In modelled mode,

```yaml
rearrange:
  mode: modelled
  modelled:
    contours: dynamic
```

chooses between [`subject` and `silhouette`](modelled/options.md#which-lines-are-searched-for) for every frame, before any data is read:

1. **Lines.** Both methods are run on every frame. Subtitles are taken out of them, but not the text of a title card. It takes a few seconds per frame at most, and the search uses the same lines.
2. **Score.** The lines are compared with the edges of the frame: are they on edges, along them, and are the edges covered? Two edge maps
   are used, DexiNed's and the colour contrast once the texture is smoothed out, and the lower result counts.
3. **Choice.** `subject` is the default. `silhouette` is taken where its score is higher by more than 0.15, for long enough: every change has
   a cost, so that one odd frame changes nothing.

`contours.png` shows the choice on 24 frames of the clip. It is written before the search starts: look at it, and stop the run if it is
wrong. `run.json` gives the method and both scores of every frame (`contours`, `contour_scores`). These scores compare lines with
the image; they are not the `score` of the result.

The rule was set by eye on two clips. For line drawings, use `contours: strokes`: `dynamic` does not try it.

## Subject and scenery apart

A person is often a few dozen pixels of a frame, too few for the spectrograms to draw. `contours: layers` gives the main subject a search
of its own (photos only):

1. **Shots.** The clip is cut where the picture changes at once. Everything below is fixed for a whole shot, so that the image does not shake.
2. **Closer.** A small subject is brought closer: the frame is cropped until the square around it fills 60 % of it.
3. **Two searches.** That square is searched on its own, at the full `pixels`; the rest of the frame is searched without the subject.
4. **Assembly.** The subject is put back in its place. Each pixel comes mostly from the search with the nearest line. The scenery's
   brightness is multiplied by `scenery_level` (0.5).

A shot without a clear subject, or filled by it, or shorter than half a second, is searched in one piece, with the lines of `dynamic`.

The two searches do not have the same scale of time and frequency: the image is a collage of two mosaics, not one mosaic with the same
axes from side to side. With data taken at random times, no figure appears, but the finer grain of the noise can show the square around
the subject. Expect about twice the time of `dynamic`. `run.json` gives, for every frame, `window` (the part of the frame shown) and `box`
(the subject's square in it), both as left, top, right, bottom fractions.

## Stopping and going on

Every finished frame is kept in `output_dir/partial_<settings>/` until the videos are written. After an interruption (Ctrl-C, a crash, the
computer turned off), run the same command again: it goes on from the frames already done, and the result is the one a run in one go
would have given. If the clip or an option that changes the images has changed, the name of the folder changes too and the run starts
from the first frame; the old folder is left there, to delete by hand.

In modelled mode, when a search fails its 8 frames are searched one by one. If some still fail, the others are finished first and the
command ends with the list; run again, it retries only those.

### A part of the clip first

`only: [35, 50]` makes these seconds of a long clip. The shots and the contours are still chosen over the whole clip, so that every frame is
the one the whole video will have. The outputs carry the part in their names (`output_35-50s.mp4`, `run_35-50s.json`), and the frames stay in
`partial_<settings>/`. If the result is right, remove `only` (and raise `max_seconds`), and run the command again: only the other frames are
searched. Do not change, move or replace the clip in between, nor an option that changes the images. The folder of frames is removed once
the whole video is written.

## Outputs

| Name | What it is |
|---|---|
| `video` | `output.mp4`, the clip rebuilt |
| `side_by_side` | `side_by_side.mp4`, the input as used on the left, the result on the right |
| `contours` | `contours.png`, with `contours: dynamic` or `layers`: the lines chosen on 24 frames |
| always | `run.json`: per frame, the pieces, the share of them that kept their data (`reused`) and the `score` |

Switch one off with `--skip` or under `outputs:`, as for the other commands.
