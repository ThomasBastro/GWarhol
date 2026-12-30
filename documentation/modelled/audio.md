# A sound as the input

```bash
GWarhol modelled examples/ode_to_joy/config_audio.yaml --dry-run templates   # the sound becomes templates, and these a sound again
GWarhol modelled examples/ode_to_joy/config_audio.yaml                       # the search, and the sound made of the data
```

A sound needs no network to find its lines. Its partials (the fundamental and harmonics of each note) are followed in the spectrogram and
take the place of the image's contours. They are then cut into pieces of `piece_px` pixels, as contours are.

Cutting along both frequency and time keeps each template to about one time-frequency tile. A slice of the whole sound would share the
SNR of its trigger between all the harmonics, and each would be lost in the noise.

Attacks (drums, consonants, the start of a note) have no pitch to follow. They are told apart from the steady sound by median filters of the
spectrogram, and each becomes a vertical line: a click at the frequencies it holds, cut into pieces in the same way.
`examples/drums/config_audio.yaml` is made mostly of them.

## From the triggers to a sound

The search and the choice of the triggers are those of an image. The sound is then a mosaic, as the image is: every point of the
time-frequency plane takes the whitened data of the nearest pieces, on the same tone curve (`blend_px`, `gamma`).

- No filter follows the melody. Where the data do not hold it, only noise is heard.
- `control.wav` is the same recipe at random times, on the same scale. If the melody is heard there, it does not come from the data.
- Each trigger's data are turned by one phase, so that neighbours along a partial add up. Nothing else is done to them.
- The loudness of the sound is not given back, unless [`loudness`](#loudness) asks for it.

## `input`

| Option | Default | Meaning |
|---|---|---|
| `audio` | required | the sound, in any format `ffmpeg` reads (wav, mp3, ...). `ffmpeg` must be installed |
| `start` | `0` | first second used |
| `duration` | `null` | seconds used; `null` goes to the end |
| `transpose` | `0` | semitones, to bring the sound into the detectors' band: `0`, `-12`, `-24` or `-36`. Undone in the sounds written, without moving the attacks |
| `attacks` | `8` | most attacks kept per second of sound, the strongest first; `0` for none |
| `loudness` | `none` | what of the sound's loudness is given to the data: `none`, `overall` or `partials`, [see below](#loudness) |

`transform.frange` is the band of the templates, 921 Hz at most. With `transpose: -24` it holds sounds four times higher.

In `rearrange.modelled`, `max_curves` is the number of partials kept per 4 s of sound, `min_curve` the shortest one in pixels of `dt` seconds.
`gamma: 3` darkens the noise more than the default, made for images, and suits a sound better.

A voice needs more partials than a melody: try `max_curves: 400`.

An attack over the whole band takes about 30 pieces, as many as a second and a half of melody: with `attacks: 0` the bank of the Ode to Joy is
4 times smaller, for nearly the same sound.

### Loudness

`overall` gives the data the level of the sound in time, the same for all frequencies. `partials` gives the data around every partial and attack
its own level. Both are applied to `control.wav` too, and both cheat: the control then holds part of the sound without any search.
Correlation of the spectrogram with the sound's, output / control:

| `loudness` | Ode to Joy | A voice |
|---|---|---|
| `none` | 0.38 / 0.00 | 0.46 / 0.03 |
| `overall` | 0.40 / 0.08 | 0.58 / 0.31 |
| `partials` | 0.57 / 0.27 | 0.70 / 0.54 |

With `partials`, a voice is about as intelligible in the control as in the output: it comes from the loudness, not from the data.
Keep `none` for a sound that comes from the data.

## Files in `output_dir`

| File | What it is |
|---|---|
| `output.wav`, `control.wav` | the data at the triggers, and at random times |
| `source.wav`, `resynthesis.wav` | the sound in the band, and rebuilt from the templates alone |
| `summary.png` | the spectrograms of these four |
| `timeline.png`, `waveforms.png`, `match.png`, `run.json` | as for an image, see [Outputs](outputs.md). `score` is the correlation of the spectrogram with the sound's, then the control's |

`--skip` takes `output`, `control`, `summary`, `timeline`, `waveforms` and `match`; the other names have no effect here.

## Files in `output_dir/dry_run`

| File | What it is |
|---|---|
| `source.wav` | the sound, limited to the band: the best that can be hoped for |
| `partials.png` | its spectrogram, the partials kept (coloured) and the attacks (white), and the spectrogram of the resynthesis |
| `resynthesis.wav` | the sound rebuilt from the templates alone, with the loudness of each partial and attack |
| `waveforms.png`, `match.png`, `bank.hdf` | as for an image, see [Dry runs](dry-runs.md) |

`--dry-run contours` writes the first two only, without the resynthesis in the figure. If the sound is not recognisable in
`resynthesis.wav`, it will not be in the data either.

A long noise (a snare's tail, an *s*) becomes a few clicks and some false partials: its rhythm comes through better than its timbre.
