# Many images at once

For the frames of a video, or any set of pictures, `main_batch` searches all the images together: the data are read and conditioned once.
There is no command for it, only a Python function.

```python
from pathlib import Path

from gwarhol.config import load_config
from gwarhol.modelled import main_batch

if __name__ == "__main__":
    cfg = load_config("my_image.yaml", "modelled")
    paths = sorted(str(p) for p in Path("frames").glob("*.png"))
    skipped = main_batch(cfg, paths)
    print("without a contour:", skipped)
```

- Every image takes the options of the config; its `input.image` is not used.
- Each is written to `output_dir/<file name without extension>/`, with all the outputs that are on. Two files with the same name overwrite
  each other.
- `main_batch(cfg, paths, curves)` takes the lines of every image as given instead of looking for them.
- The triggers of an image are those it would have alone.
- Images without a contour are skipped, and their paths returned.

Switch off the outputs you do not need: the figures and the animations are made for every image.

```yaml
outputs:
  reconstruction: false
  growth: false
  waveforms: false
  sound: false
```

On an M5, two processes of 8 images each take about 8 s per image.
