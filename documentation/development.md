# Development

## Layout

| Path | Content |
|---|---|
| `gwarhol/_cli/` | the command: `core.py` for the shared options, one file per subcommand |
| `gwarhol/config.py` | loads and checks the YAML; the defaults (`STRUCTURES`, `UNMODELLED`, `MODELLED`) and the names of the outputs (`OUTPUTS`) |
| `gwarhol/data.py`, `image.py`, `contours.py` | the strain, the input image, its lines |
| `gwarhol/rearrange.py` | the structures pipeline, with `qtransform.py`, `structures.py`, `solve.py`, `report.py` and `animate.py` |
| `gwarhol/series.py` | the unmodelled mode, which reuses the helpers of the modelled pipeline without changing them |
| `gwarhol/modelled.py` | the modelled pipeline, with `approximant.py` and `modelled_figures.py` |
| `gwarhol/video.py` | the clips, with `dynamic.py` for the contours chosen frame by frame and `layers.py` for the subject and the scenery searched apart |
| `gwarhol/checks.py` | the self-checks |
| `examples/` | the configs of the examples and their tracked outputs |
| `documentation/`, `mkdocs.yml` | this site |

## Conventions

- Source and target are float32 arrays `(3, n, n)` in [0, 1], with **row 0 at the bottom**, the lowest frequency. They are flipped only when
  an image is loaded or drawn.
- A permutation is flat: `perm[q] = p` puts the source pixel `p` at the target pixel `q`. There is always one per channel; `joint` repeats
  the same one three times.
- With the method `chunk`, one pixel is 0.25 s (`DT`).

## Checks

There is no pytest: the checks are the functions `check_<name>` of `gwarhol/checks.py`.

```bash
python -m gwarhol.checks                  # all, about 2 min
python -m gwarhol.checks joint exif       # only these two
```

- The run stops at the first failure.
- `local_data` needs the local frames, and `outputs` an earlier run in `results/`. Without them, name the checks to run.
- To run several processes at once, give each its own `TMPDIR`: some checks write files with the same names.

To add a check, write a function `check_<name>`: it is found by its name.

## Adding an output

1. Add its name to `OUTPUTS` in `gwarhol/config.py`. `--skip`, `--help` and the YAML's `outputs` then know it.
2. Write it, if it is on, in `report.write` (structures), `series.write` (unmodelled) or `modelled_figures.write` (modelled).
3. Add it to the table of outputs of its mode in this documentation.

## This documentation

```bash
pip install -e ".[docs]"
```

```bash
zensical serve
```

The site is built by [Zensical](https://zensical.org), which reads `mkdocs.yml`. Its address is printed,
and it is rebuilt when a page changes. Before you commit, build it as strictly as it can be, so that a broken link is an error:

```bash
zensical build --strict
```

GitHub runs the same build on every pull request, and publishes the site at
<https://thomasbastro.github.io/GWarhol/> on every push to `main` (`.github/workflows/docs.yml`).

- The pages are in `documentation/`, not in `docs/`, which git ignores.
- Figures are not copied: `documentation/examples/` holds one symbolic link per figure shown. To show a new one, from the root of the
  repository:

    ```bash
    ln -s ../../../../examples/jhon_rod/output_deform/source.png documentation/examples/jhon_rod/output_deform/source.png
    ```

    Link only files tracked by git, never a whole folder: `examples/` can hold local pictures of people.
- The example configs are included from their files, and the API pages are made from the docstrings. Both follow the code by themselves. The
  tables of options do not.
