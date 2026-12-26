<p align="center"><img src="docs/logo.png" width="100%" alt="GWarhol logo"></p>

# GWarhol

Pop-art pictures made of gravitational-wave data. GWarhol rebuilds an input image (a photo or a drawing) from the spectrograms of up
to three detectors, one per colour: **H1 → red, L1 → green, V1 → blue**.

**Documentation: <https://thomasbastro.github.io/GWarhol/>**

<p align="center">
  <img src="examples/jhon_rod/output_series/reconstruction.gif" width="48%" alt="jhon_rod, unmodelled mode">
  <img src="examples/jhon_rod/output_modelled/reconstruction.gif" width="48%" alt="jhon_rod, modelled mode">
</p>
<p align="center"><em>The same drawing in one hour of public data around GW170817. Left: unmodelled mode (no signal
model). Right: modelled mode (matched filter).</em></p>

## Quick start

```bash
pip install -e .
GWarhol unmodelled examples/jhon_rod/config_series.yaml   # unmodelled mode
GWarhol video CONFIG                                      # a clip rebuilt frame by frame (input.video)
GWarhol modelled examples/jhon_rod/config_modelled.yaml   # modelled mode
GWarhol structure examples/jhon_rod/config_deform.yaml    # structures mode, method chunk
```

Run it from the root of the repository. Each run reads one YAML file and writes its images, GIFs and `run.json` to the file's
`output_dir` (for the examples, their tracked output folders). The first run downloads the strain from [GWOSC](https://gwosc.org)
and, for a photo, the weights of two networks; both are then cached. `GWarhol --help` lists the options, and
`python -m gwarhol.checks` runs the self-checks.

## What it does

- **Unmodelled mode** (`GWarhol unmodelled`): the image's lines are cut into short pieces, and each piece is
  searched for in a whole span of data (one hour in the examples), without a signal model, among the ridges of the spectrograms
  (found by a small network trained on public data; the Sato filter as an option). The picture is the mosaic of the spectrograms where the pieces were found.
  [More](https://thomasbastro.github.io/GWarhol/unmodelled/)
- **Modelled mode**: the same pieces become the templates of a PyCBC matched-filter search (`pycbc_inspiral`), and the picture is the
  mosaic at the best triggers. [More](https://thomasbastro.github.io/GWarhol/modelled/)
- **Structures mode, method chunk** (the default): 32 s around an event are rebuilt into the image, every pixel of the Q-transforms
  moved exactly once; the chirp and the glitches are kept whole and bent along the image's lines.
  [More](https://thomasbastro.github.io/GWarhol/structures/)

The searches also write the same recipe applied at random times (`control.png`), to show how much of the picture the data give.
