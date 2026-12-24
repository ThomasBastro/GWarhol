# Installation

GWarhol needs Python 3.10 or later. There is nothing to compile.

```bash
git clone https://github.com/ThomasBastro/GWarhol.git
cd GWarhol
pip install -e .
```

This installs the `GWarhol` command and its dependencies, among them GWpy, PyCBC, PyTorch and ONNX Runtime. A dedicated environment is a
good idea.

```bash
GWarhol --version
GWarhol --help
```

`python -m gwarhol` is the same command.

!!! warning "Run it from the root of the repository"

    The image paths in the example configs are relative to it.

## What is downloaded, and when

| What | When | Kept in |
|---|---|---|
| Strain from [GWOSC](https://gwosc.org) | first run on a stretch of data (a few minutes) | `data/gwosc_cache` |
| U²-Net weights, about 176 MB | first run that needs the lines of a photo | `data/models` |
| DexiNed weights, about 135 MB | same | PyTorch's own cache |

Later runs read these files again. See [Data and networks](../reference/data.md).

## Check the installation

```bash
python -m gwarhol.checks image config_structures structures_quiet cli
```

These take a few seconds and need neither data nor networks. The [full list of checks](../development.md#checks) takes about 2 minutes, and part of it needs
downloads or local data.
