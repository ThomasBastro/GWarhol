from enum import Enum
from importlib.metadata import version as installed
from pathlib import Path
from typing import Annotated
import typer
from gwarhol.config import OUTPUTS, load_config

app = typer.Typer(pretty_exceptions_show_locals=False, no_args_is_help=True,
                  help="Pop-art pictures made of gravitational-wave data. Each run is described by a YAML file.")
Config = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="YAML file of the run.", show_default=False)]


def skip_option(command):
    """Type of --skip for a command: only its own outputs are accepted, and listed by --help."""
    names = Enum(f"{command.capitalize()}Output", {x: x for x in OUTPUTS[command]}, type=str)
    return Annotated[list[names], typer.Option("--skip", help="Output not to write; repeat for several. Adds to those switched off "
                                               "under outputs: in the YAML.", show_default=False)]


def load(path, command, skip):
    """The run's settings, a mistake in them shown as a usage error."""
    try:
        cfg = load_config(path, command)
    except (ValueError, KeyError) as e:
        raise typer.BadParameter(f"missing setting {e}" if isinstance(e, KeyError) else str(e), param_hint=str(path)) from e
    cfg["outputs"].update({x.value: False for x in skip or []})
    return cfg


def _version(value: bool):
    if value:
        print(installed("gwarhol"))
        raise typer.Exit()


@app.callback()
def main(version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True, help="Print the version and exit.")] = False):
    pass
