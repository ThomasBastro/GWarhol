"""Command line interface: GWarhol structure | modelled | unmodelled | video."""
from gwarhol._cli import modelled, structure, unmodelled, video  # noqa: F401, imported to register the subcommands
from gwarhol._cli.core import app

__all__ = ("app",)
