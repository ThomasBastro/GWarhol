"""Command line interface: GWarhol structure | modelled | burst."""
from gwarhol._cli import burst, modelled, structure  # noqa: F401, imported to register the subcommands
from gwarhol._cli.core import app

__all__ = ("app",)
