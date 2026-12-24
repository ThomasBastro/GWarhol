from enum import Enum
from typing import Annotated
import typer
from gwarhol._cli.core import Config, app, load, skip_option


class Stage(str, Enum):
    contours = "contours"
    templates = "templates"


@app.command()
def modelled(config: Config, skip: skip_option("modelled") = None,
             dry_run: Annotated[Stage | None, typer.Option("--dry-run", show_default=False, help="Stop early, without reading any data. contours: once "
                                "the image's lines are extracted, to check them. templates: just before pycbc_inspiral, to see the templates. "
                                "Figures in output_dir/dry_run.")] = None):
    """Search the data for the image: its lines are the templates of a matched filter (pycbc_inspiral)."""
    cfg = load(config, "modelled", skip)
    from gwarhol.modelled import main                                  # heavy imports: only when the run starts
    main(cfg, dry_run and dry_run.value)
