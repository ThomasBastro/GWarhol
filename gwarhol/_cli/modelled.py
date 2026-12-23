from gwarhol._cli.core import Config, app, load, skip_option


@app.command()
def modelled(config: Config, skip: skip_option("modelled") = None):
    """Search the data for the image: its lines are the templates of a matched filter (pycbc_inspiral)."""
    cfg = load(config, "modelled", skip)
    from gwarhol.modelled import main                                  # heavy imports: only when the run starts
    main(cfg)
