from gwarhol._cli.core import Config, app, load, skip_option


@app.command()
def unmodelled(config: Config, skip: skip_option("unmodelled") = None):
    """Search the data for the image without a signal model: its lines, cut into short pieces, are matched to the ridges of a whole span."""
    cfg = load(config, "unmodelled", skip)
    from gwarhol.series import main                                    # heavy imports: only when the run starts
    main(cfg)
