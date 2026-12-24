from gwarhol._cli.core import Config, app, load, skip_option


@app.command()
def structure(config: Config, skip: skip_option("structure") = None):
    """Move the Q-transform's pixels to form the image, chirp and glitches kept whole (modes structures, per_channel, joint); structures with method: series rebuilds it piece by piece from a whole span."""
    cfg = load(config, "structure", skip)
    from gwarhol.rearrange import main                                 # heavy imports: only when the run starts
    main(cfg)
