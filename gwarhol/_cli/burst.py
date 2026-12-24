from gwarhol._cli.core import Config, app, load, skip_option


@app.command()
def burst(config: Config, skip: skip_option("burst") = None):
    """Mosaic of the candidates of an unmodelled burst search (GWpyxel/ALBUS chirplet proposals on H1-L1)."""
    cfg = load(config, "burst", skip)
    from gwarhol.burst import main                                     # heavy imports: only when the run starts
    main(cfg)
