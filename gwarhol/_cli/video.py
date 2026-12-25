from gwarhol._cli.core import Config, app, load, skip_option


@app.command()
def video(config: Config, skip: skip_option("video") = None):
    """Rebuild a clip (input.video) frame by frame with the unmodelled mode; a piece that barely moves keeps its data."""
    cfg = load(config, "video", skip)
    from gwarhol.video import main                                     # heavy imports: only when the run starts
    main(cfg)
