from gwarhol._cli.core import Config, app, load, skip_option


@app.command()
def video(config: Config, skip: skip_option("video") = None):
    """Rebuild a clip (input.video) frame by frame with the unmodelled or the modelled mode. After an interruption, the
    same command goes on from the frames already done."""
    cfg = load(config, "video", skip)
    from gwarhol.video import main                                     # heavy imports: only when the run starts
    main(cfg)
