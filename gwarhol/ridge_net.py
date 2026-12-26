"""Unmodelled mode, ridge: ml (the default): the ridge map of a detector's span from a small U-Net instead of the Sato filter alone. Its
input is the spectrogram at Q = 8, 16 and 32 and the best capped Sato z-score over these Q; it was trained to give what tracks of any
shape injected into real whitened O1/O2 data would give alone (the Sato response of the clean tracks), and to stay dark on noise and
glitches. The image is never seen. Weights: weights/ridge_multiq.pt (trained by experiments not shipped with the package)."""
import os
import numpy as np

QS = (8.0, 16.0, 32.0)      # Q of the input spectrograms
Z_CAP = 4.0                 # robust Sato z-score cap: one loud blob must not make a whole track win
A_CLIP = 50.0               # spectrogram amplitude (noise median = 1) clipped there before log1p
TILE, OVERLAP = 1024, 64    # columns per network pass, and their overlap
WIDTH = 24                  # channels of the network's first level
WEIGHTS = os.path.join(os.path.dirname(__file__), "weights", "ridge_multiq.pt")
_net = {}


def _model():
    """The network on the GPU if one is visible, loaded once."""
    if not _net:
        import torch
        from torch import nn
        import torch.nn.functional as F

        class RidgeNet(nn.Module):
            """A small U-Net, (B, channels, rows, cols) -> (B, 1, rows, cols); rows and cols multiples of 8."""
            def __init__(self, w, cin):
                super().__init__()
                conv = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                                  nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
                self.down = nn.ModuleList([conv(cin, w), conv(w, 2 * w), conv(2 * w, 4 * w), conv(4 * w, 8 * w)])
                self.dec = nn.ModuleList([conv(12 * w, 4 * w), conv(6 * w, 2 * w), conv(3 * w, w)])
                self.last = nn.Conv2d(w, 1, 1)

            def forward(self, x):
                skips = []
                for i, d in enumerate(self.down):
                    x = d(x if i == 0 else F.max_pool2d(x, 2))
                    skips.append(x)
                for dec, sk in zip(self.dec, skips[-2::-1]):          # bilinear upsampling: no checkerboard
                    x = dec(torch.cat([F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), sk], 1))
                return self.last(x)

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        net = RidgeNet(WIDTH, len(QS) + 1).to(dev)
        net.load_state_dict(torch.load(WEIGHTS, map_location=dev))
        _net.update(net=net.eval(), device=dev, torch=torch)
    return _net


def apply(x):
    """The network over a map (channels, rows, columns), TILE columns at a time -> (rows, columns)."""
    m = _model()
    net, dev, torch = m["net"], m["device"], m["torch"]
    cols, out = x.shape[-1], np.zeros(x.shape[-2:], np.float32)
    with torch.no_grad():
        for c0 in range(0, cols, TILE - 2 * OVERLAP):
            lo, hi = max(c0 - OVERLAP, 0), min(c0 + TILE - OVERLAP, cols)
            pad = (-(hi - lo)) % 8
            t = torch.from_numpy(np.pad(x[..., lo:hi], ((0, 0), (0, 0), (0, pad)), mode="reflect"))[None].to(dev)
            y = net(t)[0, 0, :, :hi - lo].cpu().numpy()
            keep = slice(c0 - lo, min(c0 + TILE - 2 * OVERLAP, cols) - lo)
            out[:, lo + keep.start:lo + keep.stop] = y[:, keep]
    return out


def ridge_map(w, a, b, s, n, frange):
    """As gwarhol.series.ridge_map: (n, columns), column 0 starting at a; higher where a track is more likely."""
    from gwarhol.series import sato_z, spectrogram
    sp = [spectrogram(w, a, b, s, n, frange, q) for q in QS]
    x = [np.log1p(np.clip(v, 0, A_CLIP)).astype(np.float32) for v in sp]
    return apply(np.stack(x + [np.max([np.minimum(sato_z(v), Z_CAP) for v in sp], 0).astype(np.float32)]))
