"""A sound as the input of modelled mode (input.audio): its partials (the fundamental and the harmonics of every note), followed in the
spectrogram, take the place of an image's contours. A piece of one partial is about one tile, so the SNR of its trigger is all in one
place; a slice of the whole sound would share it between all the harmonics. Attacks (drums, consonants, the start of a note) are vertical
lines, a click at every frequency they hold, cut into pieces the same way. A long noise is a row of them.

The curves and the bank cover the whole sound, whatever its length: columns are pixels of dt seconds from its start, not limited to
transform.pixels. The search is modelled.scan, as for an image; the triggers' data make the sound as they make the image (mosaic).
The loudness is not in the templates, evenly bright: it is given back in the resynthesis from the templates, but in the sound made of data only
if asked (input.loudness), because it can draw the sound by itself, in the control too."""
import os
import shutil
import subprocess
import numpy as np
from gwarhol import approximant

RATE = 16384            # Hz: the sound as read and written, a multiple of approximant.FS
WINDOW = 0.11           # s: Blackman window of the spectrogram in which the partials are followed (side lobes under BELOW: not taken for partials)
FLOOR, BELOW = 50, 35   # dB: weakest peak followed, under the loudest of the sound and of its own moment
JUMP = 0.04             # largest step of a partial, in ln f, from one column to the next (half a pixel of time)
GAP = 2                 # columns a partial may miss
FADE = 0.02             # s: fade of a partial in the resynthesis
ATTACK_WINDOW = 0.016   # s: Hann window of the spectrogram in which the attacks are placed
STEADY, WIDE = 0.2, 500 # s, Hz: a steady sound lasts about this long, an attack is about this wide (medians that tell them apart)
MARGIN = 1.5            # an attack is this many times above the steady sound
ATTACK_BELOW = 35       # dB: weakest attack, under the loudest moment of the sound; and faintest part of an attack, under its loudest / 2
APART = 1.5             # columns between two attacks
OVERALL = 0.015         # s: smoothing of the level (loudness: overall)
MIN_ENVELOPE = 0.2      # the resynthesis is not amplified where the templates, together, are fainter than this


def load(path, start=0.0, duration=None):
    """The sound (any format ffmpeg reads) in mono at RATE, maximum 1."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise ValueError("input.audio needs ffmpeg on the PATH")
    cut = ["-ss", f"{start:g}"] + (["-t", f"{duration:g}"] if duration else [])
    r = subprocess.run([exe, "-v", "error", *cut, "-i", path, "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"], capture_output=True)
    x = np.frombuffer(r.stdout, "<f4").astype(float)
    if r.returncode or len(x) < WINDOW * RATE or not np.abs(x).max() > 0:
        raise ValueError(f"{path}: no sound from {start:g} s ({r.stderr.decode(errors='replace').strip()[:200]})")
    return x / np.abs(x).max()


def spectrogram(x, hop, seconds=WINDOW, window=np.blackman, nfft=4096):
    """-> amplitude (columns, bins), column k centred on sample k hop; frequencies (Hz)."""
    size = int(seconds * RATE)
    w = window(size)
    pad = np.pad(x, (size // 2, size))
    k = np.arange(0, len(x), hop)
    a = np.array([np.abs(np.fft.rfft(pad[i:i + size] * w, nfft)) for i in k]) / w.sum() * 2
    return a, np.fft.rfftfreq(nfft, 1 / RATE)


def peaks(a, f, band):
    """Per column its peaks (ln f, amplitude) in the band, placed between the bins by a parabola through the log amplitudes."""
    ok, out = (f >= band[0]) & (f <= band[1]), []
    top = a[:, ok].max()
    for row in a:
        i = np.flatnonzero(ok[1:-1] & (row[1:-1] > row[:-2]) & (row[1:-1] >= row[2:])) + 1
        i = i[row[i] > max(top * 10 ** (-FLOOR / 20), row[ok].max() * 10 ** (-BELOW / 20))]
        l, c, r = (np.log(np.maximum(row[i + d], 1e-12)) for d in (-1, 0, 1))
        shift = 0.5 * (l - r) / np.minimum(l - 2 * c + r, -1e-9)
        out.append(np.c_[np.log((i + shift) * f[1]), np.exp(c - 0.25 * (l - r) * shift)])
    return out


def follow(cols):
    """Peaks joined from column to column, the loudest partial first, each to the nearest peak -> list of (k, 3): column, ln f, amplitude."""
    live, done = [], []
    for k, p in enumerate(cols):
        free = np.ones(len(p), bool)
        for t in sorted(live, key=lambda t: -t[-1][2]):
            d = np.where(free, np.abs(p[:, 0] - t[-1][1]), np.inf)
            if len(d) and d.min() < JUMP:
                free[d.argmin()] = False
                t.append((k, *p[d.argmin()]))
        done += [t for t in live if k - t[-1][0] > GAP]
        live = [t for t in live if k - t[-1][0] <= GAP] + [[(k, *q)] for q in p[free]]
    return [np.array(t) for t in done + live]


def partials(x, m, frange, ratio=1.0):
    """The partials of the sound, loudest first: list of (t in s, f in Hz as in the templates, amplitude); how many there were. ratio:
    frequency in the templates over frequency in the sound. Kept: those of min_curve pixels or more, at most max_curves per 4 s of sound."""
    hop = max(int(round(m["dt"] / 2 * RATE)), 1)
    a, f = spectrogram(x, hop)
    found = [t for t in follow(peaks(a, f, [v / ratio for v in frange])) if np.ptp(t[:, 0]) * hop / RATE >= m["min_curve"] * m["dt"]]
    found.sort(key=lambda t: -(t[:, 2] ** 0.6).sum())                 # about the loudness heard, times the duration
    most = int(np.ceil(m["max_curves"] * max(len(x) / RATE / 4, 1)))
    return [(t[:, 0] * hop / RATE, np.exp(t[:, 1]) * ratio, t[:, 2]) for t in found[:most]], len(found)


def percussive(x):
    """The part of the sound that is wide in frequency and short (median filters of the spectrogram along each axis, Fitzgerald 2010)."""
    from scipy.ndimage import median_filter
    from scipy.signal import istft, stft
    size, hop = 512, 128
    z = stft(x, RATE, nperseg=size, noverlap=size - hop)[2]
    a = np.abs(z)
    steady = median_filter(a, (1, int(STEADY * RATE / hop) | 1))
    wide = median_filter(a, (int(WIDE * size / RATE) | 1, 1))
    y = istft(z * (wide > MARGIN * steady), RATE, nperseg=size, noverlap=size - hop)[1]
    return np.pad(y, (0, max(len(x) - len(y), 0)))[:len(x)]


def attacks(x, m, frange, ratio, rate):
    """The attacks of the sound, at most rate per second, the strongest kept: as partials, but all at one time, one point per row, lowest first;
    the squares of the amplitudes add up to the energy. An attack is cut where it is faint, so it can give several lines."""
    from scipy.signal import find_peaks
    lo, hi = (v / ratio for v in frange)
    y, hop = band(percussive(x), lo, hi), max(int(round(m["dt"] / 8 * RATE)), 1)
    a, f = spectrogram(y, hop, ATTACK_WINDOW, np.hanning, 1024)
    total = (spectrogram(band(x, lo, hi), hop, ATTACK_WINDOW, np.hanning, 1024)[0] ** 2).sum(1)
    e = (a ** 2).sum(1)
    if not e.max() > 0:
        return []
    apart = APART * m["dt"] * RATE / hop
    at = find_peaks(np.r_[0, e, 0], height=total.max() * 10 ** (-ATTACK_BELOW / 10), distance=max(apart, 1))[0] - 1
    at = np.sort(at[np.argsort(-e[at])][:int(np.ceil(rate * len(x) / RATE))])
    n = int(round(m["rows"] * np.log(hi / lo)))
    rows = lo * np.exp((np.arange(n) + 0.5) / m["rows"])
    unit, out, half = (y ** 2).sum() / (a ** 2).sum(), [], int(round(apart / 2))
    for k in at:
        p = np.sqrt((a[max(k - half, 0):k + half + 1] ** 2).sum(0) * unit)       # its spectrum, with the energy of the moment
        p = np.interp(rows, f, p) * np.sqrt(rows / m["rows"] / f[1])             # per row
        on = np.r_[False, p > p.max() * 10 ** (-ATTACK_BELOW / 40), False]
        for i, j in zip(np.flatnonzero(on[1:] & ~on[:-1]), np.flatnonzero(on[:-1] & ~on[1:])):
            if j - i > m["min_curve"]:
                out.append((np.full(j - i, k * hop / RATE), rows[i:j] * ratio, p[i:j]))
    return out


def is_attack(part):
    return np.ptp(part[0]) == 0


def curves(parts, m, frange):
    """The partials and the attacks as contours: (points (row, col), closed), what modelled.cut expects."""
    return [(np.c_[np.log(f / frange[0]) * m["rows"] - 0.5, t / m["dt"] - 0.5], False) for t, f, _ in parts]


def template_waves(pieces, m, q):
    """Analytic waveform of the template of every piece -> per curve a list of (time of its first sample in s, samples at approximant.FS)."""
    from scipy.signal import hilbert
    out = []
    for nodes, cols in pieces:
        out.append([])
        for i, col in enumerate(cols):
            tr = approximant.track(nodes, i)
            x, t0 = approximant.whitened(tr, q if q > 0 else approximant.tile_q(tr[:, 1], tr, m["dt"], m["rows"], m["tile_stretch"]))
            z = hilbert(x)
            out[-1].append(((col + 0.5) * m["dt"] + t0, z / np.abs(z).max()))
    return out


def resynthesis(waves, parts, seconds, ratio=1.0):
    """The sound rebuilt from one waveform per piece, at RATE. Neighbours of a partial overlap: each is turned to the phase of the sum so
    far (a trigger's phase is arbitrary), the sum is levelled, then given the partial's own loudness. ratio as in partials: undone here, piece by
    piece, by a change of carrier."""
    from scipy.signal import resample_poly
    out, up = np.zeros(int(seconds * RATE)), RATE // approximant.FS
    for ws, part in zip(waves, parts):
        t, f, amp = part
        if is_attack(part):
            click(out, ws, part, ratio)
            continue
        a = int(np.floor(min(s for s, _ in ws) * RATE))
        size = int(np.ceil(max(s + len(z) / approximant.FS for s, z in ws) * RATE)) - a + up
        y, env = np.zeros(size, complex), np.zeros(size)
        at = (a + np.arange(size)) / RATE
        phase = 2 * np.pi * np.cumsum(np.interp(at, t, f)) / RATE * (1 / ratio - 1)
        for s, z in ws:
            i = int(round(s * RATE)) - a
            z = resample_poly(z.real, up, 1) + 1j * resample_poly(z.imag, up, 1)
            z = z[:size - i]
            j = slice(i, i + len(z))
            z = z * np.exp(1j * phase[j])
            c = np.vdot(z, y[j])
            y[j] += z * (c / abs(c) if abs(c) > 0 else 1)
            env[j] += np.abs(z)
        loud = np.interp(at, np.r_[t[0] - FADE, t, t[-1] + FADE], np.r_[0, amp, 0])
        y = (y / np.maximum(env, MIN_ENVELOPE)).real * loud
        i, j = max(a, 0), min(a + size, len(out))
        out[i:j] += y[i - a:j - a]
    return out


def click(out, ws, part, ratio):
    """Adds an attack to out: its pieces, one above the other, each as loud as the sound is there. The transposition is undone by playing them faster:
    a change of carrier would leave holes between the pieces."""
    from scipy.signal import resample_poly
    (t, f, amp), up = part, RATE // approximant.FS
    reach = max(max(t[0] - s, s + len(z) / approximant.FS - t[0]) for s, z in ws) * ratio
    k = np.arange(int(np.floor((t[0] - reach) * RATE)), int(np.ceil((t[0] + reach) * RATE)) + 1)
    at, y = t[0] + (k / RATE - t[0]) / ratio, np.zeros(len(k), complex)
    centres = np.exp(np.linspace(np.log(f[0]), np.log(f[-1]), 2 * len(ws) + 1)[1::2])
    for (s, z), c in zip(ws, centres):
        z = resample_poly(z.real, up, 1) + 1j * resample_poly(z.imag, up, 1)
        z = np.interp(at, s + np.arange(len(z)) / RATE, z, left=0, right=0)
        v = np.vdot(z, y)
        y += z * (v / abs(v) if abs(v) > 0 else 1) * np.interp(c, f, amp) / np.sqrt((np.abs(z) ** 2).sum())
    y = y.real * np.sqrt((amp ** 2).sum() / max((y.real ** 2).sum(), 1e-30))
    ok = (k >= 0) & (k < len(out))
    out[k[ok]] += y[ok]


def band(x, lo, hi):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo, min(hi, 0.49 * RATE)], "bandpass", fs=RATE, output="sos"), x)


def decibels(x, m, lo, hi):
    """Spectrogram in dB under its maximum, FLOOR at most -> (columns, bins of the band), frequencies."""
    a, f = spectrogram(x, max(int(round(m["dt"] / 2 * RATE)), 1))
    ok = (f >= lo) & (f <= hi)
    a = a[:, ok]
    return np.maximum(20 * np.log10(np.maximum(a / a.max(), 1e-9)), -FLOOR), f[ok]


def write_wav(path, x, top=None):
    """top: the level written at 80 % of full scale (None: the sound's own maximum)."""
    from scipy.io import wavfile
    wavfile.write(path, RATE, (x / max(top or np.abs(x).max(), 1e-30) * 0.8 * 32767).astype(np.int16))


def figure(m, sound, parts, new, lo, hi, ratio, path):
    """The sound, its partials, and (new) the resynthesis, at the frequencies of the sound."""
    from gwarhol.report import PRD, plt
    plt.rcParams.update(PRD)
    seconds, k = len(sound) / RATE, 2 + (new is not None)
    fig, ax = plt.subplots(k, 1, figsize=(min(max(7.0, 0.9 * seconds), 24), 2.4 * k), layout="constrained", sharex=True)
    for a, x, name in zip(ax[[0, -1]] if k == 3 else ax[:1], (sound, new), ("the sound, in the band", "resynthesis from the templates alone")):
        d, f = decibels(x, m, lo, hi)
        a.pcolormesh(np.arange(len(d)) * m["dt"] / 2, f, d.T, cmap="magma", vmin=-FLOOR, vmax=0, shading="nearest", rasterized=True)
        a.set_title(name, fontsize=10)
    for i, (t, f, _) in enumerate(parts):
        ax[1].plot(t, f / ratio, lw=1.2, color="white" if is_attack(parts[i]) else plt.get_cmap("hsv")(i * 0.618 % 1))
    marks = len({p[0][0] for p in parts if is_attack(p)})
    ax[1].set_facecolor("black"); ax[1].set_title(f"{sum(not is_attack(p) for p in parts)} partials" + f", {marks} attacks (white)" * (marks > 0), fontsize=10)
    ticks = [v for v in (50, 100, 200, 500, 1000, 2000, 5000) if lo <= v <= hi]
    for a in ax:
        a.set_yscale("log"); a.set_ylim(lo, hi); a.set_xlim(0, seconds)
        a.set_yticks(ticks, [str(v) for v in ticks]); a.minorticks_off()
        a.set_ylabel("frequency (Hz)")
    ax[-1].set_xlabel("time (s)")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def prepare(cfg):
    """What the sound alone decides -> dict: x (the sound), source (in the band), parts, pieces, ratio, band (lo, hi in the sound); sets m["rows"]."""
    from gwarhol.modelled import NoContour, cut
    m, n, fr, inp = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"], cfg["input"]
    ratio = 2 ** (inp["transpose"] / 12)
    lo, hi = fr[0] / ratio, fr[1] / ratio
    m["rows"] = n / np.log(fr[1] / fr[0])
    x = load(inp["audio"], inp["start"], inp["duration"])
    parts, found = partials(x, m, fr, ratio)
    kept = len(parts)
    parts = parts + (attacks(x, m, fr, ratio, inp["attacks"]) if inp["attacks"] else [])
    if not parts:
        raise NoContour("no partial or attack found in the sound: lower min_curve or change frange or transpose")
    pieces = cut(curves(parts, m, fr), m, n, fr)
    print(f"{len(x) / RATE:.1f} s of sound, {kept} partials" + (f" of {found} (max_curves: the faintest dropped)" if found > kept else "") +
          f", {len({p[0][0] for p in parts[kept:]})} attacks, {sum(len(p[0]) for p in pieces)} pieces", flush=True)
    return {"x": x, "source": band(x, lo, hi), "parts": parts, "pieces": pieces, "ratio": ratio, "band": (lo, hi)}


def alike(a, b, m, lo, hi):
    """Correlation of the spectrograms of two sounds, in dB."""
    return float(np.corrcoef(*(decibels(v, m, lo, hi)[0].ravel() for v in (a, b)))[0, 1])


def dry_run(cfg, stop):
    """In output_dir/dry_run. contours: partials.png, source.wav (the sound in the band). templates: also resynthesis.wav, bank.hdf, waveforms.png,
    match.png. -> correlation of the two spectrograms in dB, and the same with the resynthesis moved by half the sound (None for contours)."""
    from gwarhol import modelled_figures
    from gwarhol.modelled import write_bank
    m, n, fr, out = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"], os.path.join(cfg["output_dir"], "dry_run")
    p, new, score = prepare(cfg), None, None
    pieces, seconds = p["pieces"], len(p["x"]) / RATE
    os.makedirs(out, exist_ok=True)
    write_wav(f"{out}/source.wav", p["source"])
    if stop == "templates":
        bank = write_bank(f"{out}/bank.hdf", pieces, m, n, fr)
        new = resynthesis(template_waves(pieces, m, cfg["transform"]["q"]), p["parts"], seconds, p["ratio"])
        write_wav(f"{out}/resynthesis.wav", new)
        score = [alike(p["source"], v, m, *p["band"]) for v in (new, np.roll(new, len(new) // 2))]
        res = {"pieces": pieces, "bank": bank, "templates": len(bank)}
        for f in (modelled_figures.waveforms, modelled_figures.match):
            if cfg["outputs"][f.__name__]:
                f(cfg, res, f"{out}/{f.__name__}.png")
        print(f"{len(bank)} templates; spectrogram of the resynthesis against the sound's: correlation {score[0]:.2f} (moved in time: {score[1]:.2f})", flush=True)
    figure(m, p["source"], p["parts"], new, *p["band"], p["ratio"], f"{out}/partials.png")
    print(f"dry run: stopped after the {stop}, see {out}", flush=True)
    return score


def select(cfg, pieces, bank, trigs, series):
    """The trigger kept for every piece, as in modelled.compose: of the followup best-ranked ones, the one whose spectrogram is most like the
    template's. series: per stretch its whitened data (samples, start, rate)."""
    from concurrent.futures import ThreadPoolExecutor
    from gwarhol.modelled import FAR, amplitude, candidates, distance, likeness, picture, pixels, tiles
    m, n, fr, q = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"], cfg["transform"]["q"]

    def best(cand):
        shown = {}
        for c in cand:
            k = (c["curve"], c["lam"], c["dlnf"], c["stretch"])
            if k not in shown:                                         # the piece alone, in the middle of an image
                mid = {**c, "column": n / 2}
                pic, tr = picture(mid, pieces, m, n, fr, q)
                d = distance(pixels(mid, pieces, m, n, fr), n)
                near = np.flatnonzero((d < FAR).any(1))
                shown[k] = pic, d, slice(near[0], near[-1] + 1), tiles(tr, m, n, fr, q)
            pic, d, r, qs = shown[k]
            c["likeness"] = likeness(amplitude(series[c["stretch_index"]], c["gps"] - (n / 2 + 0.5) * m["dt"], m, n, fr, qs, 2.0, rows=r), pic[r], d[r])
        return max(cand, key=lambda c: c["likeness"])
    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(best, [c for c in candidates(trigs, bank, pieces, max(m["followup"], 1)) if c]))


def mosaic(cfg, kept, pieces, series, seconds, times=None, up=1, parts=None):
    """The sound made of the data at the triggers kept (times: GPS times used instead, for the control), at the rate up x
    approximant.FS. As the image of modelled mode: every point of the time-frequency plane takes the data of the nearest pieces (weights
    exp(-d^2 / 2 blend_px^2), sum 1), on the tone curve of modelled.tuned. So no filter follows the melody: where the data do not hold it, only
    noise is heard. Data further than transform.pixels columns from every piece are not used: silence.
    The only thing done to a trigger's data is one phase for all its samples, so that neighbours along a partial add up.
    up (a whole number) undoes input.transpose: every frequency times up, every moment where it was. The phase of each point of the plane, taken at
    the point's own time, is multiplied by up: a tone keeps its phase from one column to the next, and a click, whose phases agree at
    one moment, still has them agree there. Only a whole number does this: the phase is known up to a turn.
    parts: the partials and attacks, to give the data around each piece the loudness of its own (loudness: partials); this draws the sound by
    itself, more or less: judge it by the control."""
    from concurrent.futures import ThreadPoolExecutor
    from scipy.ndimage import map_coordinates
    from scipy.signal import hilbert, istft, stft
    from scipy.spatial import cKDTree
    from gwarhol.modelled import pixels
    m, n, fr, q = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], cfg["transform"]["frange"], cfg["transform"]["q"]
    fs, cols, blend = approximant.FS, int(np.ceil(seconds / m["dt"])), 2 * m["blend_px"] ** 2
    grid, dists, least = np.arange(n), [], np.full((n, cols), np.inf)
    for c in kept:                                                    # distance of every pixel to the piece, near it in time
        a, b = max(int(c["column"]) - n, 0), min(int(c["column"]) + n, cols)
        rc = np.stack(np.meshgrid(grid, np.arange(a, b), indexing="ij"), -1).reshape(-1, 2)
        d = cKDTree(pixels(c, pieces, m, n, fr)).query(rc)[0].reshape(n, b - a)
        dists.append((a, b, d))
        least[:, a:b] = np.minimum(least[:, a:b], d ** 2)
    total = np.zeros((n, cols))
    for a, b, d in dists:
        total[:, a:b] += np.exp(-(d ** 2 - least[:, a:b]) / blend)
    out, last, jobs = np.zeros(int(seconds * fs) * up), None, []
    for i, (c, (a, b, d)) in enumerate(zip(kept, dists)):
        tr = approximant.track(pieces[c["curve"]][0], c["lam"], c["dlnf"], c["stretch"])
        qs = q if q > 0 else approximant.tile_q(tr[:, 1], tr, m["dt"], m["rows"], m["tile_stretch"])
        x, start, _ = series[c["stretch_index"]]
        k0, k1 = int(round(a * m["dt"] * fs)), min(int(round(b * m["dt"] * fs)), len(out) // up)
        middle = (c["column"] + 0.5) * m["dt"]                         # the piece's centroid in the sound
        j = int(round(((c["gps"] if times is None else times[i]) - middle - start) * fs))
        y = x[j + k0:j + k1]
        h, t0 = approximant.whitened(tr, qs)                           # phase of the data against the template
        h, s = hilbert(h), int(round((middle + t0) * fs))
        turn = np.vdot(h, x[j + s:j + s + len(h)])
        turn = np.conj(turn) / max(abs(turn), 1e-30)
        if last is not None and last[0] == c["curve"]:                 # and of the template against the one before
            u, v = max(s, last[1]), min(s + len(h), last[1] + len(last[2]))
            z = np.vdot(h[u - s:v - s], last[2][u - last[1]:v - last[1]]) if v > u else 0
            h = h * (z / abs(z) if abs(z) > 0 else 1)
            turn *= z / abs(z) if abs(z) > 0 else 1
        last = c["curve"], s, h
        jobs.append((c["curve"], a, b, d, k0, k1, y, turn, 2 * int(4 * np.mean(qs / (4 * np.pi * tr[:, 1])) * fs) + 1))         # the piece's own tile, +- 4 sigma

    def piece(job):
        curve, a, b, d, k0, k1, y, turn, size = job
        gauss = lambda k: np.exp(-((np.arange(k) - k // 2) / (k / 8)) ** 2 / 4)
        nfft, hop = up * max(size, 256), max(size // (16 * up), 1)     # bins up times closer: once spread, a click still falls once in a column
        f, t, z = stft(y, fs, window=gauss(size), nperseg=size, noverlap=size - hop, nfft=nfft)
        in_band = (f >= fr[0]) & (f <= fr[1])
        at = np.meshgrid(np.log(np.maximum(f, 1) / fr[0]) * m["rows"] - 0.5, t / m["dt"] - 0.5, indexing="ij")
        near = map_coordinates(d, at, order=1, mode="nearest")
        share = map_coordinates(np.exp(-(d ** 2 - least[:, a:b]) / blend) / total[:, a:b], at, order=1, mode="nearest") * in_band[:, None]
        z = z / np.maximum(np.median(np.abs(z), axis=1, keepdims=True), 1e-30)       # as modelled.amplitude: the instrument's steady lines go down
        mag = np.abs(z)
        low, on = np.median(mag[in_band]), mag[(near < 0.75) & in_band[:, None]]
        high = max(np.quantile(on, 0.6) if len(on) else 0, np.quantile(mag[in_band], 0.97))
        tone = np.clip((mag - low) / (high - low), 0, 1) ** m["gamma"] / np.maximum(mag, 1e-30)
        k, wide = np.arange(len(f))[:, None], up * size
        phase = np.angle(z * turn) + 2 * np.pi * (k * (size // 2) % nfft) / nfft                 # at the middle of the column, not its first sample
        z = mag * tone * share * np.exp(1j * (up * phase - 2 * np.pi * (k * (wide // 2) % nfft) / nfft))
        level = np.sqrt((up ** 2 + 1) / 2) / up
        z *= level                                # a column's tone is up times shorter: its level, back
        gain = 1.0
        if parts is not None:
            t, g, amp = parts[curve]
            now = (k0 * up + np.arange((k1 - k0) * up)) / (fs * up)
            if is_attack(parts[curve]):                                # the click of the same energy, as this window sees it
                g = g * up
                z *= np.interp(f * up, g, amp / np.sqrt(2 * g / m["rows"] * RATE))[:, None] / (level * gauss(size).sum() / fs)
                half = APART * m["dt"] / 2
                gain = np.interp(now, t[0] + np.array([-half - FADE, -half, half, half + FADE]), [0, 1, 1, 0])
            else:
                gain = np.interp(now, np.r_[t[0] - FADE, t, t[-1] + FADE], np.r_[0, amp, 0]) / 2
        y = istft(z, fs * up, window=gauss(wide), nperseg=wide, noverlap=wide - hop * up, nfft=nfft)[1][:(k1 - k0) * up]
        return k0 * up, y * (gain if parts is None else gain[:len(y)])
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(jobs), 16):                              # a few at a time: their planes are large
            for k, y in pool.map(piece, jobs[i:i + 16]):
                out[k:k + len(y)] += y
    return out


def summary(m, sounds, lo, hi, path):
    """Spectrograms of the sounds (name -> samples), 30 dB deep, each under its own maximum but the control, under the output's."""
    from gwarhol.report import PRD, plt
    plt.rcParams.update(PRD)
    seconds = len(next(iter(sounds.values()))) / RATE
    fig, ax = plt.subplots(len(sounds), 1, figsize=(min(max(7.0, 0.9 * seconds), 24), 2.2 * len(sounds)), layout="constrained", sharex=True)
    hop, top = max(int(round(m["dt"] / 2 * RATE)), 1), 1.0
    for a, (name, x) in zip(ax, sounds.items()):
        s, f = spectrogram(x, hop)
        ok = (f >= lo) & (f <= hi)
        top = top if name.startswith("control") else np.quantile(s[:, ok], 0.9995)
        a.pcolormesh(np.arange(len(s)) * hop / RATE, f[ok], 20 * np.log10(np.maximum(s[:, ok].T / top, 1e-9)), cmap="magma", vmin=-30, vmax=0,
                     shading="nearest", rasterized=True)
        ticks = [v for v in (50, 100, 200, 500, 1000, 2000, 5000) if lo <= v <= hi]
        a.set_yscale("log"); a.set_ylim(lo, hi); a.set_xlim(0, seconds)
        a.set_yticks(ticks, [str(v) for v in ticks]); a.minorticks_off()
        a.set_ylabel("frequency (Hz)"); a.set_title(name, fontsize=10)
    ax[-1].set_xlabel("time (s)")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def render(cfg, p, kept, stretches, gps0, gps1, seed=None):
    """The sound of the data at the triggers kept, at RATE; seed: the same recipe, loudness included, at random times of the same detectors."""
    from scipy.signal import resample_poly
    m, n, up, seconds = cfg["rearrange"]["modelled"], cfg["transform"]["pixels"], int(round(1 / p["ratio"])), len(p["x"]) / RATE
    how, times = cfg["input"]["loudness"], None
    series = [(resample_poly(x, approximant.FS, int(fs)), start, approximant.FS) for *_, (x, start, fs) in stretches]
    if seed is not None:
        rng, half = np.random.default_rng(seed), 2 * n * m["dt"] + 1   # s: a piece's data reach n columns each way
        times = [rng.uniform(max(gps0, stretches[c["stretch_index"]][1] + half), min(gps1, stretches[c["stretch_index"]][2] - half)) for c in kept]
    y = mosaic(cfg, kept, p["pieces"], series, seconds, times, up, p["parts"] if how == "partials" else None)
    y = resample_poly(y, RATE // approximant.FS // up, 1)
    y = np.pad(y, (0, max(len(p["x"]) - len(y), 0)))[:len(p["x"])]
    return y * envelope(p["source"]) if how == "overall" else y


def envelope(x):
    """Level of x in time, over OVERALL s."""
    from scipy.ndimage import gaussian_filter1d
    return np.sqrt(np.maximum(gaussian_filter1d(x ** 2, OVERALL * RATE), 0))


def rebuild(cfg, p, bank, trigs, stretches, gps0, gps1):
    """The triggers of the pieces of p (prepare) -> dict: output and control (the same triggers' pieces and detectors at random times), the
    triggers and the correlation with the sound, output's then control's."""
    kept = select(cfg, p["pieces"], bank, trigs, [s[3] for s in stretches])
    if not kept:
        raise ValueError("no trigger: lower snr_threshold")
    kept = [{**c, "detector": stretches[c["stretch_index"]][0]} for c in kept]
    out = {k: render(cfg, p, kept, stretches, gps0, gps1, seed) for k, seed in (("output", None), ("control", 0))}
    return {**out, "triggers": kept, "score": [alike(p["source"], out[k], cfg["rearrange"]["modelled"], *p["band"]) for k in ("output", "control")]}


def run(cfg):
    """The whole search -> what rebuild returns. Writes in output_dir output.wav, control.wav (on the same scale), source.wav, resynthesis.wav, summary.png,
    timeline.png, waveforms.png, match.png and run.json."""
    import json
    from gwarhol import modelled_figures
    from gwarhol.data import span
    from gwarhol.modelled import scan
    m, out, on, (gps0, gps1) = cfg["rearrange"]["modelled"], cfg["output_dir"], cfg["outputs"], span(cfg["data"])
    p = prepare(cfg)
    ((bank, trigs),), stretches, sources = scan(cfg, [p["pieces"]], gps0, gps1)
    res = rebuild(cfg, p, bank, trigs, stretches, gps0, gps1)
    new = resynthesis(template_waves(p["pieces"], m, cfg["transform"]["q"]), p["parts"], len(p["x"]) / RATE, p["ratio"])
    top = max(np.abs(res["output"]).max(), np.abs(res["control"]).max())
    write_wav(f"{out}/source.wav", p["source"]); write_wav(f"{out}/resynthesis.wav", new)
    for k in ("output", "control"):
        if on[k]:
            write_wav(f"{out}/{k}.wav", res[k], top)
    if on["summary"]:
        summary(m, {"the sound, in the band": p["source"], "resynthesis from the templates alone": new, "output: the data at the triggers": res["output"],
                    "control: the same at random times": res["control"]}, *p["band"], f"{out}/summary.png")
    res.update(pieces=p["pieces"], bank=bank, templates=len(bank), span=(gps0, gps1), sources=sources)
    for f in (modelled_figures.waveforms, modelled_figures.match, modelled_figures.timeline):
        if on[f.__name__]:
            f(cfg, res, f"{out}/{f.__name__}.png")
    with open(f"{out}/run.json", "w") as h:
        json.dump({"config": cfg, **{k: res[k] for k in ("sources", "templates", "score", "triggers")}}, h, indent=1)
    snr = [c["snr"] for c in res["triggers"]]
    print(f"{len(snr)} triggers, SNR median {np.median(snr):.1f}, max {max(snr):.1f}; " +
          ", ".join(f"{d} {sum(c['detector'] == d for c in res['triggers'])}" for d in cfg["data"]["detectors"]) +
          f"; correlation with the sound {res['score'][0]:.2f} (random times {res['score'][1]:.2f})", flush=True)
    return res
