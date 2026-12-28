"""Find beats, bars and sections in a local music file and fit cut lengths to them."""
import re
import time

import numpy as np

from .core import digest, require
from .inventory import file_hash

VERSION = "2"
RATE, SIZE, HOP = 22050, 1024, 256
FPS = RATE/HOP


def spectrum(samples):
    """Return band energy in dB for each 11.6 ms step."""
    count = (len(samples)-SIZE)//HOP+1
    edges = np.unique(np.round(np.geomspace(2, SIZE//2, 41)).astype(int))
    window, rows = np.hanning(SIZE), []
    frames = np.lib.stride_tricks.sliding_window_view(samples, SIZE)[::HOP]
    for i in range(0, count, 4096):
        power = np.abs(np.fft.rfft(frames[i:i+4096]*window))**2
        rows.append(np.add.reduceat(power, edges[:-1], axis=1))
    return 10*np.log10(np.concatenate(rows)+1e-6), edges[:-1]*RATE/SIZE


def onsets(bands):
    """Measure sudden energy increases, relative to their surroundings."""
    rise = np.maximum(0, np.diff(np.maximum(bands, bands.max()-70), axis=0, prepend=bands[:1])).mean(axis=1)
    kernel = np.hanning(round(.8*FPS))
    rise = np.maximum(0, rise-np.convolve(rise, kernel/kernel.sum(), "same"))
    return rise/(rise.std()+1e-9)


def tempo(onset, bpm=None):
    """Combine autocorrelation at several multiples, then refine the frequency on the whole track."""
    size = 2*len(onset)
    match = np.fft.irfft(np.abs(np.fft.rfft(onset-onset.mean(), size))**2)[:len(onset)]
    match /= match[0]+1e-9
    options = np.arange(50, 220, .5) if bpm is None else bpm*np.linspace(.97, 1.03, 61)
    lags = np.arange(len(match))
    score = sum(np.interp(k*60*FPS/options, lags, match)/k**.5 for k in (1, 2, 3, 4))
    if bpm is None:
        score = score*np.exp(-.5*(np.log2(options/115)/.9)**2)
    rough = options[int(score.argmax())]
    fine = rough+np.linspace(-1.5, 1.5, 601)*(1 if bpm is None else .5)
    # Eighth and sixteenth notes sharpen the estimate when beats alone are weak.
    waves = np.array([sum(abs(wave(onset, k*f)) for k in (1, 2, 4)) for f in fine])
    return float(fine[int(waves.argmax())])


def wave(onset, bpm, start=0):
    t = np.arange(start, start+len(onset))/FPS
    return np.dot(onset, np.exp(-2j*np.pi*bpm/60*t))


def track(onset, bpm):
    """Follow beats with dynamic programming so that a live tempo can drift."""
    period = 60*FPS/bpm
    total, back = onset.copy(), np.full(len(onset), -1)
    steps = np.arange(round(period*.6), round(period*1.6)+1)
    cost = -80*np.log(steps/period)**2
    for i in range(steps[-1], len(onset)):
        choice = total[i-steps]+cost
        j = int(choice.argmax())
        if choice[j] > 0:
            total[i] += choice[j]
            back[i] = i-steps[j]
    i = len(total)-round(period*1.5)+int(total[-round(period*1.5):].argmax())
    beats = []
    while i >= 0:
        beats.append(i)
        i = back[i]
    return np.array(beats[::-1])/FPS


def steady(beats, bpm, length, onset):
    """Use one exact grid if the pulse keeps its phase through the track. Studio tracks rarely drift."""
    block = round(20*FPS)
    parts = [wave(onset[i:i+block], 2*bpm, i) for i in range(0, len(onset), block)]
    if abs(sum(parts)) < .85*sum(map(abs, parts)):
        return beats, False, False
    period = 60/bpm
    smooth = np.convolve(onset, [.25, .5, 1, .5, .25], "same")
    phases = np.arange(0, period, .004)
    energy = [np.interp(np.arange(p, length, period)*FPS, np.arange(len(smooth)), smooth).mean() for p in phases]
    best = int(np.argmax(energy))
    # Fast songs can have equally strong hits halfway between two beats.
    half = max(energy[(best+len(energy)//2+k) % len(energy)] for k in range(-6, 7))
    return np.arange(phases[best], length, period), True, bool(half > .75*energy[best])


def downbeat(bands, freqs, beats, per_bar):
    """Prefer strong bass and a change of harmony on the first beat of each bar."""
    if len(beats) < per_bar*4:
        return 0, 0.
    index = np.clip(np.round(beats*FPS).astype(int), 0, len(bands)-1)
    step = max(2, int(np.median(np.diff(index))))
    bass = bands[:, freqs < 160]
    low = np.array([np.maximum(0, bass[i:i+4].max(axis=0)-bass[max(0, i-4):i+1].min(axis=0)).mean() for i in index])
    tone = np.array([bands[i:i+step].mean(axis=0) for i in index])
    change = np.r_[0, np.linalg.norm(np.diff(tone, axis=0), axis=1)]
    value = sum((x-x.mean())/(x.std()+1e-9) for x in (low, change))
    scores = np.array([value[p::per_bar].mean() for p in range(per_bar)])
    order = np.argsort(-scores)
    return int(order[0]), round(float(scores[order[0]]-scores[order[1]]), 2) if per_bar > 1 else 0.


def sections(bands, bars, end, shift=0):
    """Split at clear changes between neighbouring groups of bars. Levels are relative to the loudest."""
    bars = bars[bars < min(end, len(bands)/FPS+shift)-.1]
    if len(bars) < 2:
        return []
    # Only the spectrum uses the window offset. Report sections on the music clock.
    edges = np.clip(((np.r_[bars, end]-shift)*FPS).astype(int), 0, len(bands))
    rows = np.array([bands[a:max(a+1, b)].mean(axis=0) for a, b in zip(edges, edges[1:])])
    level = np.array([10*np.log10((10**(r/10)).sum()) for r in rows])
    change = np.zeros(len(rows))
    for i in range(2, len(rows)-1):
        width = min(4, i, len(rows)-i)
        before, after = rows[i-width:i], rows[i:i+width]
        spread = (before.std(axis=0)+after.std(axis=0)).mean()+1.5
        change[i] = abs(before.mean(axis=0)-after.mean(axis=0)).mean()/spread*width**.5
    starts = [0]
    for i in np.argsort(-change):
        if change[i] < max(1., np.percentile(change, 75)):
            break
        if all(abs(i-s) >= 4 for s in starts):
            starts.append(int(i))
    starts.sort()
    return [dict(bar=a+1, bars=b-a, start_s=round(float(bars[a]), 3),
                 level_db=round(float(level[a:b].mean()-level.max()), 1))
            for a, b in zip(starts, [*starts[1:], len(bars)])]


def measure(samples, bpm=None, beats_per_bar=4, first_downbeat=None):
    require(len(samples) >= 8*RATE, "Use a music file of at least eight seconds.")
    length = len(samples)/RATE
    require(first_downbeat is None or 0 <= first_downbeat < length, "The first downbeat must be inside the track.")
    bands, freqs = spectrum(samples)
    onset = onsets(bands)
    require(onset.max() > 0, "No clear beat found.", "Use lengths in seconds.")
    speed = tempo(onset, bpm)
    # An attack registers once it is well inside the analysis window. Calibrated with synthetic clicks.
    shift = SIZE/2/RATE+.009
    beats, constant, ambiguous = steady(track(onset, speed), speed, length-shift, onset)
    first, margin = downbeat(bands, freqs, beats, beats_per_bar)
    beats = beats+shift
    if first_downbeat is not None:
        first = int(abs(beats-first_downbeat).argmin()) % beats_per_bar
        if constant:
            beats = beats+(first_downbeat-beats[abs(beats-first_downbeat).argmin()])
            beats = beats[beats >= 0]
            first = int(abs(beats-first_downbeat).argmin()) % beats_per_bar
        margin = None
    bars = beats[first::beats_per_bar]
    return dict(bpm=round(speed, 3), steady=constant, beats_per_bar=beats_per_bar, seconds=round(length, 3),
                half_beat_ambiguous=ambiguous and first_downbeat is None,
                bar_s=round(60/speed*beats_per_bar, 4), first_downbeat_s=round(float(bars[0]), 3),
                downbeat_margin=margin, beats=np.round(beats, 4).tolist(), downbeats=np.round(bars, 4).tolist(),
                sections=sections(bands, bars, length, shift))


def analyze(cat, name, bpm=None, beats_per_bar=4, first_downbeat=None):
    """Analyse a file inside the data root. The result is shared by every edit that uses it."""
    path = (cat.cfg.root/name).resolve()
    require(path.is_relative_to(cat.cfg.root) and path.is_file(), "Local score unavailable.",
            "Give a path inside the data root, such as music/score.wav.")
    require(bpm is None or 30 <= bpm <= 300, "Use a tempo from 30 to 300 BPM.")
    require(type(beats_per_bar) is int and 1 <= beats_per_bar <= 12, "Use 1 to 12 beats per bar.")
    require(first_downbeat is None or first_downbeat >= 0, "Use a downbeat time inside the track.")
    content = file_hash(path)
    key = digest(VERSION, content, bpm, beats_per_bar, first_downbeat)
    result = cat.get("music_grid", key)
    if result is None:
        raw = cat.cfg.ff("-i", path, "-map", "0:a:0", "-ac", 1, "-ar", RATE, "-f", "f32le", "-")
        result = measure(np.frombuffer(raw, np.float32), bpm, beats_per_bar, first_downbeat)
        # Keep the origin with the result, since the key alone cannot be read back.
        result["source"] = dict(analyzer="music", version=VERSION, file=path.relative_to(cat.cfg.root).as_posix(),
                                sha256=content, computed=time.time(),
                                settings=dict(bpm=bpm, beats_per_bar=beats_per_bar, first_downbeat=first_downbeat))
        cat.put("music_grid", key, result)
    return result


def cue_times(cue, total):
    """Resolve a cue length of "end" to the rest of the film."""
    at, start, seconds, *fades = cue
    return [at, start, total-at if seconds == "end" else seconds, *fades]


def on_timeline(beats, cues, bpm):
    """Move track beats to the edit clock. Continue the pulse through gaps and past both ends."""
    period, out = 60/bpm, []
    for start, inside, seconds, *_ in sorted(cue_times(cue, 185) for cue in cues):
        for b in beats:
            t = start+b-inside
            if start-.01 <= t <= start+seconds and (not out or t-out[-1] > period*.5):
                while out and t-out[-1] > period*1.5:
                    out.append(out[-1]+period)
                out.append(t)
    require(out, "The music cues contain no beats.")
    while out[0] > period*.5:
        out.insert(0, out[0]-period)
    while out[-1] < 185:
        out.append(out[-1]+period)
    return out


def fit(cat, script):
    """Convert cut lengths such as "2 bars" or "3 beats" to frame-accurate seconds."""
    if not any(isinstance(cut[2], str) for cut in script["cuts"]):
        return script
    options = script.get("grid", {})
    require(isinstance(options, dict) and set(options) <= {"bpm", "beats_per_bar", "first_downbeat"},
            "Use bpm, beats_per_bar and first_downbeat in grid.")
    grid = analyze(cat, script["music"], **options)
    beats = on_timeline(grid["beats"], script["cues"], grid["bpm"])
    elapsed, cuts = 0, []
    for i, (number, start, length, *rest) in enumerate(script["cuts"], 1):
        if isinstance(length, str):
            found = re.fullmatch(r"(\d+(?:\.\d+)?) ?(bar|beat)s?", length.strip())
            count = float(found[1])*(grid["beats_per_bar"] if found[2] == "bar" else 1) if found else 0
            require(count >= 1 and count == int(count), f"Use whole beats on shot {i}, such as 2 bars or 3 beats.")
            here = int(np.argmin(np.abs(np.array(beats)-elapsed/1000)))
            require(here+int(count) < len(beats), "Trip edits must run for at most three minutes.")
            end = round(round(beats[here+int(count)]*30)*1000/30)
            length = (end-elapsed)/1000
        cuts.append([number, start, length, *rest])
        elapsed += round(length*1000)
    return dict(script, cuts=cuts)
