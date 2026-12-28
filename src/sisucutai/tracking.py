"""Combine activity-specific camera decisions with world-stabilised X4 measurements."""
from bisect import bisect_right
from contextlib import contextmanager
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import camera, luna, providers, viewpoint
from .core import ROOT, SPHERICAL_KINDS, digest, require

SIDE = 640
FOV = 260
CENTRE = (SIDE - 1) / 2
FOCAL = SIDE / 2 / math.tan(math.radians(FOV / 4))
# Read the v1 signature solely to locate earlier motion measurements and overrides.
PROMPT = (ROOT / "templates/mount-prompt.txt").read_text(encoding="utf-8-sig")
LEGACY_MOUNTS = ["helmet", "selfie", "observer", "unknown"]
SCHEMA = dict(type="object", required=["mount", "confidence", "evidence"], additionalProperties=False,
              properties=dict(mount=dict(type="string", enum=LEGACY_MOUNTS),
                              confidence=dict(type="number", minimum=0, maximum=1),
                              evidence=dict(type="string", maxLength=320)))


@contextmanager
def video(path):
    cap = cv2.VideoCapture(str(path))
    try:
        require(cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) > 0, "Cannot read tracking projection.")
        yield cap
    finally:
        cap.release()


def mount_key(a):
    return digest(a["sha256"], a.get("proxy", a)["sha256"], a["range"], SIDE, FOV,
                  "first-60s-six448-v1", luna.MODEL, luna.EFFORT, PROMPT, SCHEMA)


def bearings(pixels):
    """Inverse of reframe360's curve=2 projection. Axes are right, forward and down."""
    x, y = ((np.asarray(pixels, dtype=float) - CENTRE) / FOCAL).T
    r2 = x*x + y*y
    return np.column_stack((2*x, -2*y, 1-r2)) / (1+r2[:, None])


def directions():
    yaw, slope = np.radians(np.mgrid[-180:180:5, -10:46:10].reshape(2, -1))
    return np.array([np.sin(yaw)*np.cos(slope), np.cos(yaw)*np.cos(slope), np.sin(slope)])


DIRECTIONS = directions()
Y, X = np.ogrid[:SIDE, :SIDE]
RADIUS = np.hypot(X-CENTRE, Y-CENTRE) / FOCAL
RING = ((RADIUS > .7) & (RADIUS < 1.94)).astype("uint8")


def heading(p, q):
    """Vote for camera translation by matching observed motion on the sphere.

    For a fixed landscape and translation d, flow is proportional to p*(p.d)-d.
    Balance the votes around the camera so one textured tree cannot dominate.
    """
    tangent = q - p * (p*q).sum(axis=1, keepdims=True)
    tangent /= np.maximum(1e-8, np.linalg.norm(tangent, axis=1, keepdims=True))
    sectors = (np.arctan2(p[:, 0], p[:, 1]) * 6 / np.pi + 6).astype(int) % 12
    counts = np.bincount(sectors)
    if len(p) < 14 or np.count_nonzero(counts) < 5:
        return None
    dots = np.einsum("ij,jk->ik", p, DIRECTIONS)
    predicted = -np.einsum("ij,jk->ik", tangent, DIRECTIONS)
    agreement = predicted / np.sqrt(np.maximum(1e-8, 1-dots*dots))
    score = np.average(agreement, weights=1/np.maximum(counts[sectors], 5), axis=0)
    best = score.argmax()
    x, y, down = DIRECTIONS[:, best]
    return math.degrees(math.atan2(x, y)), math.degrees(math.asin(down)), float(score[best])


def motion(prev, frame):
    # Reject nearby dark gear and stationary background at a stop.
    brightness = cv2.blur(prev, (15, 15))
    # Keep road or trail features when the scene is darker than a snow field.
    threshold = min(95, max(24, int(cv2.mean(brightness, mask=RING)[0]*.63)))
    mask = RING & (brightness > threshold)
    points = cv2.goodFeaturesToTrack(prev, 360, .005, 12, mask=mask)
    if points is None or len(points) < 14:
        return None
    dest, good, err = cv2.calcOpticalFlowPyrLK(prev, frame, points, None)
    back, check, _ = cv2.calcOpticalFlowPyrLK(frame, prev, dest, None)
    move = np.linalg.norm(points-dest, axis=2)
    valid = (good & check & (err < 28) & (np.linalg.norm(back-points, axis=2) < 1.6) & (move > .8))
    valid = valid.ravel().astype(bool)
    if valid.sum() < 14 or np.median(move[valid]) < 1.5:
        return None
    fit = heading(bearings(points[valid, 0]), bearings(dest[valid, 0]))
    if fit is None or fit[2] < .59:
        return None
    yaw, slope, confidence = fit
    return yaw, -np.clip(slope*.65+4, 9, 24), 110, confidence


def subject(frame):
    """Find the connected near rider against snow, ignoring detached bystanders and poles."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 2] < 108) | (hsv[:, :, 1] > 94)).astype("uint8")
    body = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    _, labels, stats, centres = cv2.connectedComponentsWithStats(body)
    weights = []
    for i, ((x, y, w, h, area), (cx, cy)) in enumerate(zip(stats[1:], centres[1:]), 1):
        radius = math.hypot(cx-CENTRE, cy-CENTRE) / FOCAL
        if 1600 < area < SIDE**2 * .38 and .38 < radius < 2.45 and min(w, h) > 28:
            weights.append((area / max(1, radius), i))
    if not weights:
        return None
    _, i = max(weights)
    y, x = np.where(labels == i)
    dx, dy = x-CENTRE, CENTRE-y
    yaw = math.atan2(np.median(dx), np.median(dy))
    # Radial distance gives elevation. Extend the top if the crown leaves the map.
    radius = np.hypot(dx, dy) / FOCAL
    low, high = np.percentile(radius, [2, 99])
    top = math.degrees(2*math.atan(high)) - 90
    if x.min() < 3 or y.min() < 3 or x.max() >= SIDE-3 or y.max() >= SIDE-3:
        top = max(top+14, 58)
    # The tips can pass beneath the pole and continue past the nadir.
    bottom = max(-99, min(-87, math.degrees(2*math.atan(low)) - 132))
    pitch = (top+bottom)/2
    # Invert vertical coverage at 16:9 with room for the helmet and ski tips.
    half = math.radians((top-bottom)/2 + 12)
    fov = math.degrees(4*math.atan(math.tan(half/2) * 16/9))
    return math.degrees(yaw), pitch, np.clip(fov, 161, 238), min(1., len(x)/8500)


def measurements(path, start, end, signal):
    prev = None
    with video(path) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1, round(fps/12))
        i = 0
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                require(ok and frame.shape[:2] == (SIDE, SIDE), "Invalid tracking frame.")
                if signal == "flow":
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    fit = motion(prev, gray) if prev is not None else None
                    prev = gray
                    t = start + round((i-step/2)*1000/fps)
                else:
                    fit = subject(frame)
                    t = start + round(i*1000/fps)
                if fit and start <= t < end:
                    yield t, *fit
            i += 1
        require(i and abs(i/fps*1000 - (end-start)) < 250, "Incomplete tracking projection.")


def smooth(samples, mount):
    """Filter isolated motions, then smooth on the sphere across the yaw seam."""
    if len(samples) < 4:
        return []
    rows = np.asarray(samples, dtype=float)
    times = rows[:, 0]
    active = np.searchsorted(times, times+245) - np.searchsorted(times, times-245) >= 4
    rows = rows[active]
    times = rows[:, 0]
    points = []
    for t, *_ in rows:
        std = 320 if mount == "helmet" else 140
        local = rows[np.searchsorted(times, t-3*std):np.searchsorted(times, t+3*std)]
        weights = local[:, 4] * np.exp(-.5*((local[:, 0]-t)/std)**2)
        heading = np.average(np.exp(1j*np.radians(local[:, 1])), weights=weights)
        if abs(heading) < .75:
            continue
        pitch = np.average(local[:, 2], weights=weights) if mount == "helmet" else np.mean(local[:, 2])
        fov = np.percentile(local[:, 3], 90)
        points.append([int(t), round(float(np.angle(heading, deg=True)), 2),
                       round(float(pitch), 2), round(float(fov), 2)])
    return points


def span(track, peak):
    """Only steer from a reliable motion run near this event. Stops use the scene view."""
    if not track or not track["points"]:
        return None
    data = np.asarray(track["points"])
    i = np.argmin(abs(data[:, 0]-peak))
    if abs(data[i, 0]-peak) > 900:
        return None
    breaks = np.flatnonzero(np.diff(data[:, 0]) > 1200) + 1
    run = data[max(breaks[breaks <= i], default=0):min(breaks[breaks > i], default=len(data))]
    return run if len(run) >= 3 else None


def aim(values):
    yaw, pitch, fov = map(float, values)
    return dict(yaw=round((yaw + 180) % 360 - 180, 2), pitch=round(pitch, 2), roll=0, fov=round(fov, 2))


def interpolate(run, times):
    yaw = np.unwrap(run[:, 1], period=360)
    return np.column_stack([np.interp(times, run[:, 0], v) for v in (yaw, run[:, 2], run[:, 3])])


def segment_at(track, peak):
    segments = track.get("segments", [])
    if not segments:
        return None
    i = bisect_right(segments, peak, key=lambda s: s["start_ms"]) - 1
    return segments[i] if i >= 0 and peak < segments[i]["end_ms"] else None


def hint(track, t):
    """Keep editor-specific overrides out of observations shared across projects."""
    seg = segment_at(track, t)
    if not seg:
        return {}
    item = min(seg["samples"], key=lambda x: abs(x["t"]-t))
    return {k: item[k] for k in ("inferred_mount", "mount_confidence", "activity", "setting",
                                 "intent", "target", "target_confidence")}


def anchor_run(segment, peak, *, stereographic=False):
    """Hold social and detail shots. Follow only nearby, consistent subject anchors."""
    samples = segment["samples"]
    i = min(range(len(samples)), key=lambda j: abs(samples[j]["t"]-peak))
    target = viewpoint.target_aim(samples[i], stereographic=stereographic)
    if not target:
        return None
    points = [[samples[i]["t"], *target]]
    if segment["mode"] in ("follow", "full_body", "action", "equipment"):
        for step in (-1, 1):
            prev = target
            for j in range(i+step, len(samples) if step == 1 else -1, step):
                item = samples[j]
                aim_at = viewpoint.target_aim(item, stereographic=stereographic)
                if not aim_at or abs((aim_at[0]-prev[0]+180)%360-180) > 65:
                    break
                points.append([item["t"], *aim_at])
                prev = aim_at
    return np.array(sorted(points))


def resolve(track, peak):
    if not track:
        return None, None
    seg = segment_at(track, peak)
    if seg is None:  # Frozen selections from the first camera release.
        if "segments" in track:
            return dict(mount="unknown", mode="scene", review=True), None
        run = span(track, peak)
        return dict(mount=track.get("mount", "unknown"), mode=track["mode"] if run is not None else "scene",
                    review=run is None), run
    item = min(seg["samples"], key=lambda x: abs(x["t"]-peak))
    info = {k: item[k] for k in ("mount", "inferred_mount", "placement", "mount_confidence", "overridden",
                                  "activity", "setting", "target", "target_confidence", "evidence", "mode")}
    info.update(sample_ms=item["t"], start_ms=seg["start_ms"], end_ms=seg["end_ms"],
                handling=item.get("handling", False), review=item.get("handling", False) or item["mount"] == "unknown")
    if track["kind"] == "flat":
        return dict(info, source="original", mode="fit"), None
    run = span(seg, peak)
    if run is not None:
        return dict(info, source=seg["signal"]), run
    if seg["signal"] == "flow" and item["intent"] in ("action", "people", "detail"):
        info["mode"] = item["intent"]
    run = anchor_run(dict(seg, mode=info["mode"]), peak, stereographic=track["kind"] != "x4")
    if run is None:
        return dict(info, mode="scene", source="original", review=True), None
    return dict(info, source="visual", review=bool(seg["signal"]) or info["review"]), run


def describe(track, peak):
    info, run = resolve(track, peak)
    if run is not None:
        info.update(aim(interpolate(run, [peak])[0]))
    return info


def path(track, start, end, peak):
    _, run = resolve(track, peak)
    if run is None:
        return None
    times = np.unique(np.r_[start, run[(run[:, 0] > start) & (run[:, 0] < end), 0], end])
    values = interpolate(run, times)
    # Split the worst remaining linear approximation first. Preserve turn extrema.
    keep = [0, len(times)-1]
    while len(keep) < 64:
        estimate = np.column_stack([np.interp(times, times[keep], v[keep]) for v in values.T])
        error = np.max(abs(estimate-values) / [2.4, 1.7, 3.0], axis=1)
        if error.max() <= 1:
            break
        keep.append(int(error.argmax()))
        keep.sort()
    return [dict(offset_ms=int(times[i])-start, **aim(values[i])) for i in keep]


VERSION = "activity-3"


def cache_id(a, override, model=luna.MODEL):
    return digest(VERSION, viewpoint.key(a, model), override)


def stored(cat, a, choice):
    """The current service's track, otherwise the one made with the other service."""
    return next((track for m in providers.models(cat)
                 if (track := cat.get("tracking", cache_id(a, choice, m))) is not None), None)


def option_key(project, a):
    # Keep editor overrides independent of the current inference schema.
    source = mount_key(a) if a["kind"] in SPHERICAL_KINDS else digest(a["sha256"], a["range"])
    return project+"/"+source


def legacy(cat, a, choice):
    # The original tracking cache predates world-stabilised GoPro views.
    if a["kind"] in ("x4", "equirect"):
        return cat.get("tracking", digest("snow-1", mount_key(a), choice))


def saved(cat, a, project):
    if not providers.service(cat.cfg) or not a.get("sha256") or (
            a["kind"] == "x4" and not a.get("proxy")):
        return None
    override = cat.get("mount_override", option_key(project, a), "auto")
    return stored(cat, a, override) or legacy(cat, a, override)


def current(cat, a, project):
    choice = cat.get("mount_override", option_key(project, a), "auto")
    return any(cat.db.execute("SELECT 1 FROM records WHERE category='tracking' AND id=?",
                              (cache_id(a, choice, m),)).fetchone() for m in providers.MODELS)


def summary(track):
    result = {k: v for k, v in track.items() if k not in ("points", "segments")}
    if "segments" in track:
        result["segments"] = []
        for seg in track["segments"]:
            brief = {k: v for k, v in seg.items() if k not in ("points", "samples")}
            brief["measurements"] = len(seg["points"])
            brief["min_mount_confidence"] = min(r["mount_confidence"] for r in seg["samples"])
            brief["min_target_confidence"] = min(r["target_confidence"] for r in seg["samples"])
            for name in ("activity", "setting", "target"):
                brief[name] = list(dict.fromkeys(row[name] for row in seg["samples"]))
            brief["placement"] = seg["samples"][0]["placement"]
            result["segments"].append(brief)
    return result


def split(a, labels, override):
    """Use midpoint boundaries. Do not pan from one subject or placement into another."""
    lo, hi = a["range"]
    segments = []
    for i, label in enumerate(labels):
        item = viewpoint.decide(label, override)
        # A single weak disagreement surrounded by the same placement is suspect.
        if (override == "auto" and 0 < i < len(labels)-1 and label["mount_confidence"] < .85
                and labels[i-1]["mount"] == labels[i+1]["mount"] != label["mount"]
                and min(labels[i-1]["mount_confidence"], labels[i+1]["mount_confidence"]) >= .85):
            item = viewpoint.decide(label, labels[i-1]["mount"])
            item.update(overridden=False, inferred_mount=label["mount"])
        if a["kind"] == "flat":
            item["signal"] = None
        signature = {name: item[name] for name in ("mount", "mode", "signal", "handling")}
        if not segments or any(segments[-1][k] != v for k, v in signature.items()):
            start = lo if not i else (label["t"]+labels[i-1]["t"]+1)//2
            if segments:
                segments[-1]["end_ms"] = start
            segments.append(dict(start_ms=start, end_ms=hi, samples=[], points=[], **signature))
        segments[-1]["samples"].append(item)
    return segments


def measure(cat, a, signal, check):
    """Separate the physical measurements from the mounting and activity policy."""
    key = digest("motion-2", a["sha256"], a.get("proxy", a)["sha256"], a["range"], SIDE, FOV, signal)
    key = camera.projection_key(a, key)
    key = camera.preview_key(a, key)
    points = cat.get("motion", key)
    if points is not None:
        return points
    old = legacy(cat, a, "auto")
    if old and old["mode"] == ("descent" if signal == "flow" else "full_body"):
        points = old["points"]
    else:
        samples = []
        lo, hi = a["range"]
        with tempfile.TemporaryDirectory(dir=cat.cfg.root) as tmp:
            for start in range(lo, hi, 60000):
                check()
                end = min(start + 60000, hi)
                if end-start < 100:
                    break
                keys = [dict(t=t/1000, pitch=-90, yaw=0, fov=FOV) for t in (start, end)]
                projection = Path(tmp)/"nadir.mp4"
                camera.native(cat.cfg, a, "reframe-clip", projection, keys, size=(SIDE, SIDE))
                check()
                samples.extend(measurements(projection, start, end, signal))
                projection.unlink()
        points = smooth(samples, "helmet" if signal == "flow" else "selfie")
    cat.put("motion", key, points)
    return points


def adapt(point, mode):
    t, yaw, pitch, fov = point
    if mode == "route":
        return [t, yaw, round(pitch*.45, 2), 116]
    if mode == "equipment":
        return [t, yaw, round(7 + pitch*.35, 2), 130]
    if mode == "follow":
        return [t, yaw, round(pitch*.55-13, 2), 154]
    return point


def calculate(cat, a, override, usage, check):
    labels = viewpoint.infer(cat, a, usage, check)
    require(labels, "No usable camera evidence.")
    segments = split(a, labels, override)
    for signal in {s["signal"] for s in segments if s["signal"]}:
        points = measure(cat, a, signal, check)
        for seg in segments:
            if seg["signal"] == signal:
                start = bisect_right(points, seg["start_ms"]-1, key=lambda p: p[0])
                end = bisect_right(points, seg["end_ms"]-1, key=lambda p: p[0])
                seg["points"] = [adapt(p, seg["mode"]) for p in points[start:end]]
                if not seg["points"] and all(r["intent"] == "action" for r in seg["samples"]):
                    seg["mode"] = "action"
                    for row in seg["samples"]:
                        row["mode"] = "action"
    mounts = {s["mount"] for s in segments}
    modes = {s["mode"] for s in segments}
    return dict(version=VERSION, kind=a["kind"], segments=segments,
                mount=next(iter(mounts)) if len(mounts) == 1 else "mixed",
                mode=next(iter(modes)) if len(modes) == 1 else "mixed",
                measurements=sum(len(s["points"]) for s in segments), samples=len(labels),
                mount_override=override)


def ensure(cat, project, a, override=None, usage=None, check=lambda: None):
    service = providers.service(cat.cfg)
    require(service, "Camera analysis needs the Codex or Claude backend.")
    require(override in (None, "auto", *viewpoint.MOUNTS), "Unsupported placement override.")
    option = option_key(project, a)
    choice = override or cat.get("mount_override", option, "auto")
    track = stored(cat, a, choice)
    cached = track is not None
    if not cached:
        cat.check_media(project, [a])
        threads = cv2.getNumThreads()
        try:
            cv2.setNumThreads(min(threads, 3))
            track = dict(calculate(cat, a, choice, usage, check), model=service.model)
        finally:
            cv2.setNumThreads(threads)
        cat.check_media(project, [a])
        cat.put("tracking", cache_id(a, choice, service.model), track)
    if override is not None:
        cat.put("mount_override", option, choice)
    return dict(asset_id=a["asset_id"], cached=cached, **summary(track))


def analyze(cat, project, asset=None, mount=None):
    inv = cat.get("manifest", project)
    require(inv, "Inventory required.")
    require(not mount or asset, "Specify one recording with --asset to change its mount.")
    selected = [a for aid, a in inv["assets"].items() if not asset or aid == asset]
    require(not asset or selected, "Unknown recording.")
    usage = []
    items = [ensure(cat, project, a, mount, usage.append) for a in selected]
    return dict(items=items, vision_calls=len(usage), usage=usage)


def attach(cat, project, inv, items):
    """Freeze the selected tracks with the edit. Preserve the original model observations."""
    tracks = {}
    for aid in {c["asset_id"] for c in items}:
        track = saved(cat, inv["assets"][aid], project)
        if track:
            tracks[aid] = track
    for c in items:
        track = tracks.get(c["asset_id"])
        if not track:
            continue
        for hit in [c, *c["alternatives"]]:
            hit["camera"] = describe(track, hit["peak_ms"])
        if "start_ms" in c["camera"]:
            c["start_ms"] = max(c["start_ms"], c["camera"]["start_ms"])
            c["end_ms"] = min(c["end_ms"], c["camera"]["end_ms"])
        if "yaw" in c["camera"]:
            yaw = c["camera"]["yaw"]
            c["proposed_view"] = min(camera.VIEWS, key=lambda v: abs((camera.VIEWS[v]["yaw"]-yaw+180)%360-180))
            c["other_views"] = [v for v in camera.VIEWS if v != c["proposed_view"]]
    return tracks
