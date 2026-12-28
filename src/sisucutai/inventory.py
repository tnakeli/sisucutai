"""Source discovery, bounded coverage and proxy clock verification."""
import hashlib
from datetime import datetime
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from fractions import Fraction

import numpy as np

from .core import ScoutError, digest, fingerprint, publish, require, run


def register(cat, project, source):
    source = source.resolve()
    require(source.is_dir(), "Sample folder missing.")
    require(cat.cfg.allows_source(source),
            "Source and data folders overlap.", "Choose separate folders.")
    require(cat.get("source", project, str(source)) == str(source), "Project already has a different source.")
    cat.put("source", project, str(source))
    return {"project_id": project}


def files(root):
    def failed(exc):
        raise ScoutError("SCAN_INCOMPLETE", "A source directory could not be enumerated.",
                         "Restore access and rescan. The previous inventory is retained.", 1) from exc

    for folder, dirs, names in os.walk(root, followlinks=False, onerror=failed):
        def safe(name):
            p = Path(folder, name)
            attr = getattr(p.lstat(), "st_file_attributes", 0)
            return not (attr & stat.FILE_ATTRIBUTE_REPARSE_POINT or p.is_symlink()) and p.resolve().is_relative_to(root)

        dirs[:] = sorted(n for n in dirs if safe(n) and n not in (".vs-data", "__pilot_demo__")
                         and not (Path(folder, n) / "scout.sqlite").exists()
                         and not (Path(folder, n) / "database" / "scout.sqlite").exists())
        for name in sorted(names):
            p = Path(folder, name)
            if safe(name) and p.is_file() and p.suffix.lower() in (".insv", ".lrv", ".mov", ".mp4", ".mkv", ".avi", ".mts", ".360"):
                if name.lower() == "draft.mp4" and (p.parent / "plan.json").exists():
                    continue
                yield p


def pair_key(path):
    m = re.fullmatch(r"(VID|LRV)_(\d{8})_(\d{6})_(00|01|11)_(\d+)", path.stem, re.I)
    if m:
        original = path.suffix.lower() == ".insv"
        if (m[1].upper() == ("VID" if original else "LRV") and (m[4] == "00") == original):
            return path.parent, m[2], m[3], m[5]


def compatible_clocks(a, proxy):
    """Some X4 pairs stamp the next second on the LRV. Audio anchors still have to match."""
    first, second = a["creation_time"], proxy["creation_time"]
    if not first or not second or first == second:
        return True
    try:
        offset = abs((datetime.fromisoformat(first) - datetime.fromisoformat(second)).total_seconds())
    except (ValueError, TypeError):
        return False
    return bool(offset <= 1 and a["audio"] and proxy["audio"]
                and abs(a["duration_ms"]-proxy["duration_ms"]) <= 40)


def coverage(assets, requested, budget=600_000):
    require(len(assets) <= 3, "Too many recordings.", "Choose up to three logical recordings.", "PILOT_LIMIT")
    pending = []
    for key, a in assets.items():
        if key in requested:
            r = requested[key]
            require(isinstance(r, list) and len(r) == 2 and all(type(x) is int for x in r)
                    and 0 <= r[0] < r[1] <= a["duration_ms"], "Invalid range.", "Use [in_ms, out_ms) within the clip.")
            a["range"] = r
            budget -= r[1] - r[0]
        else:
            pending.append(a)
    require(budget >= len(pending), "Pilot exceeds 600 seconds.", "Shorten explicit ranges.", "PILOT_LIMIT")
    for count, a in enumerate(sorted(pending, key=lambda a: a["duration_ms"])):
        length = min(a["duration_ms"], budget // (len(pending) - count))
        a["range"] = [0, length]
        budget -= length


def stitched_timing(cfg, path, media):
    """Resolve conflicting MP4 durations against the final presentation timestamps."""
    rate = Fraction(media["nominal_rate"])
    count = int(media.get("nb_frames", 0))
    require(rate > 0, "Invalid spherical frame rate.")
    if not count or abs(count / rate - media["duration_ms"] / 1000) <= 1 / rate:
        return
    start = media["start_s"]
    tail = max(start, start + media["duration_ms"] / 1000 - 2)
    packets = cfg.probe(path, "-select_streams", str(media["video_index"]), "-read_intervals",
                        f"{tail:.6f}%", "-show_entries", "packet=pts_time,duration_time,flags")
    last = max((p for p in packets.get("packets", []) if "pts_time" in p
                and "D" not in p.get("flags", "")), key=lambda p: float(p["pts_time"]), default=None)
    require(last is not None, "Could not verify the end of the spherical recording.")
    pts = float(last["pts_time"]) - start
    require(pts >= 0, "Invalid spherical presentation timestamp.")
    media["last_frame_s"] = pts
    media["duration_ms"] = round(1000 * (pts + (float(last.get("duration_time", 0)) or 1 / rate)))


def inspect_max(cfg, path, media, streams, videos):
    """Verify a real projection and use only frames present on both MAX strips."""
    gpmd = [s["index"] for s in streams if s["codec_type"] == "data" and s.get("codec_tag_string") == "gpmd"]
    require(len(videos) == 2 and len(gpmd) == 1, "Expected two GoPro MAX strips and one GPMF track.")
    with tempfile.TemporaryDirectory(dir=cfg.root) as tmp:
        sheet = Path(tmp) / "inspect.jpg"
        result = json.loads(run([cfg.tool("reframe360_max"), "recording", "inspect", path,
                                 "--original", "--frames", 0, "-o", sheet]))
        require(sheet.is_file() and sheet.stat().st_size and isinstance(result, dict)
                and result.get("camera") == "GoPro MAX" and result.get("looked_at") == str(path)
                and result.get("shown_frames") == [0], "Unexpected GoPro MAX inspection result.")
    # Native inspection reports seconds and fps rounded to hundredths. Keep the exact video clock.
    frames = result["frame_count"]
    rate = Fraction(media["frame_rate"])
    require(type(frames) is int and frames > 0 and frames == min(int(s["nb_frames"]) for s in videos)
            and all(type(result[k]) in (int, float) for k in ("frames_per_second", "seconds"))
            and abs(float(rate) - result["frames_per_second"]) <= .0051
            and abs(float(frames / rate) - result["seconds"]) <= .0051,
            "GoPro MAX video timing disagrees with native inspection.")
    media.update(duration_ms=round(1000 * frames / rate), paired_frames=frames, spherical=True,
                 equirect=False, second_video_index=videos[1]["index"], gravity_track=gpmd[0],
                 mapping={"verified": True, "projection": "gopro_eac"})


def inspect(cfg, path):
    info = cfg.probe(path)
    videos = [s for s in info["streams"] if s["codec_type"] == "video"
              and not s.get("disposition", {}).get("attached_pic")]
    require(videos, "No video stream.")
    v = videos[0]
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    fmt = info["format"]
    rotation = next((d["rotation"] for d in v.get("side_data_list", []) if "rotation" in d),
                    v.get("tags", {}).get("rotate", 0))
    fps = v["avg_frame_rate"] if v.get("avg_frame_rate", "0/0") != "0/0" else v["r_frame_rate"]
    duration = round(float(v.get("duration") or fmt["duration"]) * 1000)
    require(duration > 0 and Fraction(fps) > 0, "Invalid timing.")
    stereo = any(d.get("side_data_type") == "Stereo 3D" and d.get("type") != "2D"
                 for d in v.get("side_data_list", []))
    media = dict(path=str(path), quick=fingerprint(path), duration_ms=duration,
                video_index=v["index"], start_pts=int(v.get("start_pts", 0)), time_base=v["time_base"],
                start_s=float(v.get("start_time", 0)), format_start=float(fmt.get("start_time", 0)),
                frame_rate=fps, nominal_rate=v["r_frame_rate"], rotation=int(rotation) % 360,
                sar=v.get("sample_aspect_ratio", "1:1"), width=v["width"], height=v["height"],
                layout=[[s["width"], s["height"]] for s in videos],
                colour={k: v.get(k) for k in ("color_range", "color_space", "color_transfer", "color_primaries")},
                creation_time=fmt.get("tags", {}).get("creation_time"),
                spherical=any("projection" in d or "spherical" in str(d.get("side_data_type", "")).lower()
                              for d in v.get("side_data_list", [])),
                stereo=stereo,
                equirect=not stereo and any(d.get("projection") == "equirectangular"
                                           and all(d.get(axis, 0) == 0 for axis in ("yaw", "pitch", "roll"))
                                           for d in v.get("side_data_list", [])),
                audio={k: audio.get(k) for k in ("sample_rate", "channels", "channel_layout", "start_time")}
                if audio else None)
    if path.suffix.lower() == ".360":
        inspect_max(cfg, path, media, info["streams"], videos)
    elif path.suffix.lower() == ".mp4" and panorama_layout(media):
        media["nb_frames"] = v.get("nb_frames", 0)
        if media["equirect"]:
            stitched_timing(cfg, path, media)
    return media


def panorama_layout(a):
    return (len(a["layout"]) == 1 and a["width"] == 2*a["height"] and not a["rotation"]
            and not a.get("stereo"))


def spherical_mp4(cfg, path, media, choice):
    """Only an untagged, upright mono panorama can use a project decision."""
    if media.get("equirect"):
        require(panorama_layout(media), "Unsupported equirectangular layout.")
        return True
    if media["spherical"] or not panorama_layout(media):
        return False
    media["projection_choice"] = choice
    if choice != "equirect":
        return False
    stitched_timing(cfg, path, media)
    return True


def check_colour(a):
    colour = a["colour"]
    require(colour["color_transfer"] not in ("smpte2084", "arib-std-b67")
            and colour["color_primaries"] != "bt2020" and not str(colour["color_space"]).startswith("bt2020"),
            "HDR or wide gamut needs an explicit SDR conversion.")


def pcm(cfg, a, start, end):
    """Align the audio to the video origin even when the audio stream starts late."""
    t = a["start_s"] + start / 1000
    return np.frombuffer(cfg.ff("-ss", max(0, t - a["format_start"]), "-copyts", "-i", a["path"],
                                "-map", "0:a:0", "-af", f"asetpts=PTS-({t})/TB,aresample=8000:first_pts=0",
                                "-t", (end - start) / 1000, "-ac", 1, "-f", "s16le", "-"), dtype="<i2")


def correlate(original, proxy):
    """Positive lag means the matching event occurs later on the proxy clock."""
    n = min(len(original), len(proxy))
    if n < 800:
        return None
    x, y = (v[:n].astype(float) - v[:n].mean() for v in (original, proxy))
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    if norm < n * 16:
        return None
    c = np.fft.irfft(np.fft.rfft(y, 2*n) * np.fft.rfft(x, 2*n).conj(), 2*n) / norm
    lags = np.arange(-min(n // 4, 2000), min(n // 4, 2000) + 1)
    peak = lags[np.argmax(c[lags])]
    strength = c[peak]
    other = c[lags[abs(lags - peak) > 80]].max()
    if strength < 0.6 or strength - other < 0.07:
        return None
    return round(int(peak) / 8, 3)


def visual_lag(cfg, a, start, end):
    """Find a unique match in a short moving sequence, comparing the same lens.

    Only tiny greyscale arrays enter the local correlation. Never encode or
    pass these unprojected frames to the observation backend.
    """
    proxy = a["proxy"]
    fps = float(Fraction(proxy["nominal_rate"]))
    if proxy["nominal_rate"] != a["nominal_rate"] or fps < 10:
        return None
    window = min(end-start, 800)
    if window*fps < 12000:
        return None
    t = ((start+end-window)/2)/1000

    def frames(media):
        tile = "crop=iw/2:ih:0:0," if len(media["layout"]) == 1 else ""
        raw = cfg.ff("-ss", max(0, t + media["start_s"] - media["format_start"]),
                     "-t", window/1000, "-threads", 2, "-i", media["path"],
                     "-map", f"0:{media['video_index']}", "-vf", tile+"scale=48:48:flags=area,format=gray",
                     "-fps_mode", "passthrough", "-f", "rawvideo", "-")
        # Ignore the circular border. Large static edges must not establish a match.
        return np.frombuffer(raw, np.uint8).reshape((-1,48,48))[:,9:-9,9:-9].astype(float)

    original, small = frames(a), frames(proxy)
    n = min(len(original), len(small))
    if n < 10:
        return None
    x, y = np.diff(original[:n], axis=0), np.diff(small[:n], axis=0)
    x = x[3:-3]
    if x.std() < 3:
        return None
    scores = []
    for lag in range(-3,4):
        sample = y[3+lag:3+lag+len(x)]
        norm = np.linalg.norm(x)*np.linalg.norm(sample)
        scores.append(float(np.sum(x*sample)/norm) if norm else 0)
    top, runner_up = sorted(scores, reverse=True)[:2]
    if top < .75 or top-runner_up < .12:
        return None
    return round((scores.index(top)-3)*1000/fps, 3)


def align(cfg, a):
    p = a["proxy"]
    lo, hi = a["range"]
    size = min(1500, (hi - lo) // 3)
    result = dict(verified=False, method="audio correlation", anchors=[], uncertainty_ms=None)
    if hi > p["duration_ms"] + 40 or size < 100:
        return result
    sound = bool(a["audio"] and p["audio"])
    if not sound:
        result["method"] = "lens motion correlation"
    offsets = []
    for start in [lo, (lo + hi - size) // 2, hi - size]:
        if sound:
            lag = correlate(*(pcm(cfg, media, start, start + size) for media in (a, p)))
        else:
            lag = visual_lag(cfg, a, start, start+size)
        result["anchors"].append({"start_ms": start, "lag_ms": lag})
        if lag is not None:
            offsets.append(lag)
    if len(offsets) == 3:
        drift = max(offsets) - min(offsets)
        # Native draft keyframes use original time directly. Only accept sub-frame clock error.
        half_frame = 500 / float(Fraction(p["nominal_rate"]))
        error = max(map(abs, offsets)) + (0.125 if sound else half_frame)
        result.update(drift_ms=drift, uncertainty_ms=error, offset_ms=sum(offsets)/3,
                      verified=drift <= 5 and error <= (min(15, half_frame) if sound else half_frame))
    return result


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def projection_question(assets):
    """Keep local paths out of the list shown to the editor."""
    pending = sorted(aid for aid, a in assets.items() if a.get("projection_choice") == "auto")
    if not pending:
        return {}
    return {"mp4_projection_question": {
        "asset_ids": pending,
        "recordings": {aid: {k: assets[aid][k] for k in ("width", "height", "duration_ms")} for aid in pending},
        "question": "Which of these untagged 2:1 MP4s are stitched, full-sphere 360° panoramas?",
        "hint": "Use --projection ASSET_ID=equirect or --projection ASSET_ID=flat with index or scan.",
    }}


def import_questions(assets, previous):
    """Return import questions without waiting for input inside the media job."""
    questions = projection_question(assets)
    ids = sorted(aid for aid, a in assets.items() if a["kind"] == "x4" and aid not in previous)
    if ids:
        questions["x4_lens_question"] = {
            "asset_ids": ids,
            "question": "Did you use bare lenses, lens guards or ND filters on the Insta360 X4 for these recordings? "
                        "You can also say if the setup varied or you are unsure.",
        }
    return questions


def projection_choices(previous, answers):
    """Resolve current asset IDs to content hashes before changing their projection."""
    choices = previous.get("mp4_projections", {}).copy()
    requested = set()
    for answer in answers:
        aid, _, choice = answer.partition("=")
        require(choice in ("flat", "equirect", "auto"), "Use --projection ASSET_ID=flat, equirect or auto.")
        asset = previous.get("assets", {}).get(aid)
        require(asset and "projection_choice" in asset, "Expected a current untagged 2:1 MP4 asset ID.",
                "Check the latest import result. Tagged and stereo recordings cannot be overridden.")
        content = asset["sha256"]
        require(content not in requested, "Supply one projection choice per recording.")
        requested.add(content)
        if choice == "auto":
            choices.pop(content, None)
        else:
            choices[content] = choice
    return choices, requested


def scan(cat, project, options=None, *, roots=None, verify=False, tick=None, projections=()):
    library = roots is not None
    require(library or not cat.get("roots", project), "Use index to rescan a library.")
    roots = roots if library else [cat.source(project)]
    cfg = cat.cfg
    for root in roots:
        require(root.is_dir() and root.resolve() == root, "Designated folder unavailable or redirected.")
    options = options if options is not None else cat.get("scan_options", project, {})
    require(isinstance(options, dict), "Expected an object keyed by relative filenames.")
    previous = cat.get("manifest", project, {})
    choices, requested = projection_choices(previous, projections)
    paths = {path: root for root in roots for path in files(root)}
    proxies = {p for p in paths if p.suffix.lower() == ".lrv"}
    # Keep optional MAX companions out of mandatory X4 pairing and clock alignment.
    max_originals = {(p.parent, p.stem.casefold()) for p in paths if p.suffix.lower() == ".360"}
    companions = {p for p in proxies if (p.parent, p.stem.casefold()) in max_originals}
    pairs_by_key = {}
    for proxy in sorted(proxies - companions):
        if pair_key(proxy):
            pairs_by_key.setdefault(pair_key(proxy), []).append(proxy)
    assets, ranges, problems, used, seen, identities = {}, {}, [], set(), set(), set()
    duplicates = reused = hashed = 0

    def identify(path):
        nonlocal reused, hashed
        quick = fingerprint(path)
        key = digest(os.path.normcase(str(path)))
        old = cat.get("file_fingerprint", key) if library and not verify else None
        if old and old["quick"] == quick:
            reused += 1
            return old["sha256"]
        hashed += 1
        content = file_hash(path)
        require(quick == fingerprint(path), "A file changed during discovery.", "Scan again.")
        if library:
            cat.put("file_fingerprint", key, dict(quick=quick, sha256=content))
        return content

    def metadata(path, content):
        # A previous importer may have cached only the first video track for these same bytes.
        if path.suffix.lower() == ".360":
            content = digest("max-inspect-v1", content, cfg.render_id("gopro_max"))
        saved = cat.get("stream_v3", content) if library and not verify else None
        if not saved and library and not verify:
            previous = cat.get("stream_v2", content) or cat.get("stream_v1", content)
            if previous and not previous.get("spherical"):
                saved = previous
        # Older probes omitted stereo layout. Never offer an override based on incomplete evidence.
        if (saved and path.suffix.lower() == ".mp4" and not saved.get("spherical")
                and "stereo" not in saved and panorama_layout(saved)):
            saved = None
        if saved:
            return dict(saved, path=str(path), quick=fingerprint(path))
        result = inspect(cfg, path)
        if library:
            cat.put("stream_v3", content, {k: v for k, v in result.items() if k not in ("path", "quick")})
        return result

    def issue(ref, reason):
        problems.append({"ref": ref, "reason": reason})

    for path, root in paths.items():
        if tick:
            tick()
        if path in proxies:
            continue
        rel = path.relative_to(root).as_posix()
        seen.add(rel)
        opt = options.get(rel, {})
        require(isinstance(opt, dict) and set(opt) <= {"kind", "range"}, "Invalid scan options.")
        ext = path.suffix.lower()
        kind = {".insv": "x4", ".360": "gopro_max"}.get(ext, "flat")
        require(opt.get("kind", kind) == kind, "Use the native camera type for .insv and .360 originals.")
        if ext not in (".insv", ".360", ".mov", ".mp4"):
            issue(digest(rel)[:12], "Unsupported container.")
            continue
        content = identify(path)
        key = kind + "-" + content[:20]
        if key in assets or (not library and key in identities):
            duplicates += 1
            if kind == "x4":
                used.update(pairs_by_key.get(pair_key(path), []))
            continue
        identities.add(key)
        require(library or len(identities) <= 3, "More than three recordings.",
                "Choose a smaller sample folder.", "PILOT_LIMIT")
        try:
            a = metadata(path, content)
            if (ext == ".mp4" and not opt.get("kind")
                    and spherical_mp4(cfg, path, a, choices.get(content, "auto"))):
                kind, key = "equirect", "equirect-" + content[:20]
                if key in assets:
                    duplicates += 1
                    continue
                a["mapping"] = {"verified": True}
            a.update(kind=kind, asset_id=key, sha256=content)
            check_colour(a)
            if kind == "flat":
                require(not a["spherical"] and (len(a["layout"]) == 1 or opt.get("kind") == "flat"),
                        "Ambiguous streams or spherical metadata. Inspect before overriding a multi-track file.")
            elif kind == "gopro_max":
                siblings = {path.with_suffix(".LRV"), path.with_suffix(".lrv")} & companions
                if len(siblings) == 1:
                    sibling = siblings.pop()
                    # The renderer verifies the pair before using any proxy pixels. A missing
                    # or unreadable companion must never disqualify an intact original.
                    try:
                        a["max_lrv"] = dict(path=str(sibling), quick=fingerprint(sibling), sha256=identify(sibling))
                    except (OSError, ScoutError):
                        pass
            elif kind == "x4":
                pairs = pairs_by_key.get(pair_key(path), [])
                used.update(pairs)
                require(len(pairs) == 1, "Missing or ambiguous LRV pair.")
                proxy_hash = identify(pairs[0])
                proxy = metadata(pairs[0], proxy_hash)
                check_colour(proxy)
                layout = a["layout"]
                w, h = layout[0]
                require((len(layout) == 2 and w == h and layout[1] == layout[0]
                         or len(layout) == 1 and w == 2*h)
                        and len(proxy["layout"]) == 1 and proxy["width"] == 2*proxy["height"],
                        "Unsupported X4 lens or proxy layout.")
                require(compatible_clocks(a, proxy), "Mismatched creation times.")
                proxy["sha256"] = proxy_hash
                a["proxy"] = proxy
            assets[key] = a
            if "range" in opt:
                ranges[key] = opt["range"]
        except (ScoutError, ValueError, KeyError, ZeroDivisionError) as exc:
            issue(key, str(exc) if isinstance(exc, ScoutError) else "Invalid stream metadata.")
    for p in proxies - companions - used:
        issue(digest(p.relative_to(paths[p]).as_posix())[:12], "Orphan LRV.")
    require(requested <= {a["sha256"] for a in assets.values() if "projection_choice" in a},
            "The selected MP4 changed, disappeared or is no longer eligible.", "Import again before choosing a projection.")
    require(set(options) <= seen, "Unknown relative path in scan options.", "Use forward slashes and exact case.")
    if library:
        for a in assets.values():
            a["range"] = [0, a["duration_ms"]]
    else:
        coverage(assets, ranges)
    for k, a in list(assets.items()):
        if tick:
            tick()
        if a["kind"] == "x4":
            sync_key = digest(a["sha256"], a["proxy"]["sha256"], a["range"])
            try:
                mapping = cat.get("sync", sync_key) or align(cfg, a)
                cat.put("sync", sync_key, mapping)
                require(mapping["verified"], "Unverified proxy clock. Check sound or motion at three anchors.")
                a["mapping"] = mapping
                require(cfg.tools["reframe360"], "Missing reframe360.")
            except ScoutError as exc:
                issue(k, str(exc))
                problems[-1]["mapping"] = cat.get("sync", sync_key)
                del assets[k]
    safe = [{k: v for k, v in a.items() if k not in ("path", "proxy", "max_lrv", "quick", "creation_time")}
            for a in assets.values()]
    summary = dict(asset_count=len(assets), kinds=[a["kind"] for a in safe], coverage=safe,
                   covered_ms=sum(a["range"][1]-a["range"][0] for a in safe),
                   unresolved=problems, duplicates=duplicates)
    identity = digest(sorted((k, a["range"], a.get("proxy", {}).get("sha256")) for k, a in assets.items()))
    manifest = dict(assets=assets, id=identity, summary=summary, mp4_projections=choices)
    if library:
        summary.update(reused_files=reused, hashed_files=hashed)
        return manifest
    cat.put("manifest", project, manifest)
    cat.put("scan_options", project, options)
    publish(cfg.analysis_dir(project) / "manifest.json", summary)
    from . import moments
    return summary | dict(moments=moments.update(cat, project, tick=tick)) | import_questions(
        assets, previous.get("assets", {}))
