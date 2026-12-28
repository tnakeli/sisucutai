"""Named trip edits with independent portrait and landscape cameras."""
import cv2
import numpy as np
from PIL import Image

from . import camera, music, recap, tracking, follow
from .core import SPHERICAL_KINDS, ScoutError, digest, identifier, load, publish, require

SIZES = {"16:9": (3840, 2160), "9:16": (2160, 3840)}
HD = {"16:9": (1920, 1080), "9:16": (1080, 1920)}


def output_size(data):
    """Stored plans made before explicit sizing always rendered at 1080p."""
    fallback = HD if "revision" in data else SIZES
    return tuple(data.get("size", fallback[data["script"]["aspect"]]))


def cache(cfg):
    folder = cfg.root/"cache"/"film"
    folder.mkdir(exist_ok=True, parents=True)
    return folder


def path_for(a, shot):
    """Share the exact measurement key with tracking-gap checks in cutcheck."""
    key = digest(a["sha256"], a.get("proxy", {}).get("sha256"), shot["source_in_ms"],
                 shot["source_out_ms"], shot["mode"], tracking.FOV, tracking.SIDE, "path1")
    return camera.preview_key(a, camera.projection_key(a, key))


def measure(cat, a, shot):
    """Measure only a trimmed move. Use the same physical measurements for both cuts."""
    mode = shot["mode"]
    key = path_for(a, shot)
    points = cat.get("film_motion", key)
    if points is None:
        lo = max(a["range"][0], shot["source_in_ms"]-400)
        hi = min(a["range"][1]-40, shot["source_out_ms"]+400)
        path = cache(cat.cfg)/(camera.tracking_video_key(cat.cfg, a, key)+".mp4")
        if not path.exists():
            tmp = path.with_suffix(".partial.mp4")
            keys = [dict(t=t/1000, pitch=-90, yaw=0, fov=tracking.FOV) for t in (lo, hi)]
            camera.native(cat.cfg, a, "reframe-clip", tmp, keys, size=(tracking.SIDE, tracking.SIDE))
            tmp.replace(path)
        raw = list(tracking.measurements(path, lo, hi, "flow" if mode == "route" else "skier"))
        points = tracking.smooth(raw, "helmet" if mode == "route" else "selfie")
        cat.put("film_motion", key, points)
    return points


def flow(keys):
    """Turn three or more manual keys into one continuous move.

    Easing every segment on its own would stop the camera at each key. Monotone slopes keep the speed
    through a key, hold still between equal keys and never swing past a requested angle.
    """
    at = np.array([k[0] for k in keys], float)
    step = np.diff(at)
    # Keep every requested time. Spend the remaining samples on the widest gaps.
    parts = np.ones(len(step), dtype=int)
    for _ in range(min(61, round(at[-1]/.08)+1)-len(keys)):
        parts[np.argmax(step/parts)] += 1
    spans = [np.linspace(a, b, n, endpoint=False) for a, b, n in zip(at, at[1:], parts)]
    x = np.concatenate([*spans, at[-1:]])
    index = np.clip(np.searchsorted(at, x, "right")-1, 0, len(at)-2)
    h, u = step[index], (x-at[index])/step[index]
    out = [x]
    for column in (1, 2, 3):
        v = np.array([k[column] for k in keys], float)
        if column == 1:
            v = np.unwrap(v, period=360)
        rate = np.diff(v)/step
        slope = np.zeros(len(v))
        for i in range(1, len(v)-1):
            a, b = rate[i-1], rate[i]
            if a*b > 0:
                p, q = 2*step[i]+step[i-1], step[i]+2*step[i-1]
                slope[i] = (p+q)/(p/a+q/b)
        out.append((2*u**3-3*u**2+1)*v[index]+(u**3-2*u**2+u)*h*slope[index]
                   +(3*u**2-2*u**3)*v[index+1]+(u**3-u**2)*h*slope[index+1])
    rows = np.array(out).T
    rounded = np.round(rows, 3)
    manual = np.r_[0, np.cumsum(parts)]
    rounded[manual] = rows[manual]
    return rounded.tolist()


def steer(shot, portrait, points):
    """Hold aim through whiteouts. Reject isolated large swings to trees and bystanders."""
    start, end = shot["source_in_ms"], shot["source_out_ms"]
    length = end-start
    mode, guide = shot["mode"], shot["guide"]
    if mode == "keys":
        require(2 <= len(guide) <= 64 and guide[0][0] == 0 and round(guide[-1][0]*1000) == length,
                "Manual keys must span the shot.")
        keys = [dict(offset_ms=round(t*1000), **tracking.aim([yaw, pitch, fov])) for t,yaw,pitch,fov in guide]
        require(all(a["offset_ms"] < b["offset_ms"] for a,b in zip(keys, keys[1:])), "Keys must increase.")
        require(all(-90 <= k["pitch"] <= 90 and 5 <= k["fov"] <= 340 for k in keys), "Invalid camera.")
        return keys
    require(mode in ("selfie", "route") and points, "No usable tracking. Supply manual camera keys.")
    points = np.asarray(points, dtype=float)
    if guide:
        points = points[abs((points[:,1]-guide[0]+180)%360-180) < (guide[3] if len(guide)>3 else 78)]
    require(len(points)>0, "Missing measurements near the requested direction.")
    times = np.linspace(start, end, min(64, max(3, round(length/240)+1)))
    values = tracking.interpolate(points, times)
    # Reject isolated jumps before low-pass filtering the unwrapped heading.
    yaw = values[:,0].copy()
    for i in range(1,len(yaw)-1):
        if abs(yaw[i]-yaw[i-1]) > 25 and abs(yaw[i-1]-yaw[i+1]) < 22:
            yaw[i] = (yaw[i-1]+yaw[i+1])*.5
    yaw = np.convolve(np.pad(yaw, 2, mode="edge"), [0.07,0.22,0.42,0.22,0.07], "valid")
    if mode == "selfie":
        pitch = np.clip(values[:,1].mean()+3, -36, -10)
        fov = 110 if portrait else np.clip(np.percentile(values[:,2], 70)-8, 166, 220)
    else:
        # Include the foreground under a head camera without aiming away from the turn.
        pitch, fov = (-31, 98) if portrait else (-34, 171)
    if guide and len(guide) >= 3:
        pitch, fov = guide[1:3]
    return [dict(offset_ms=round(t)-start, **tracking.aim([v,pitch,fov])) for t,v in zip(times,yaw)]


def compile_shots(inv, script):
    require(script["manifest"] == inv["id"], "The inventory has changed. Check the source IDs.")
    assets = recap.ordered(inv)
    elapsed = 0
    shots = []
    for i, (n, start, duration, mode, guide, reason) in enumerate(script["cuts"], 1):
        require(type(n) is int and 1 <= n <= len(assets), "Invalid source number.")
        a = assets[n-1]
        lo = round(start*1000)
        length = round(duration*1000)
        hi = lo+length
        if mode == "keys" and guide and guide[-1][0] == "end":
            guide = [*guide[:-1], [length/1000, *guide[-1][1:]]]
        require(a["range"][0] <= lo and hi <= a["range"][1] and length >= 200,
                f"Invalid trim on shot {i}.")
        require((mode in ("flat","track") and a["kind"] == "flat") or
                (mode in ("keys","route","selfie","track") and a["kind"] in SPHERICAL_KINDS and a["mapping"]["verified"]),
                "Camera and source mismatch.")
        require(all(s["asset_id"] != a["asset_id"] or hi <= s["source_in_ms"] or lo >= s["source_out_ms"]
                    for s in shots), "Repeated source frames in edit.")
        shots.append(dict(shot_id=f"s{i:02d}", asset_id=a["asset_id"], number=n, kind=a["kind"],
                          source_in_ms=lo, source_out_ms=hi, timeline_in_ms=elapsed,
                          timeline_out_ms=elapsed+length, mode=mode, guide=guide, reason=reason))
        elapsed += length
    require(0 < elapsed <= 180000, "Trip edits must run for at most three minutes.")
    return shots


def plan(cat, project, script, edit, revision):
    require(revision > 0 and script["aspect"] in SIZES, "Choose a revision and a supported aspect.")
    folder = cat.edit_dir(project, edit)/f"v{revision:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    inv = cat.inventory(project)
    shots = compile_shots(inv, music.fit(cat, script))
    if (folder/"plan.json").exists():
        data = load(folder/"plan.json")
        require(data["script"] == script, "Revision already exists. Use a new revision.")
        return folder, data
    duck_db = script.get("duck_db", 0)
    require(type(duck_db) in (float,int) and 0 <= duck_db <= 36, "Use a music reduction from 0 to 36 dB.")
    require(type(script.get("subtitles", False)) is bool, "Use true or false for subtitles.")
    from . import feedback
    decisions = feedback.active(cat, project)
    feedback.constrain(decisions, shots, edit)
    wider = {entry["id"] for entry in decisions if entry["action"] == "wider"}
    portrait = script["aspect"] == "9:16"
    profiles = script.get("lens_profiles", {})
    require(isinstance(profiles, dict) and all(
            aid in inv["assets"] and inv["assets"][aid]["kind"] == "x4" and profile in camera.LENS_PROFILES
            for aid,profile in profiles.items()),
            "Use X4 asset IDs and auto, bare, guard or nd in lens_profiles.")
    require(cat.cfg.nvidia or all(p == "auto" for p in profiles.values()),
            "Explicit lens profiles require the native video adapter.")
    linear = script.get("linear_shots", [])
    require(isinstance(linear, list) and all(isinstance(s, str) and s in
            {cut["shot_id"] for cut in shots if cut["mode"] == "keys"} for s in linear),
            "Use manual shot IDs in linear_shots.")
    stepped = script.get("stepped_shots", [])
    require(isinstance(stepped, list) and all(isinstance(s, str) and s in
            {cut["shot_id"] for cut in shots if cut["mode"] == "keys"} for s in stepped)
            and not set(stepped).intersection(linear), "Use manual shot IDs in stepped_shots, not also in linear_shots.")
    for shot in shots:
        a = inv["assets"][shot["asset_id"]]
        profile = profiles.get(shot["asset_id"], "auto")
        if profile != "auto":
            shot["lens_profile"] = profile
        expand = bool(wider.intersection(shot.get("feedback_ids", [])))
        if shot["mode"] == "track":
            follow.direct(cat, a, shot, portrait, expand)
            if shot["kind"] in SPHERICAL_KINDS and expand:
                for key in shot["keyframes"]:
                    key["fov"] = min(300, round(key["fov"] * 1.12, 2))
            continue
        if shot["kind"] == "flat":
            shot["framing"] = "fit"
            continue
        try:
            points = measure(cat, a, shot) if shot["mode"] != "keys" else []
            shot["keyframes"] = steer(shot, portrait, points)
            smooth = (shot["mode"] == "keys" and len(shot["guide"]) > 2
                      and shot["shot_id"] not in (*linear, *stepped))
            if smooth:
                shot["keyframes"] = steer(dict(shot, guide=flow(shot["guide"])), portrait, points)
        except ScoutError as exc:
            raise ScoutError(exc.code, f"{shot['shot_id']}: {exc}", exc.hint, exc.status) from exc
        shot["measurements"] = len(points)
        if shot["mode"] != "keys" and expand:
            for key in shot["keyframes"]:
                key["fov"] = min(300, round(key["fov"] * 1.12, 2))
        shot["ease"] = "linear" if points or smooth or shot["shot_id"] in linear else "smooth"
    data = dict(script=script, shots=shots, project=project, edit=identifier(edit), revision=revision,
                size=list(SIZES[script["aspect"]]))
    if duck_db or script.get("subtitles"):
        from . import audio
        data["speech"] = audio.timeline(cat, inv, shots)
        if script.get("subtitles"):
            audio.subtitles(folder, data["speech"])
    publish(folder/"plan.json", data)
    cat.put("film", f"{project}/{edit}/{revision}", data)
    return folder, data


def clips(cat, data, original=False):
    cfg = cat.cfg
    inv = cat.inventory(data["project"])
    require(data["script"]["manifest"] == inv["id"], "Inventory changed.")
    # Native previews enforce their own long-side limit.
    size = output_size(data) if original else HD[data["script"]["aspect"]]
    result = []
    engines = {kind:cfg.render_id(kind) for kind in {s["kind"] for s in data["shots"]}}
    # A matrix change on the concat input resets the final FFmpeg filter graph.
    # Match flat sources to the tagged spherical clips in mixed deliveries.
    match_colour = original and bool({"equirect", "gopro_max"}.intersection(engines))
    for shot in data["shots"]:
        a = inv["assets"][shot["asset_id"]]
        length = (shot["source_out_ms"]-shot["source_in_ms"])/1000
        key = digest("film-v1", original, size, a["sha256"], a.get("proxy", {}).get("sha256"),
                     shot["source_in_ms"], shot["source_out_ms"], shot.get("keyframes"), shot.get("ease"))
        # Keep old auto renders reusable. Corrected optics require different pixels in both stages.
        profile = shot.get("lens_profile", "auto")
        if profile != "auto":
            require(cfg.nvidia and a["kind"] == "x4" and profile in camera.LENS_PROFILES,
                    "Explicit lens profiles require an X4 and the native video adapter.")
            key = digest(key, "lens-profile-v1", profile)
        if isinstance(shot.get("framing"),dict):
            key = digest(key,"tracked-flat-1",shot["framing"])
        if match_colour and a["kind"] == "flat":
            key = digest(key, "flat-rec709-1")
        if a["kind"] == "equirect":
            key = digest(key, camera.EQUIRECT_PROJECTION)
        if cfg.nvidia or a["kind"] == "gopro_max":
            key = digest(camera.projection_key(a, key), engines[a["kind"]])
        if not original:
            key = camera.preview_key(a, key)
        path = cache(cfg)/(key+".mp4")
        cat.put("film_progress", data["project"], dict(edit=data["edit"], revision=data["revision"],
                original=original, shot=shot["shot_id"], count=len(data["shots"]), state="preparing"))
        if not path.exists() or (a["kind"] == "gopro_max" and cfg.max_nvidia and
                                 not camera.max_nvidia_confirmed(cat.get("clip_verification", key, {}), original)):
            tmp = path.with_suffix(".partial.mp4")
            facts = {}
            if a["kind"] in SPHERICAL_KINDS:
                facts = camera.native(cfg, a, "reframe-clip", tmp, camera.recording_times(shot),
                                      size=size, original=original, lens_profile=profile)
            else:
                width,height = size if original else tuple(i//3 for i in size)
                matrix = ":out_color_matrix=bt709:out_range=tv" if match_colour else ""
                tags = "," + camera.REC709 if match_colour else ""
                cfg.ff(*cfg.decode_args(), "-ss", shot["source_in_ms"]/1000, "-i", a["path"], "-t", length,
                       "-vf", follow.crop_filter(shot.get("framing"))+
                       f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2{matrix},"
                       f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30{tags}",
                       "-an", *cfg.encode_args(), "-pix_fmt", "yuv420p", "-y", tmp)
            stream = next(s for s in cfg.probe(tmp)["streams"] if s["codec_type"] == "video")
            require(abs(float(stream["duration"])-length) < .09, "Wrong native duration.")
            require(not original or (stream["width"],stream["height"]) == size, "Original dimensions mismatch.")
            if cfg.nvidia or a["kind"] == "gopro_max":
                cat.put("clip_verification", key, facts)
            tmp.replace(path)
        result.append(path)
        cat.put("film_progress", data["project"], dict(edit=data["edit"], revision=data["revision"],
                original=original, shot=shot["shot_id"], count=len(data["shots"]), state="projected"))
    return result


def sheet(images, labels, portrait, folder, prefix):
    per_page = 30 if portrait else 25
    out = []
    for i in range(0, len(images), per_page):
        page = folder/f"{prefix}-{i//per_page+1:02d}.jpg"
        canvas = camera.mosaic(images[i:i+per_page], labels[i:i+per_page], 6 if portrait else 5,
                               (173,308) if portrait else (320,180))
        canvas.save(page, quality=91)
        out.append(str(page))
    return out


def preview(cat, data, folder):
    images, labels = [], []
    max_sources = {}
    for path,s in zip(clips(cat, data), data["shots"], strict=True):
        if s["kind"] == "gopro_max":
            facts = cat.get("clip_verification", path.stem, {})
            max_sources[s["shot_id"]] = facts.get("source_quality", "unknown")
        with tracking.video(path) as cap:
            length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            n = 6 if data["script"]["aspect"] == "9:16" else 5
            chosen = set(np.linspace(0, length-1, n).round().astype(int))
            for i in range(length):
                require(cap.grab(), "Preview decode failed.")
                if i in chosen:
                    ok, frame = cap.retrieve()
                    require(ok, "Missing preview frame.")
                    images.append(Image.fromarray(frame[:,:,::-1]))
                    labels.append(f"{s['shot_id']} #{s['number']} +{i/cap.get(cv2.CAP_PROP_FPS):.2f}s")
    paths = sheet(images, labels, data["script"]["aspect"] == "9:16", folder, "preview")
    from . import cutcheck
    checks = cutcheck.summary(cat, data)
    sources = {"max_source_quality": max_sources} if max_sources else {}
    publish(folder/"preview.json", dict(paths=paths, plan=digest(data), checks=checks, **sources))
    return dict(previews=paths, checks=checks, tracking={s["shot_id"]:s["tracking"] for s in data["shots"] if "tracking" in s},
                review=[s["shot_id"] for s in data["shots"] if s.get("framing_review")
                        or s.get("tracking",{}).get("review")], **sources)
