"""Cache square-pixel, frame-aligned shots and audit the actual MP4."""
import hashlib
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from . import camera, evidence, inventory
from .core import SPHERICAL_KINDS, ScoutError, digest, load, publish, require, retain_review


def frame_index(ms):
    return (ms+20)//40


def streams(cfg, path, frames, final):
    data = cfg.probe(path)["streams"]
    v = next((s for s in data if s["codec_type"] == "video"), {})
    a = next((s for s in data if s["codec_type"] == "audio"), {})
    expected = frames/25
    if not (v.get("codec_name") == "h264" and v["width"] == 1280 and v["height"] == 720
            and v["sample_aspect_ratio"] == "1:1" and v["avg_frame_rate"] == "25/1"
            and int(v["nb_frames"]) == frames and abs(float(v["duration"]) - expected) <= .04001
            and a.get("codec_name") == ("aac" if final else "pcm_s16le")
            and a["channels"] == 2 and int(a["sample_rate"]) == 48000
            and abs(float(a["duration"]) - expected) <= .04001
            and abs(float(a["start_time"])-float(v["start_time"])) <= .04001):
        raise ScoutError("OUTPUT_INVALID", "Unexpected duration, stream format or start offset.",
                         "Check source timestamps and the requested revision.", 1)
    return dict(video_frames=frames, duration_s=float(v["duration"]), audio_duration_s=float(a["duration"]),
                start_offset_s=float(a["start_time"])-float(v["start_time"]), video_codec=v["codec_name"],
                width=v["width"], height=v["height"], fps=v["avg_frame_rate"], sar=v["sample_aspect_ratio"],
                audio_codec=a["codec_name"], audio_hz=int(a["sample_rate"]), channels=a["channels"])


def segment(cfg, a, shot, path, frames, tmp):
    """Use original sound on both paths. Proxy audio is only a fallback."""
    start = shot["source_in_ms"]/1000
    seconds = (shot["source_out_ms"]-shot["source_in_ms"])/1000
    audio_source = a
    if a["kind"] in SPHERICAL_KINDS:
        proxy = tmp/"projected.mp4"
        camera.native(cfg, a, "reframe-clip", proxy, camera.recording_times(shot))
        video = inventory.inspect(cfg, proxy)
        inventory.check_colour(video)
        require(abs(video["duration_ms"]-seconds*1000) <= 80, "Native draft duration mismatch.")
        if not a["audio"]:
            audio_source = video
        frame, video_in = camera.FIT, 0
    else:
        video, frame, video_in = a, shot["framing"], start
    vf, padding = camera.framing(video, frame)
    origin = video["start_s"] + video_in
    args = [*cfg.decode_args(), "-copyts", "-ss", max(0, origin-video["format_start"]), "-i", video["path"]]
    # Cut by the first presentation timestamp, then quantize cumulative boundaries at 25 fps.
    filters = [f"[0:{video['video_index']}]trim=start={origin}:end={origin+seconds},setpts=PTS-STARTPTS,"
               f"{vf},fps=25,tpad=stop_mode=clone:stop_duration=0.08,trim=end_frame={frames},"
               "setpts=N/(25*TB),format=yuv420p[v]"]
    if audio_source["audio"]:
        idx = 0
        at = origin
        if audio_source is not video:
            at = a["start_s"]+start
            args.extend(["-ss", max(0, at-a["format_start"]), "-i", a["path"]])
            idx = 1
        audio = (f"[{idx}:a:0]atrim=start={at}:end={at+seconds},asetpts=PTS-({at})/TB,"
                 "aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo,apad")
    else:
        audio = "anullsrc=r=48000:cl=stereo"
    filters.append(f"{audio},atrim=end_sample={frames*1920},asetpts=N/SR/TB[a]")
    cfg.ff(*args, "-filter_complex_threads", 2, "-filter_complex", ";".join(filters),
           "-map", "[v]", "-map", "[a]", "-map_metadata", -1, *cfg.encode_args(18), "-threads", 3,
           "-bf", 0, "-color_primaries", "bt709",
           "-color_trc", "bt709", "-colorspace", "bt709", "-c:a", "pcm_s16le", "-n", path)
    streams(cfg, path, frames, False)
    return dict(padding_xy=padding, expected_silence=not audio_source["audio"], frames=frames,
                grade="rec709" if a["kind"] in SPHERICAL_KINDS else "SDR")


def draft(cat, project, plan, folder):
    cfg = cat.cfg
    final = folder/"draft.mp4"
    total = frame_index(plan["shots"][-1]["timeline_out_ms"])
    if final.exists():
        return dict(draft_path=str(final), reused=True, **streams(cfg, final, total, True))
    require((folder/"preview.json").exists(), "Framing previews missing.", "Run preview for this revision.")
    inv = cat.inventory(project)
    require(inv["id"] == plan["manifest"], "Inventory has changed. Check the original ranges.")
    cache = cfg.root/"cache"/"shots"
    cache.mkdir(parents=True, exist_ok=True)
    records, manifest = [], []
    for s in plan["shots"]:
        a = inv["assets"][s["asset_id"]]
        frames = frame_index(s["timeline_out_ms"])-frame_index(s["timeline_in_ms"])
        key = digest("shot-v3", frames, a["sha256"], a.get("proxy", {}).get("sha256"),
                     {k:s.get(k) for k in ("kind","source_in_ms","source_out_ms","keyframes","ease","framing")})
        if a["kind"] == "equirect":
            key = digest(key, camera.EQUIRECT_PROJECTION)
        if cfg.nvidia or a["kind"] == "gopro_max":
            key = digest(camera.projection_key(a, key), cfg.render_id(a["kind"]), cfg.render_id("flat"))
        key = camera.preview_key(a, key)
        path = cache/(key+".mov")
        info = cat.get("segment", key)
        reused = path.is_file() and bool(info)
        if not reused:
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                stage = Path(tmp)/"shot.mov"
                info = segment(cfg, a, s, stage, frames, Path(tmp))
                stage.replace(path)
                cat.put("segment", key, info)
        records.append(dict(info, shot_id=s["shot_id"], kind=s["kind"], reused=reused))
        manifest.append(f"file '{path.name}'")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        output = Path(temp)/"draft.mp4"
        publish(cache/"concat.txt", "\n".join(manifest)+"\n")
        cfg.ff("-f", "concat", "-safe", 1, "-i", cache/"concat.txt", "-map", "0:v:0", "-map", "0:a:0",
               "-map_metadata", -1, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
               "-ac", 2, "-ar", 48000, "-movflags", "+faststart", "-n", output)
        stats = streams(cfg, output, total, True)
        cfg.ff("-i", output, "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-")
        publish(folder/"segments.json", records)
        output.replace(final)
    evidence.report(folder, load(folder/"selection.json"), plan)
    return dict(draft_path=str(final), reused_shots=sum(r["reused"] for r in records), **stats)


def inspect_sections(plan, segments, frames, sound):
    issues, checks, samples = [], [], set()
    for s, media in zip(plan["shots"], segments, strict=True):
        first, end = [frame_index(s[k]) for k in ("timeline_in_ms", "timeline_out_ms")]
        def finding(at, message, correction, severity="warning"):
            issues.append(dict(shot_id=s["shot_id"], timeline_ms=at*40, evidence=message,
                               severity=severity, correction=correction))
        samples.update([first, end-1])
        for offset in camera.offsets(s):
            samples.add(min(end-1, frame_index(s["timeline_in_ms"]+offset)))
        margin = min(320, (end-first)*80)
        audio = sound[first*320+margin:end*320-margin]
        peak = int(np.abs(audio.astype(int)).max()) if len(audio) else 0
        if media["expected_silence"] and peak > 40:
            finding(first, f"Unexpected sound, peak {peak}.", "Check audio trim at the cut.", "error")
        if not media["expected_silence"] and peak < 30:
            finding(first, "Source has audio but the segment is quiet.", "Listen and verify the source.")
        center = frames[(first+end)//2]
        x, y = media["padding_xy"]
        # The decoded measurement is quarter size. Ignore two pixels next to the content.
        side_black = center[:, :max(2, x//4-2)].mean() < 12
        top_black = center[:max(2, y//4-2)].mean() < 12
        if x >= 16 and not side_black or y >= 16 and not top_black:
            finding((first+end)//2, "Expected padding differs from decoded edges.", "Compare full and fit views.")
        if (not x and side_black or not y and top_black) and center.mean() > 25:
            finding((first+end)//2, "Possible unplanned black edge.", "Check the framing preview and source.")
        delta = float(np.abs(frames[first].astype(float)-frames[first-1]).mean()) if first else None
        if delta is not None and delta < 1:
            finding(first, "Little change across the planned cut.", "Check the adjacent frames for repetition.")
        checks.append(dict(media, timeline_ms=first*40, audio_peak=peak, cut_change=delta,
                           dark_side=bool(side_black), dark_top=bool(top_black)))
    return sorted(samples), checks, issues


def output_observations(cat, plan, frames, samples):
    """Assess the decoded output on its own clock, separate from scouting and approval."""
    from .vision import Vision
    require(plan["basis"] == cat.cfg.vision["backend"] == "ollama",
            "Local output review requires the Ollama backend.")
    engine = Vision(cat, output=True)
    rows, hits, failures = [], 0, 0
    for i in samples:
        shot = next(s for s in plan["shots"] if frame_index(s["timeline_in_ms"]) <= i
                    < frame_index(s["timeline_out_ms"]))
        key = digest("output-rgb-320x180-v1", engine.inference_key(["flat"]), hashlib.sha256(frames[i]).hexdigest())
        obs = cat.get("output_observation", key)
        if obs:
            hits += 1
        else:
            try:
                obs, _ = engine.observe(key, Image.fromarray(frames[i]), ["flat"], i*40)
                cat.put("output_observation", key, obs)
            except ScoutError as exc:
                cat.error(key, exc.code, "Output review")
                failures += 1
        rows.append(dict(timeline_ms=i*40, shot_id=shot["shot_id"], kind=shot["kind"], observation=obs))
    return dict(model_digest=engine.model_id, vision_calls=engine.calls, cache_hits=hits,
                failed_count=failures, frames=rows)


def camera_warnings(plan, previews):
    """Translate native recording-clock swings to the assembled timeline once."""
    found = {}
    for shot, preview in zip(plan["shots"], previews, strict=True):
        require(shot["shot_id"] == preview["shot_id"], "Preview belongs to another shot.")
        for facts in preview.get("facts", []):
            for swing in facts.get("swings", []):
                begin = max(shot["source_in_ms"], round(1000*swing["from"]))
                end = min(shot["source_out_ms"], round(1000*swing["to"]))
                if begin >= end:
                    continue
                delta = shot["timeline_in_ms"] - shot["source_in_ms"]
                speed = swing["most_degrees_per_second"]
                found[shot["shot_id"], begin, end] = dict(
                    shot_id=shot["shot_id"], timeline_ms=begin+delta, end_ms=end+delta, severity="review",
                    evidence=f"Physical camera rotation up to {speed:g} degrees/s. Blur is possible.",
                    correction="Check the rendered move at normal speed. Trim only if blur obscures the action.")
    return list(found.values())


def qa(cat, plan, folder, local_review=False):
    cfg = cat.cfg
    path = folder/"draft.mp4"
    require(path.is_file(), "Draft missing.", "Run draft for this revision.")
    total = frame_index(plan["shots"][-1]["timeline_out_ms"])
    measured = streams(cfg, path, total, True)
    decoded = cfg.ff("-i", path, "-map", "0:v:0", "-vf", "scale=320:180", "-pix_fmt", "rgb24",
                     "-fps_mode", "passthrough", "-f", "rawvideo", "-")
    frames = np.frombuffer(decoded, np.uint8).reshape((-1,180,320,3))
    sound = np.frombuffer(cfg.ff("-i", path, "-map", "0:a:0", "-ac", 1, "-ar", 8000, "-f", "s16le", "-"),
                          dtype="<i2")
    require(len(frames) == total and abs(len(sound)/8000-total/25) <= .04, "Incomplete decoded draft.")
    samples, checks, issues = inspect_sections(plan, load(folder/"segments.json"), frames, sound)
    warnings = camera_warnings(plan, load(folder/"preview.json"))
    issues.extend(warnings)
    samples = sorted(set(samples).union(min(total-1, (w["timeline_ms"]+w["end_ms"])//80)
                                        for w in warnings))
    output, sheet = folder/"qa.json", folder/"output-sheet.jpg"
    checksum = inventory.file_hash(path)
    result = dict(measured, revision=plan["revision"], backend=plan["basis"], shots=checks, issues=issues,
                  draft_sha256=checksum,
                  technical="fail" if any(i["severity"]=="error" for i in issues) else "pass",
                  visual_review="pending", codex_inspection="not performed", human_approval="pending",
                  pending=["Subject and ski tips", "Seams, horizon and movement", "Natural sound and continuity"],
                  grid_times_ms=[i*40 for i in samples], shortfall_ms=plan["shortfall_ms"])
    if local_review:
        result["local_review"] = output_observations(cat, plan, frames, samples)
    if output.is_file():
        existing = load(output)
        if existing.get("draft_sha256") == checksum:
            if not local_review and "local_review" in existing:
                result["local_review"] = existing["local_review"]
            if existing.get("grid_times_ms") == result["grid_times_ms"] and "codex_inspection" in existing:
                result["codex_inspection"] = existing["codex_inspection"]
    if plan["revision"] > 1:
        prior = folder.parent/f"v{plan['revision']-1:03d}"/"qa.json"
        if prior.exists():
            result["prior_findings"] = load(prior)["issues"]
    labels = [next(f"{s['shot_id']}  {s['kind']}  {i/25:.2f} s" for s in plan["shots"]
                   if frame_index(s["timeline_in_ms"]) <= i < frame_index(s["timeline_out_ms"])) for i in samples]
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp)/sheet.name
        camera.mosaic([Image.fromarray(frames[i]) for i in samples], labels, 4).save(temp, quality=93)
        with Image.open(temp) as picture:
            picture.verify()
        temp.replace(sheet)
    retain_review(output, result, checksum)
    publish(output, result)
    evidence.report(folder, load(folder/"selection.json"), plan)
    review = result.get("local_review", {})
    return dict(qa_path=str(output), output_sheet_path=str(sheet), report_path=str(folder/"review.html"),
                vision_calls=review.get("vision_calls", 0) if local_review else 0,
                reviewed_frames=len(review.get("frames", []))-review.get("failed_count", 0),
                review_failures=review.get("failed_count", 0),
                technical=result["technical"], issue_count=len(issues), visual_review=result["visual_review"], **measured)
