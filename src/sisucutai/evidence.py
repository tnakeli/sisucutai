"""Local, self-contained evidence for events, framing and the decoded timeline."""
from html import escape
from pathlib import Path
import tempfile

from PIL import Image

from . import camera, scout
from .core import SPHERICAL_KINDS, load, publish, require


def event(cat, a, c, path, track=None):
    frames = camera.presentation(cat, a)
    x, y, z = c["start_ms"], c["peak_ms"], c["end_ms"]-1
    targets = [x, (x+y)//2, y, (y+z)//2, z]
    available = [f for f in frames if x <= f[0] <= z]
    samples = []
    for t in (y, x, z, targets[1], targets[3]):
        if available:
            f = camera.nearest(available, t)
            available.remove(f)
            samples.append(f)
    samples.sort()
    times = [t for t, _ in samples]
    require(times, "Candidate has no frames.")
    labels = [f"{c['candidate_id']}  {a['kind']}  {t/1000:.3f}s" for t in times]
    if a["kind"] == "flat":
        images = [camera.flat_frame(cat.cfg, a, pts) for _, pts in samples]
        images += [camera.flat_frame(cat.cfg, a, pts, camera.FIT) for _, pts in samples]
        labels += [f"Fit   {t/1000:.3f}s" for t in times]
    else:
        from . import tracking
        keys = tracking.path(track, x, z+1, y)
        if keys:
            view = tracking.describe(track, y)["mode"]
            shot = dict(kind=a["kind"], source_in_ms=x, keyframes=keys, ease="linear")
            camera.native(cat.cfg, a, "preview-reframe", path, camera.recording_times(shot),
                          [t-x for t in times])
            with Image.open(path) as sheet:
                images = list(camera.tiles(sheet, len(times)))
        else:
            view = c["proposed_view"]
            group = camera.project(cat.cfg, a, times, [view])
            images = [group[t][view] for t in times]
        labels = [label+"  "+view for label in labels]
        comparison = camera.project(cat.cfg, a, [y], camera.VIEWS)[y]
        camera.mosaic(list(comparison.values()), [f"{v}  yaw {m['yaw']}  {y/1000:.3f}s"
                      for v, m in camera.VIEWS.items()], 2, (384,216)).save(path.with_name(path.stem+"-views.jpg"), quality=92)
    camera.mosaic(images, labels, len(times)).save(path, quality=91)
    return times


def review(cat, project, edit):
    data = scout.selection(cat, project, edit)
    inv = cat.inventory(project)
    folder = cat.edit_dir(project, edit) / "shortlist"
    folder.mkdir(parents=True, exist_ok=True)
    evidence = {}
    for c in data["items"]:
        cid = c["candidate_id"]
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / (cid + ".jpg")
            track = data.get("camera_tracks", {}).get(c["asset_id"])
            evidence[cid] = event(cat, inv["assets"][c["asset_id"]], c, path, track)
            for image in Path(temp).glob("*.jpg"):
                image.replace(folder/image.name)
    publish(folder/"events.json", evidence)
    publish(folder/"selection.json", data)
    report(folder, data)
    return dict(report_path=str(folder/"review.html"), sheet_count=len(evidence))


def sphere_times(frames, start, end, offsets):
    """Snap inside the half-open shot so a neighbouring frame cannot remove a boundary."""
    clipped = [f for f in frames if start <= f[0] < end]
    require(clipped, "No presentation timestamps in this shot.")
    return sorted({camera.nearest(clipped, start+t)[0] for t in offsets})


def preview(cat, project, plan, folder):
    inv = cat.inventory(project)
    require(inv["id"] == plan["manifest"], "Inventory has changed. Check the original ranges.")
    shots = []
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for s in plan["shots"]:
            a = inv["assets"][s["asset_id"]]
            start, end = s["source_in_ms"], s["source_out_ms"]
            offsets = camera.offsets(s)
            info = dict(shot_id=s["shot_id"], kind=s["kind"], offsets_ms=offsets, files=[])
            if s["kind"] in SPHERICAL_KINDS:
                keys = camera.recording_times(s)
                info.update(yaw_steps=camera.yaw_steps(s), grade="rec709", facts=[])
                for cmd in ("inspect-sphere", "preview-reframe"):
                    for i in range(0, len(offsets), 18):
                        times = offsets[i:i+18]
                        if cmd == "inspect-sphere":
                            frames = camera.presentation(cat, a)
                            times = sphere_times(frames, start, end, times)
                        if not times:
                            continue
                        path = Path(temp) / f"{s['shot_id']}-{cmd}-{i}.jpg"
                        info["facts"].append(camera.native(cat.cfg, a, cmd, path, keys, times))
                        info["files"].append(path.name)
            else:
                frames = [f for f in camera.presentation(cat, a) if start <= f[0] < end]
                require(frames, "Empty shot.")
                samples = [camera.nearest(frames, start+t) for t in offsets]
                info["actual_ms"] = [t for t, _ in samples]
                info["padding_xy"] = camera.framing(a, s["framing"])[1]
                images, labels = [], []
                for frame, name in [(None, "Full"), (s["framing"], s["framing"]["mode"])]:
                    for t, pts in samples:
                        images.append(camera.flat_frame(cat.cfg, a, pts, frame))
                        labels.append(f"{name}   {t/1000:.3f}s")
                path = Path(temp) / f"{s['shot_id']}-framing.jpg"
                camera.mosaic(images, labels, len(samples), (384,216)).save(path, quality=92)
                info["files"].append(path.name)
            shots.append(info)
        for pic in Path(temp).glob("*.jpg"):
            pic.replace(folder/pic.name)
    publish(folder/"preview.json", shots)
    report(folder, load(folder/"selection.json"), plan)
    return dict(preview_path=str(folder/"preview.json"), shots=shots, visual_review="pending")


STYLE = """
*{box-sizing:border-box}body{font:16px/1.5 system-ui;background:#10181f;color:#e3edf5;
margin:0 auto;padding:3rem 1rem;max-width:1180px}header{border-bottom:1px solid #435463}
h1{font-size:clamp(2rem,4vw,3rem);margin:.3em 0;letter-spacing:-.04em}h2{margin-top:2rem}
small,a{color:#8ce5c5}small{font-weight:bold;letter-spacing:.1em}p{color:#b9c9d6}
img,video{display:block;width:100%;margin:1rem auto;max-height:85vh;object-fit:contain}
article{background:#192630;padding:1rem 1.25rem;border-radius:.6rem;margin:1.2rem 0}
button{color:#a7f6da;background:#172932;border:1px solid #42746a;padding:.7rem;cursor:pointer;border-radius:.3rem}
button:hover,a:focus{background:#294758}h3{margin:.5rem 0}summary{cursor:pointer}
"""


def report(folder, data, plan=None):
    def safe(x):
        return escape(str(x), quote=True)

    def picture(file, label):
        return f'<a href="{safe(file)}"><img loading="lazy" src="{safe(file)}" alt="{safe(label)}"></a>'

    stats = data["stats"]
    chunks = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; media-src 'self' file:;
style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SisuCutAI | Local review</title><style>{STYLE}</style>
<header><small>SisuCutAI &nbsp; / &nbsp; {safe(data['backend']).upper()} &nbsp; / &nbsp; LOCAL REVIEW</small>
<h1>{safe(data['brief']['id'])} · {safe(stats['edit_id'])}</h1>
<p>{len(data['items'])} events · {stats['observation_count']} observations · {stats['missing_coarse']} missing coarse samples
· {stats['failed_count']} failed refinement samples</p>
<p>Human approval pending. Check framing, horizon, occlusion and natural sound.
Separate cameras are independent cuts. No shared clock has been established.</p></header>"""]
    if data["backend"] == "mock":
        chunks.append("<p>Test patterns with simulated tags. Start playback at low volume.</p>")
    if plan:
        chunks.append(f'<h2>Revision {plan["revision"]} · {plan["shots"][-1]["timeline_out_ms"]/1000:g} s</h2>'
                      f'<a href="plan.json">Camera plan</a> · Missing beats {safe(plan["missing_beats"] or "none")}')
        if (folder/"draft.mp4").exists():
            chunks.append('<video id="player" src="draft.mp4" controls preload="metadata"></video>')
            for s in plan["shots"]:
                t = s["timeline_in_ms"]/1000
                chunks.append(f'<button data-time="{t}">{t:g}s · {safe(s["section"])}</button> ')
            chunks.append("""<script>const player=document.getElementById("player");player.volume=.15;
document.addEventListener("click",event=>{const b=event.target.closest("button[data-time]");
if(b){player.pause();player.currentTime=Number(b.dataset.time)}})</script>""")
        if (folder/"qa.json").exists():
            qa = load(folder/"qa.json")
            chunks.append(f'<h2>Decoded output</h2><a href="qa.json">Technical checks</a> · {safe(qa["technical"])}'
                          f' · {len(qa["issues"])} findings'
                          f'<p>Codex inspection · {safe(qa.get("codex_inspection", "not performed"))}</p>'
                          + picture("output-sheet.jpg", "Timeline frame checks"))
            for finding in qa["issues"]:
                chunks.append(f'<p>{safe(finding["shot_id"])} · {finding["timeline_ms"]} ms · {safe(finding["evidence"])}'
                              f' · {safe(finding["correction"])}</p>')
            if "local_review" in qa:
                chunks.append("<h3>Local model descriptions</h3><p>Select a time to inspect the decoded frame. "
                              "Descriptions can be wrong. Check the picture and sound before approval.</p>")
                for row in qa["local_review"]["frames"]:
                    t = row["timeline_ms"]/1000
                    obs = row["observation"]
                    text = obs["evidence"] if obs else "Observation unavailable."
                    chunks.append(f'<p><button data-time="{t}">{safe(row["shot_id"])} · {t:.2f} s</button> '
                                  f'{safe(text)}</p>')
        if (folder/"preview.json").exists():
            chunks.append("<h2>Framing checks</h2>")
            for s, move in zip(plan["shots"], load(folder/"preview.json")):
                chunks.append(f'<details><summary>{safe(s["shot_id"])} · {safe(s["kind"])} · {safe(s["section"])}'
                              f' · {safe(s["candidate_id"])}</summary><p>{safe(s["reason"])}</p>')
                chunks.extend(picture(name, "Camera preview") for name in move["files"])
                chunks.append("</details>")
    chunks.append('<h2>Ranked moments</h2><a href="selection.json">Scores and alternatives</a>')
    for c in data["items"]:
        cid = c["candidate_id"]
        aim = c.get("camera", {})
        target = c["proposed_view"]
        if "yaw" in aim:
            target = (f'{aim["mount"]} · {aim["mode"].replace("_", " ")} · yaw {aim["yaw"]:.0f}° · '
                      f'pitch {aim["pitch"]:.0f}° · FOV {aim["fov"]:.0f}°')
        elif aim.get("mode") == "fit":
            target = "Original upright frame"
        elif aim:
            target += " · held view, tracking uncertain"
        chunks.append(f"""<article><small>{safe(cid)} · {safe(c['kind'])} · {safe(c['asset_id'])}</small>
<h3>{c['start_ms']/1000:.3f}–{c['end_ms']/1000:.3f} s &nbsp; / &nbsp; peak {c['peak_ms']/1000:.3f} s
&nbsp; / &nbsp; {safe(target)}</h3>
<p>Score {c['score']:.2f} · Uncertainty {c['uncertainty']:.2f} · {safe(c['reason'])}</p>""")
        if "activity" in aim:
            chunks.append(f'<p>{safe(aim["activity"].replace("_", " "))} · '
                          f'{safe(aim["setting"].replace("_", " "))} · {safe(aim["target"])}</p>'
                          f'<p>Placement · {safe(aim["placement"])} '
                          f'({aim["mount_confidence"]:.0%} model confidence). '
                          f'{safe(aim["evidence"])}</p>')
            if aim["overridden"]:
                chunks.append(f'<p>Editor placement · {safe(aim["mount"])}</p>')
            if aim.get("handling"):
                chunks.append('<p>Camera or gear adjustment. Excluded from automatic cuts.</p>')
            elif aim.get("review"):
                chunks.append('<p>Check this framing manually. Direction or placement is uncertain.</p>')
        chunks.append(picture(cid+".jpg", "Event and framing"))
        for moment in c.get("context", []):
            chunks.append(f'<p>{safe(moment["phase"]).title()} · {moment["time_ms"]/1000:.3f}s · '
                          f'{safe(moment["evidence"])}</p>')
        if c["kind"] in SPHERICAL_KINDS:
            chunks.append(picture(cid+"-views.jpg", "Same instant, different directions"))
        alternatives = ", ".join(f"{h['peak_ms']/1000:g}s ({safe(h['view'])}, {h['score']:.2f})"
                                 for h in c["alternatives"])
        chunks.append(f'<p>Alternatives · {alternatives or "none"}</p></article>')
    publish(folder/"review.html", "".join(chunks)+"</html>")
