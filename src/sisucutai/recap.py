"""Event-aware library analysis for trip edits. Keep the denser pilot cache independent."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import lru_cache
from html import escape
import math
import re
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image

from . import camera, inventory, luna, providers, scout, story, viewpoint
from .core import ROOT, ScoutError, digest, publish, require

PROMPT = (ROOT / "templates/recap-prompt.txt").read_text(encoding="utf-8-sig")
ACTIVITIES = ("skinning", "breaking_trail", "downhill", "lift", "traverse", "friends", "scenery",
              "transition", "fall", "stop", "travel", "other")
FOV = 254
STEP = 200
VERSION = "recap-1"
LAYOUT = {
    "x4": ("Each sheet shows ONE instant. The four horizon views v1, v2, v3 and v4 in reading "
           "order face yaw 0, 90, 180 and -90. The lower panel looks down with v1 towards its top. "
           "Use it for context. Choose one horizon view for framing."),
    "flat": viewpoint.LAYOUT["flat"]
}
LAYOUT["gopro_max"] = LAYOUT["equirect"] = LAYOUT["x4"]


def shape(kind, n):
    def number(low, high):
        return dict(type="integer", minimum=low, maximum=high)

    def category(values):
        return dict(type="string", enum=list(values))

    item = story.structure(slot=number(1, n), mount=category(viewpoint.MOUNTS),
                           activity=category(ACTIVITIES), view=category(camera.view_map({"kind": kind})),
                           spray=number(0, 4), depth=number(0, 4), value=number(0, 10), cue=story.TEXT)
    return story.structure(summary=story.TEXT, items=dict(type="array", minItems=n, maxItems=n, items=item))


def signal_key(a):
    return digest(VERSION, a["sha256"], a.get("proxy", {}).get("sha256"), a["range"], STEP)


def visual_key(a):
    """Reuse raw motion and audio but keep world-space views separate from earlier MAX views."""
    return camera.projection_key(a, signal_key(a))


def signals(cat, a):
    """Measure sudden local contrast loss, motion and sound every 200 ms, including between visual samples."""
    key = signal_key(a)
    cached = cat.get("recap_signal", key)
    if cached:
        return cached
    m = a.get("proxy", a)
    lo, hi = a["range"]
    filters = f"fps={1000//STEP},scale=128:64:flags=fast_bilinear,format=gray"

    def decode(start, end):
        if a["kind"] == "gopro_max":
            args = scout.max_measurement_args(m, start, end, filters)
        else:
            args = ["-ss", start/1000, "-i", m["path"], "-t", (end-start)/1000, "-map", f"0:{m['video_index']}",
                    "-vf", filters, "-f", "rawvideo", "-"]
        try:
            return cat.cfg.ff("-hwaccel", "cuda", *args)
        except ScoutError:
            return cat.cfg.ff(*args)

    if a["kind"] == "gopro_max" and hi-lo > 120_000:
        raw = b"".join(decode(t, min(t + 120_000, hi)) for t in range(lo, hi, 120_000))
    else:
        raw = decode(lo, hi)
    pixels = np.frombuffer(raw, np.uint8).reshape(-1, 64, 128)
    n = len(pixels)
    require(n and abs(n*STEP - (hi-lo)) < 500, "Incomplete video scan.")
    # Only numerical statistics use the raw strips or proxy tiles. Vision gets a projected view.
    blocks = pixels.reshape(n, 4, 16, 8, 16).transpose(0, 1, 3, 2, 4).reshape(n, 32, 256)
    contrast = blocks.std(axis=2)
    bright = blocks.mean(axis=2)
    baseline = np.array([np.percentile(contrast[max(0, i-10):i+1], 75, axis=0) for i in range(n)])
    loss = np.clip(baseline-contrast-4, 0, 36) * (bright > 132) * (contrast < 18)
    burst = np.mean(loss, axis=1)
    movement = np.r_[0, np.abs(np.diff(pixels.astype(np.int16), axis=0)).mean(axis=(1, 2))]
    audio = [None] * n
    if m["audio"]:
        wave = inventory.pcm(cat.cfg, m, lo, hi).astype(float)
        chunk = 8*STEP
        samples = np.pad(wave, (0, max(0, chunk*n-len(wave))))[:chunk*n].reshape(n, chunk)
        audio = np.round(10*np.log10(1+np.mean(samples**2, axis=1))-90.31, 1).tolist()
    rows = [dict(t=lo+i*STEP+STEP//2, burst=round(float(burst[i]), 3),
                 motion=round(float(movement[i]), 2), db=audio[i]) for i in range(n)]
    cat.put("recap_signal", key, rows)
    return rows


def sample_groups(rows, hi):
    """Spread samples over each block and reserve slots for transients and their lead-in."""
    groups = []
    for part in np.array_split(np.arange(len(rows)), math.ceil(len(rows)/540)):
        count = min(12, max(3, math.ceil(len(part)/10)), len(part))
        base = max(1, count-4)
        picks = {int(g[len(g)//2]) for g in np.array_split(part, base)}
        def add(ix):
            if part[0] <= ix <= part[-1] and len(picks) < count:
                picks.add(int(ix))
        strongest = max(part, key=lambda i: rows[i]["burst"])
        if rows[strongest]["burst"] >= 1:
            for d in (0, -4, 4):
                add(strongest+d)
        def priority(i):
            r = rows[i]
            return r["burst"] + .04*r["motion"] + .08*max(0, (r["db"] or -90)+28)
        for i in sorted(part, key=priority, reverse=True):
            if len(picks) == count:
                break
            if min(abs(i-j) for j in picks) >= min(6, max(1, len(part)//(count*2))):
                add(i)
        groups.append(sorted({min(hi-1, rows[i]["t"]) for i in picks}))
    return groups


@lru_cache(maxsize=24)
def side_map(side, quadrant):
    # Inverse stereographic map. World north is at the top of the downward native preview.
    y, x = np.mgrid[0:180, 0:320]
    x, y = (x-159.5)/132, (89.5-y)/132
    tilt = math.radians(-12)
    z = math.cos(tilt) - y*math.sin(tilt)
    up = math.sin(tilt) + y*math.cos(tilt)
    scale = side/2/math.tan(math.radians(FOV/4)) / (np.sqrt(1+x*x+y*y) - up)
    right, forward = x*scale, z*scale
    for _ in range(quadrant):
        right, forward = forward, -right
    return ((side-1)/2+right).astype("float32"), ((side-1)/2-forward).astype("float32")


def panels(down):
    side = down.shape[0]
    sheet = np.zeros((680, 640, 3), np.uint8)
    for i in range(4):
        x, y = (i%2)*320, (i//2)*180
        sheet[y:y+180, x:x+320] = cv2.remap(down, *side_map(side, i), cv2.INTER_CUBIC)
    sheet[360:, 160:480] = cv2.resize(down, (320, 320), interpolation=cv2.INTER_AREA)
    return Image.fromarray(sheet)


def tiles(path, n, width, height):
    cols = 1
    while True:
        w = 1536//cols//2*2
        h = max(2, w*height//width//2*2)
        if math.ceil(n/cols)*(h+20) <= 1536:
            break
        cols += 1
    with Image.open(path) as src:
        require(src.size == (min(cols, n)*w, math.ceil(n/cols)*(h+20)), "Native sheet layout changed.")
        for i in range(n):
            x, y = (i%cols)*w, (i//cols)*(h+20)+20
            yield src.crop((x, y, x+w, y+h)).convert("RGB")


def projected(cat, a, times):
    key = digest(visual_key(a), times, FOV, "world-nadir")
    key = camera.preview_key(a, key)
    folder = cat.cfg.root/"cache"/"recap"/key[:2]/key
    folder.mkdir(parents=True, exist_ok=True)
    if a["kind"] == "flat":
        pts = camera.presentation(cat, a)
        return list(camera.extract(cat.cfg, a, [camera.nearest(pts, t) for t in times]))
    path = folder/"map.jpg"
    if not path.exists():
        tmp = folder/"work.jpg"
        keys = [dict(t=t/1000, yaw=0, pitch=-90, fov=FOV) for t in a["range"]]
        camera.native(cat.cfg, a, "preview-reframe", tmp, keys, [t-a["range"][0] for t in times],
                      size=(640, 640))
        tmp.replace(path)
    return [panels(np.asarray(tile)) for tile in tiles(path, len(times), 1, 1)]


def observe(images, kind, *, send=None):
    n = len(images)
    require(1 <= n <= luna.LIMIT, "Unsupported sample count.")
    result, usage = (send or luna.invoke)(PROMPT.format(count=n, layout=LAYOUT[kind]), shape(kind, n), images)
    result["items"].sort(key=lambda row: row["slot"])
    require([r["slot"] for r in result["items"]] == list(range(1, n+1)), "Invalid recap slots.",
            "Retry the missing batch.", "VISION_RESPONSE")
    return dict(result, usage=usage)


def batch_key(a, times, model=luna.MODEL):
    kind = a["kind"]
    return digest(visual_key(a), times, FOV, PROMPT, LAYOUT[kind], shape(kind, len(times)), model, luna.EFFORT)


def saved_batch(cat, a, times):
    return next((b for m in providers.MODELS if (b := cat.get("recap_batch", batch_key(a, times, m)))), None)


def ordered(inv):
    return sorted(inv["assets"].values(), key=lambda a: (a["creation_time"] or "", a["asset_id"]))


def recap(cat, project, limit=None):
    """Run one local decoder with up to four remote, independently checkpointed batches."""
    service = providers.service(cat.cfg)
    require(cat.get("roots", project) and service, "Use an indexed library with the Codex or Claude backend.")
    require(limit is None or limit > 0, "Invalid limit.")
    inv = cat.inventory(project)
    worker = service.engine(cat)
    look = worker.bind(observe)
    pending = {}
    progress = dict(calls=0, hits=0, analyzed=0, failed=[], started=time.time(), total=len(inv["assets"]))
    def drain():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for task in done:
            key, aid, times = pending.pop(task)
            try:
                result = task.result()
                for r, t in zip(result["items"], times, strict=True):
                    r["t"] = t
                cat.put("recap_batch", key, dict(result, asset_id=aid, key=key, model=service.model))
                progress["calls"] += 1
            except ScoutError as exc:
                progress["failed"].append([aid, exc.code])
        cat.put("recap_progress", project, progress)

    checked = False
    with ThreadPoolExecutor(max_workers=worker.workers) as pool:
        try:
            for a in ordered(inv):
                if progress["failed"] or limit and progress["analyzed"] >= limit:
                    break
                aid = a["asset_id"]
                progress.update(active=aid, updated=time.time())
                cat.put("recap_progress", project, progress)
                rows = signals(cat, a)
                fresh = False
                for times in sample_groups(rows, a["range"][1]):
                    key = batch_key(a, times, service.model)
                    if saved_batch(cat, a, times):
                        progress["hits"] += 1
                        continue
                    if not checked:
                        worker.check()
                        checked = True
                    images = projected(cat, a, times)
                    pending[pool.submit(look, images, a["kind"])] = (key, aid, times)
                    fresh = True
                    if len(pending) >= worker.workers or any(f.done() for f in pending):
                        drain()
                    if progress["failed"]:
                        break
                progress["analyzed"] += int(fresh)
        finally:
            while pending:
                drain()
            progress.update(active=None, updated=time.time())
            cat.put("recap_progress", project, progress)
    require(not progress["failed"], "Some image batches failed.", "Resume to retry missing batches.", "VISION_FAILED")
    result = report(cat, project, combined=False)
    publish(cat.cfg.analysis_dir(project)/"recap.json", result)
    gallery = review(cat, result)
    return {**progress, "ready": result["ready"], "images": result["images"], "report": str(gallery)}


def report(cat, project, combined=True):
    inv = cat.get("manifest", project)
    require(inv and cat.get("roots", project), "Select an indexed library.")
    videos = []
    for index, a in enumerate(ordered(inv), 1):
        rows = cat.get("recap_signal", signal_key(a))
        groups = sample_groups(rows, a["range"][1]) if rows else []
        batches = [saved_batch(cat, a, times) for times in groups]
        videos.append(dict(number=index, asset_id=a["asset_id"], seconds=a["duration_ms"]/1000,
                           ready=bool(batches and all(batches)), measurements=len(rows or []),
                           batches=[b for b in batches if b]))
    result = dict(project=project, manifest=inv["id"], ready=sum(v["ready"] for v in videos),
                  images=sum(len(b["items"]) for v in videos for b in v["batches"]), videos=videos)
    if combined:
        from .adaptive import merge
        merge(cat, project, result)
        from . import sweeps
        sweeps.attach(cat, result, FOV)
    return result


def overview(result):
    batches = [b for v in result["videos"] for b in v["batches"]]
    profiles = [v["astra_profile"] for v in result["videos"] if "astra_profile" in v]
    # CLI totals and app-server checkpoints both cover the full accepted conversation.
    # Display order follows source time, so a detail request can appear first.
    last_turns = []
    for video in result["videos"]:
        turns = [b for b in video["batches"] if "turn" in b]
        if "conversation_usage" in video:
            last_turns.append(dict(usage=video["conversation_usage"]))
        elif turns:
            last_turns.append(max(turns,key=lambda b:b["turn"]))

    def usage(rows):
        return {k:sum(b["usage"][k] for b in rows)
                for k in ("input_tokens", "cached_input_tokens", "output_tokens")}

    # Batches saved before the Claude option have no model field. They came from Luna.
    by_model = Counter()
    for b in batches:
        by_model[b.get("model", luna.MODEL)] += len(b.get("items", ()))

    return dict(ready=result["ready"], total=len(result["videos"]), images=result["images"],
                images_by_model=dict(by_model),
                visual_ready=result.get("visual_ready",0),
                revision_checks=sum(v.get("revision_checks",0) for v in result["videos"]),
                corrections=sum(len(v.get("corrections",[])) for v in result["videos"]),
                review_calls=sum(len(v.get("reviews",[])) for v in result["videos"]),
                reviewed_images={stage:sum(len(b["times"]) for v in result["videos"]
                                          for b in v.get("reviews",[]) if b["stage"]==stage)
                                 for stage in ("camera","verify","transition")},
                general_ready=result.get("general_ready",0), legacy_ready=result.get("legacy_ready",result["ready"]),
                independent_ready=result.get("independent_ready",0),
                conversation_images=result.get("conversation_images",0),
                measurements=sum(v["measurements"] for v in result["videos"]), batches=len(batches),
                astra_profiles=len(profiles), astra_images=sum(len(p["samples"]) for p in profiles),
                astra_changes=sum(len(p["changes"]) for p in profiles), astra_usage=usage(profiles),
                combined_images=sum(len(b["items"]) for b in batches if b.get("combined_policy")),
                conversation_usage=usage(last_turns),
                usage=usage(profiles+last_turns+[b for b in batches if "turn" not in b]))


def _affirmative(text):
    """Exclude explicitly negated observations from positive search, keeping the raw cue."""
    clauses = re.split(r"[,.;!?]|\b(?:but|yet|however)\b", text.lower().replace("_", " "))
    return " ".join(re.split(r"\b(?:no|never|not|without|neither|cannot|lacks?)\b|n't\b", part, maxsplit=1)[0]
                    for part in clauses)


def search(result, query, limit=20, decisions=()):
    """Rank distinct stored moments without touching media or invoking a model."""
    from .feedback import adjust
    require(1 <= limit <= 100, "Choose a limit from 1 to 100.")
    words = query.lower().replace("_"," ").split()
    negative = {"no", "not", "without"}.intersection(words)
    powder = bool(set(words).intersection({"powder", "spray", "deep", "whiteout", "plume"}))
    ranked = []
    for v in result["videos"]:
        for b in v["batches"]:
            for item in b["items"]:
                tags = [item["mount"], item["activity"], item.get("setting",""), *item.get("tags",[])]
                move = next((s for s in v.get("sweeps", [])
                             if s["start_ms"] <= item["t"] <= s["end_ms"]), None)
                fields = [*tags, item["cue"], item.get("subject",""), *(move["tags"] if move else [])]
                if negative:
                    # Keep the requested negative phrase in one clause.
                    evidence = " ".join(fields).lower().replace("_", " ")
                    if not any(all(w in clause.split() for w in words)
                               for clause in re.split(r"[,.;!?]|\b(?:but|yet|however)\b", evidence)):
                        continue
                else:
                    evidence = " ".join(_affirmative(field) for field in fields)
                if "fall" in words:
                    # Do not match a waterfall, a fall line or a shadow falling across the slope.
                    events = re.sub(r"\b(?:shadow|snow|light) falls?\b|\bfall line\b", "", evidence)
                    if not re.search(r"\b(?:falls?|falling|fell|fallen)\b", events):
                        continue
                    evidence += " fall"
                if all(w in evidence for w in words):
                    base = item["value"]
                    if powder and not negative:
                        base += .5*item["spray"]+.25*item["depth"]
                    score, hits = adjust(decisions,v["asset_id"],item["t"],
                                         [tag.lower().replace(" ","_") for tag in tags],base/10)
                    if score is not None:
                        ranked.append(dict(asset_id=v["asset_id"], number=v["number"], **item,
                                           rank_score=round(score,4), feedback_ids=[h["id"] for h in hits],
                                           **({"sweep_candidate": move} if move else {})))
    picks = []
    for r in sorted(ranked,key=lambda r:r["rank_score"], reverse=True):
        if all(r["asset_id"] != p["asset_id"] or abs(r["t"]-p["t"]) >= 5000 for p in picks):
            picks.append(r)
            if len(picks) == limit:
                break
    return dict(**overview(result), items=picks)


def review(cat, result, name="recap"):
    """Write an offline index with supporting frames for every observation."""
    project = result["project"]
    folder = cat.cfg.analysis_dir(project)
    assets = cat.get("manifest", project)["assets"]
    dest = folder/"recap-frames"
    dest.mkdir(parents=True, exist_ok=True)
    # Identical batches can have been analysed in another project on the same machine.
    # Recover the reduced evidence without opening unrelated originals or calling a model.
    projects = cat.cfg.root / "projects"
    pattern = "*/analysis/recap-frames" if cat.cfg.split else "*/recap-frames"
    caches = [p for p in projects.glob(pattern) if p != dest]
    pages = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SisuCutAI | Visual evidence</title><style>
body{background:#0b1520;color:#e6f4ff;font:16px/1.5 system-ui;margin:4%}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}
figure{margin:0;padding:12px;background:#152637} img{width:100%;height:auto}
b,a{color:#8de5e1} h2{border-top:1px solid #435261;padding-top:1em}
span{color:#ffbd75} p{max-width:85ch}</style>
<h1>SisuCutAI / Visual evidence</h1>
<p>Each image shows a single recording time. Ordinary cameras show the upright frame.
For 360° footage, the four horizon views face north on the local
camera map, east, south and west. The lower view looks down. Directions are relative to the
recording, independent of compass north. Click a sample to enlarge it.
Camera placement, subject and visibility are model estimates.</p>"""]
    pages.append(f"<p>{result['ready']} recordings · {result['images']} visual samples · "
                 f"{sum(v['measurements'] for v in result['videos'])} local measurements</p>")
    if name == "conversation":
        metrics = overview(result)
        coverage = metrics["reviewed_images"]
        pages.append(f"<p>Completed conversations: {result['general_ready']} of {len(result['videos'])}. "
                     f"Samples in conversations: {result['conversation_images']}. "
                     f"Context profiles: {metrics['astra_profiles']} ({metrics['astra_images']} samples). "
                     f"Possible context changes: {metrics['astra_changes']}. "
                     f"Combined Medium samples: {metrics['combined_images']}. "
                     f"Separate camera checks: {coverage['camera']}. High event checks: {coverage['verify']}. "
                     f"High transition rechecks: {coverage['transition']}. "
                     "Use the reviewed frame captions and review notes for corrections to initial summaries. "
                     "Earlier observations are labelled separately.</p>")
    for v in result["videos"]:
        a = assets[v["asset_id"]]
        pages.append(f"<h2 id='v{v['number']}'>{v['number']:02d} / {a['asset_id']} · {v['seconds']:.1f} s</h2>")
        for move in v.get("sweeps", []):
            label = "Orbit" if "orbit_candidate" in move["tags"] else "Height change"
            pages.append(f"<p><b>{label} candidate · {move['start_ms']/1000:.2f}–"
                         f"{move['end_ms']/1000:.2f} s</b> · Check the lower panel. "
                         "This local estimate does not identify the camera support.</p>")
        if profile := v.get("astra_profile"):
            pages.append(f"<details><summary>Tentative recording context · {escape(profile['model'])}</summary>")
            for sample in profile["samples"]:
                labels = " · ".join(f"{escape(sample[field])} ({sample[field+'_confidence']:.0%})"
                                    for field in ("mount","activity","setting"))
                pages.append(f"<p><b>{sample['t']/1000:.3f} s</b> · {labels}<br>{escape(sample['evidence'])}</p>")
            for change in profile["changes"]:
                fields = escape(", ".join(change["fields"]))
                pages.append(f"<p>Possible change in {fields} between {change['after_ms']/1000:.3f} "
                             f"and {change['by_ms']/1000:.3f} s.</p>")
            pages.append("</details>")
        if "recording_summary" in v:
            status = "complete" if v["adaptive_complete"] else "partial"
            pages.append(f'<p><b>Recording summary · {status} · {v["conversation_turns"]} turns</b><br>'
                         f'{escape(v["recording_summary"])}</p>')
            if v.get("revision_checks"):
                pages.append(f"<p>Historical context checks: {v['revision_checks']} · Corrections: {len(v['corrections'])}</p>")
            if v.get("reviews"):
                pages.append("<details><summary>Camera and event reviews</summary>")
                for review_batch in v["reviews"]:
                    times = review_batch["times"]
                    level = {"camera":"Medium framing","verify":"High event",
                             "transition":"High transition"}[review_batch["stage"]]
                    pages.append(f'<p><b>{level} · {times[0]/1000:.2f}–{times[-1]/1000:.2f} s</b> '
                                 f'{escape(review_batch["summary"])}</p>')
                pages.append("</details>")
        for batch in v["batches"]:
            if name == "conversation":
                mode = "Combined Medium" if batch.get("combined_policy") else "Initial Low"
                label = (f'Turn {batch["turn"]} · {escape(batch["stage"])} · {mode} summary' if "turn" in batch
                         else "Earlier observations")
                pages.append(f"<b>{label} · {escape(batch.get('model', luna.MODEL))}</b>")
            pages.append(f"<p>{escape(batch['summary'])}</p><section>")
            times = [r["t"] for r in batch["items"]]
            key = batch.get("key") or batch_key(a, times)
            paths = [dest/f"{key}-{t}.jpg" for t in times]
            for path in paths:
                if path.is_file():
                    continue
                source = next((p/path.name for p in caches if (p/path.name).is_file()),None)
                if source:
                    shutil.copyfile(source,path)
            if name == "recap" and not all(p.is_file() for p in paths):
                for path, im in zip(paths, projected(cat,a,times), strict=True):
                    im.save(path, quality=89)
            for path,r in zip(paths,batch["items"],strict=True):
                src = f"recap-frames/{path.name}"
                image = f'<a href="{src}"><img loading="lazy" src="{src}" alt="Sample"></a>' if path.exists() else 'Preview unavailable'
                detail = escape(" · ".join([r.get("setting",""), r.get("subject",""), *r.get("tags",[])]).strip(" ·"))
                metrics = [f"Pick {r['value']}/10"]
                if r.get("framed_by"):
                    metrics += [f"{r['framed_by'].title()} framing {r['framing_confidence']:.0%}"]
                    if r["box"] == [0,0,1000,1000]:
                        metrics.append("Whole tile · no tracking seed")
                if r.get("verified_by"):
                    metrics.append("High event review")
                if change := r.get("correction"):
                    detail += (f'<br><b>Revised using {change["evidence_ms"]/1000:.3f} s</b> '
                               f'{escape(change["reason"])}')
                if "visibility" in r:
                    metrics += [f"Visible {r['visibility']:.0%}", f"Confidence {r['confidence']:.0%}", escape(r["view"])]
                if r["spray"] or r["depth"] or "visibility" not in r:
                    metrics += [f"Spray {r['spray']}/4", f"Depth {r['depth']}/4"]
                pages.append(f'<figure>{image}'
                             f'<figcaption><b>{r["t"]/1000:.1f} s · {escape(r["activity"])} · {escape(r["mount"])}</b>'
                             f'<br><span>{" · ".join(metrics)}</span>'
                             f'<br>{escape(r["cue"])}<br>{detail}</figcaption></figure>')
            pages.append("</section>")
    path = folder/f"{name}.html"
    publish(path, "\n".join(pages + ["</html>"]))
    return path
