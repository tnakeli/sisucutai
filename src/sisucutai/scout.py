"""Checkpoint observations by source clock, then rank without touching the model."""
import re
import sys
import time

import numpy as np

from . import camera, providers
from .core import SPHERICAL_KINDS, ScoutError, digest, identifier, load, require
from .inventory import pcm, projection_question
from .vision import Vision, usage


def midpoints(lo, hi, step=2000):
    return [(t + min(hi, t+step)) // 2 for t in range(lo, hi, step)]


def max_measurement_args(media, lo, hi, filters):
    """Include both MAX strips in scalar changes. Only the native renderer creates views."""
    tracks = f"[0:{media['video_index']}][0:{media['second_video_index']}]"
    return ["-ss", lo/1000, "-noautorotate", "-i", media["path"], "-t", (hi-lo)/1000,
            "-filter_complex", f"{tracks}vstack=shortest=1,{filters}[stats]",
            "-map", "[stats]", "-f", "rawvideo", "-"]


def measures(cat, a):
    """Five readings per second. Lens pixels are only used for scalar statistics."""
    lo, hi = a["range"]
    media = a.get("proxy", a)
    key = digest("metrics2", a["sha256"], media["sha256"], lo, hi)
    saved = cat.get("metrics", key)
    if saved is not None:
        return saved
    if hi-lo > 120_000:
        # Bound decoded pixel and audio buffers on long recordings.
        result = []
        for start in range(lo, hi, 120_000):
            part = measures(cat, dict(a, range=[start, min(hi, start + 120_000)]))
            result.extend(part)
        cat.put("metrics", key, result)
        return result
    filters = "fps=5,scale=48:27,format=gray"
    if a["kind"] == "gopro_max":
        raw = cat.cfg.ff(*max_measurement_args(media, lo, hi, filters))
    else:
        raw = cat.cfg.ff("-ss", max(0, lo/1000 + media["start_s"] - media["format_start"]),
                         "-t", (hi-lo)/1000, "-i", media["path"], "-map", f"0:{media['video_index']}",
                         "-vf", filters, "-f", "rawvideo", "-")
    frames = np.frombuffer(raw, np.uint8).reshape((-1, 48*27)).astype(float) / 255
    sound = pcm(cat.cfg, a, lo, hi).astype(float) / 32768 if a["audio"] else []
    result = []
    for i, current in enumerate(frames):
        prev = frames[max(0, i-1)]
        samples = sound[1600*i:1600*(i+1)]
        energy = float(np.sqrt(np.mean(samples**2))) if len(samples) else None
        result.append(dict(t=lo+i*200+100, brightness=float(current.mean()),
                           change=float(abs(prev.mean()-current.mean())),
                           motion=float(np.mean(abs(prev-current))),
                           obscured=float(max(0, 1-current.std()*12)), audio=energy))
    cat.put("metrics", key, result)
    return result


def signals(metrics, t, lo):
    i = (t-lo)//200
    near = metrics[max(0, i-5):i+5]
    if not near:
        return {}
    def energy(m):
        return min(1., m["motion"]*3 + m["change"] + (m["audio"] or 0) + m["obscured"]*.1)
    peak = max(near, key=energy)
    return dict(peak, burst=energy(peak))


def sample_index_key(project, inv, vision):
    keys = [project, inv["id"], vision.key]
    if any(asset["kind"] == "flat" for asset in inv["assets"].values()):
        keys.append(vision.inference_key(["flat"]))
    if any(asset["kind"] == "gopro_max" for asset in inv["assets"].values()):
        keys.append(camera.MAX_PROJECTION)
    return digest(*keys)


def engine(cat):
    service = providers.service(cat.cfg)
    return service.engine(cat) if service else Vision(cat)


def catalogue(cat, project):
    """Read the current observation set without opening the source media."""
    inv = cat.get("manifest", project)
    require(inv, "No inventory.", "Run scan first.")
    vision = engine(cat)
    questions = projection_question(inv["assets"])
    if cat.get("roots", project):
        from .library import catalogue as library_catalogue
        return library_catalogue(cat, project, inv, vision) | questions
    index = cat.get("samples", sample_index_key(project, inv, vision), {})
    videos = {aid: dict(asset_id=aid, kind=a["kind"], range_ms=a["range"],
                        coarse=0, refined=0) for aid, a in inv["assets"].items()}
    for key, coarse in index.items():
        row = cat.get("observations", key)
        if row and row["asset_id"] in videos:
            videos[row["asset_id"]]["coarse" if coarse else "refined"] += 1
    edits = []
    for key, in cat.db.execute("SELECT id FROM records WHERE category='selection' ORDER BY id"):
        if key.startswith(project + "/"):
            selection = cat.get("selection", key)
            if selection["manifest"] == inv["id"] and providers.compatible(selection["backend"], vision.backend):
                edits.append(key.split("/", 1)[1])
    return dict(project=project, backend=vision.backend, model=vision.model_id,
                videos=list(videos.values()), edits=edits, observation_count=sum(
                    v["coarse"]+v["refined"] for v in videos.values())) | questions


def analyze(cat, project, inv=None, vision=None, windows=None, *, stopped=None, alternatives=()):
    start = time.monotonic()
    inv = inv or cat.inventory(project)
    require(inv["assets"], "No usable recordings.", "Check unresolved entries from scan.")
    vision = vision or engine(cat)
    cloud = vision.backend in providers.SERVICES
    root_key = sample_index_key(project, inv, vision)
    # Dense library passes rebuild their index from exact matches across services.
    # A pilot instead accumulates separate selections under its own service.
    lookup = {} if alternatives else cat.get("samples", root_key, {})
    failed = hits = count = 0

    def save(row, obs):
        key = row.pop("key")
        cat.put("observations", key, dict(row, observation=obs))
        lookup[key] = lookup.get(key, False) or windows is None
        if not stopped:
            cat.put("samples", root_key, lookup)

    def groups():
        nonlocal failed, hits, count
        for aid, a in inv["assets"].items():
            lo, hi = a["range"]
            views = camera.view_map(a)
            ranges = [(lo, hi)] if windows is None else windows.get(aid, [])
            if not ranges:
                continue
            targets = [t for x, y in ranges for t in midpoints(x, y, 2000 if windows is None else 250)]
            count += len(targets)
            try:
                frames = camera.presentation(cat, a)
                measures(cat, a)
            except (ScoutError, ValueError, KeyError) as exc:
                cat.error(aid, "PROBE_FAILED", type(exc).__name__)
                failed += len(targets)
                continue
            projection = digest("extract-v3", views, a["sha256"], a.get("proxy", {}).get("sha256"),
                                [384, 216, 2, 2] if a["kind"] in SPHERICAL_KINDS else camera.size(a), 768)
            projection = camera.projection_key(a, projection)
            pending = {}
            inferences = [v.inference_key(views) for v in (vision, *alternatives)]
            for target in targets:
                t, pts = camera.nearest(frames, target)
                keys = [digest(inference, projection, pts) for inference in inferences]
                key = next((k for k in keys if cat.get("observations", k)), None)
                if key:
                    hits += 1
                    lookup[key] = lookup.get(key, False) or windows is None
                else:
                    pending.setdefault((t, pts), (keys[0], target))
            if pending and not cloud and not vision.live:
                raise ScoutError("MODEL_OFFLINE", "Missing samples require the local model.",
                                 "Start Ollama and verify the configured model in doctor.", 1)
            todo = sorted(pending)
            if cloud:
                from .luna import LIMIT
                batch = LIMIT
            else:
                batch = 12 if a["kind"] in SPHERICAL_KINDS else 1
            if todo and vision.backend != "mock":
                print(f"{aid} | {len(todo)} missing samples", file=sys.stderr, flush=True)
            for i in range(0, len(todo), batch):
                if stopped and stopped():
                    return
                group = todo[i:i+batch]
                try:
                    images = list(camera.extract(cat.cfg, a, group))
                    require(len(images) == len(group), "Missing decoded samples.")
                except (ScoutError, OSError, ValueError) as exc:
                    cat.error(aid, "EXTRACT_FAILED", str(exc) if isinstance(exc, ScoutError) else type(exc).__name__)
                    failed += len(group)
                    continue
                rows = []
                for (t, pts), image in zip(group, images, strict=True):
                    key, target = pending[t, pts]
                    thumb = image.convert("L").resize((16, 9)).tobytes().hex()
                    rows.append(dict(key=key, asset_id=aid, kind=a["kind"], t=t, pts=pts, target=target,
                                     appearance=thumb, views=views, size=image.size, model=vision.model_id,
                                     inference=inferences[0], projection=projection,
                                     backend=vision.backend))
                if stopped and stopped():
                    return
                yield rows, images

    if cloud:
        vision.process(groups(), save)
    else:
        for rows, images in groups():
            for row, image in zip(rows, images, strict=True):
                try:
                    obs, row["size"] = vision.observe(row["key"], image, row["views"], row["t"])
                except ScoutError as exc:
                    cat.error(row["key"], exc.code, str(exc))
                    failed += 1
                    continue
                save(row, obs)
                if vision.backend == "ollama":
                    print(f"{row['asset_id']} | saved {row['t']} ms | {vision.calls} calls | "
                          f"{vision.retries} retries", file=sys.stderr, flush=True)
    cat.put("samples", root_key, lookup)
    resources = {}
    if cloud:
        resources = dict(workers=vision.workers, batches=vision.stats,
                         **{k: sum(b.get(k, 0) for b in vision.stats)
                            for k in ("input_tokens", "cached_input_tokens", "output_tokens")})
    elif vision.calls and vision.backend == "ollama":
        resources = usage(cat.cfg)
    return dict(sample_count=count, vision_calls=vision.calls, cache_hits=hits, failed_count=failed,
                elapsed_s=round(time.monotonic()-start, 3), backend=vision.backend, model_digest=vision.model_id,
                retries=vision.retries, resources=resources)


def evidence_cues(text, profile):
    """Derive editable ranking hints from affirmative phrases, keeping the observation intact."""
    clauses = re.split(r"[,.;!?]|\bbut\b", text.lower())
    positive = [" " + " ".join(re.findall(r"[a-z]+", clause)) + " " for clause in clauses
                if not re.search(r"\b(no|not|never|without|unclear|possibly|might|could|cannot|lack|lacks)\b"
                                 r"|n't\b", clause)]
    return {tag: phrase for tag, phrases in profile.get("evidence_phrases", {}).items()
            for phrase in phrases if any(f" {phrase} " in clause for clause in positive)}


def score(row, profile, metrics, lo):
    obs = row["observation"]
    phrases = evidence_cues(obs["evidence"], profile)
    context = row.get("camera", {})
    context_tags = [context[k] for k in ("activity", "setting", "intent")] if context.get("target_confidence", 0) >= .6 else []
    tags = list(dict.fromkeys([*obs["tags"], *phrases, *context_tags]))
    cues = signals(metrics, row["t"], lo)
    protected = any(t in profile["protect"] for t in tags)
    def weight(field):
        return max((profile[field].get(t, 0) for t in tags), default=0)
    components = dict(tags=weight("boost"), interest=obs["interest"], clarity=obs["clarity"],
                      confidence=obs["confidence"], motion=cues.get("burst"),
                      audio=min(1., cues["audio"]*6) if cues.get("audio") is not None else None)
    weights = dict(tags=.30, interest=.27, clarity=.14, confidence=.09, motion=.12, audio=.08)
    known = [k for k in components if components[k] is not None]
    value = sum(weights[k]*components[k] for k in known) / sum(weights[k] for k in known)
    penalty = .32*weight("penalize") + (0 if protected else .12*(obs["occlusion"] or 0))
    components.update(penalty=penalty, protected=protected)
    return dict(score=round(min(1., max(0., value-penalty+(.07 if protected else 0))), 4),
                components=components, peak_ms=row["t"], view=obs["best_view"], tags=tags,
                model_tags=obs["tags"], phrase_matches=phrases,
                uncertainty=round(1-obs["confidence"], 3), evidence=obs["evidence"],
                burst_ms=cues.get("t") if cues.get("burst", 0) >= .32 else None)


def rank(cat, inv, index, profile, *, contexts=None, project=None):
    from . import tracking, feedback
    decisions = feedback.active(cat, project) if project else []
    by_asset = {}
    for key in index:
        row = cat.get("observations", key)
        by_asset.setdefault(row["asset_id"], []).append(row)
    events = []
    for aid, rows in by_asset.items():
        a = inv["assets"][aid]
        lo, hi = a["range"]
        metrics = measures(cat, a)
        track = tracking.saved(cat, a, project) if project else None
        if track:
            for row in rows:
                row["camera"] = tracking.hint(track, row["t"])
        ranked = sorted((score(r, profile, metrics, lo) for r in rows), key=lambda r: -r["score"])
        if contexts and aid in contexts:
            story = contexts[aid]
            highlights = {e["peak_ms"]: e for e in story["highlights"]}
            for hit in ranked:
                event = highlights.get(hit["peak_ms"])
                if event:
                    hit["recording_event"] = event["label"]
                    hit["score"] = round(min(1., hit["score"] + .08), 4)
                    hit["components"]["recording_event"] = .08
            ranked.sort(key=lambda hit: -hit["score"])
        if decisions:
            kept = []
            for hit in ranked:
                updated, hits = feedback.adjust(decisions, aid, hit["peak_ms"], hit["tags"], hit["score"])
                if updated is None:
                    continue
                if hits:
                    hit["feedback_ids"] = [e["id"] for e in hits]
                    hit["components"]["feedback"] = round(updated-hit["score"],4)
                    hit["score"] = round(min(1.,max(0.,updated)),4)
                kept.append(hit)
            ranked = sorted(kept, key=lambda x:-x["score"])
        signatures = {r["t"]: np.frombuffer(bytes.fromhex(r["appearance"]), np.uint8).astype(float)
                      for r in rows if r.get("appearance")}
        local = []
        spacing = max(1, profile["min_gap_ms"])
        half = min(spacing//2, profile["shot_ms"][1]//2, 2400)
        for hit in ranked:
            if contexts and len(local) >= 20:
                break
            t = hit["peak_ms"]
            match = next((e for e in local if abs(e["peak_ms"]-t) < spacing), None)
            if match:
                if len(match["alternatives"]) < 5:
                    match["alternatives"].append({k: hit[k] for k in ("peak_ms", "score", "view", "tags")})
                continue
            if hit["score"] < .30 and not hit["components"]["protected"]:
                continue
            if t in signatures and any(
                    e["peak_ms"] in signatures and set(e["tags"]) == set(hit["tags"])
                    and abs(signatures[t] - signatures[e["peak_ms"]]).mean() < 3
                    for e in local):
                continue
            cid = "c" + digest(aid, t)[:12]
            view = hit["view"] or next(iter(camera.view_map(a)))
            reason = (f"{hit['evidence'].rstrip(' ,')} · Tags {', '.join(hit['model_tags']) or 'unknown'}. "
                      f"Profile {hit['components']['tags']:.2f}, confidence {1-hit['uncertainty']:.2f}.")
            if hit["phrase_matches"]:
                reason += " Matched text " + ", ".join(hit["phrase_matches"].values()) + "."
            context = []
            for phase, candidates in [("approach", [r for r in rows if t-half <= r["t"] < t]),
                                      ("recovery", [r for r in rows if t < r["t"] <= t+half])]:
                if candidates:
                    moment = min(candidates, key=lambda r: abs(abs(r["t"]-t) - 1000))
                    context.append(dict(phase=phase, time_ms=moment["t"],
                                        evidence=moment["observation"]["evidence"]))
            if contexts and aid in contexts:
                hit["activities"] = contexts[aid]["activities"]
                hit["uncertainties"] = contexts[aid]["uncertainties"]
                if "recording_event" in hit:
                    reason += " Recording event: " + hit["recording_event"] + "."
            local.append(dict(hit, candidate_id=cid, asset_id=aid, kind=a["kind"], start_ms=max(lo,t-half),
                              context=context,
                              end_ms=min(hi,t+half), alternatives=[], proposed_view=view, reason=reason,
                              other_views=[v for v in camera.view_map(a) if v != view]))
        events.extend(local)
    return diverse(events)


def diverse(events):
    # Discount repeated sources and tag combinations, keeping evidence and scores intact.
    selected = []
    while events and len(selected) < 20:
        def priority(e):
            repeats = sum(e["asset_id"] == c["asset_id"] for c in selected)
            similar = sum(e["tags"] == c["tags"] for c in selected)
            return e["score"] - .10*repeats - .08*similar
        best = max(events, key=priority)
        best["rank_score"] = round(priority(best), 4)
        selected.append(best)
        events.remove(best)
    return selected


def refine_windows(inv, items):
    budget = inv["summary"]["covered_ms"] // 2500 * 250
    windows, skipped = {}, []
    if not items:
        return windows, skipped
    uncertain = max(items, key=lambda e: e["uncertainty"])
    order = [items[0], uncertain] + items[1:]
    seen = set()
    for e in order:
        aid = e["asset_id"]
        if e["candidate_id"] in seen:
            continue
        seen.add(e["candidate_id"])
        lo, hi = inv["assets"][aid]["range"]
        x, y = max(lo, e["start_ms"]-2000), min(hi, e["end_ms"]+2000)
        cap = budget
        if e is items[0] and uncertain is not e and budget >= 500:
            cap -= max(250, budget//1250*250)
        if cap < 250:
            skipped.append([aid, x, y])
            continue
        center = e["burst_ms"] or e["peak_ms"]
        length = min(cap, y-x)
        left = max(x, min(y-length, center-length//2))
        right = left + length
        if x < left:
            skipped.append([aid, x, left])
        if y > right:
            skipped.append([aid, right, y])
        intervals = windows.setdefault(aid, [])
        before = sum(b-a for a, b in intervals)
        merged = []
        for a, b in sorted(intervals+[(left, right)]):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(b, merged[-1][1])
            else:
                merged.append([a, b])
        budget -= sum(b-a for a, b in merged) - before
        windows[aid] = merged
    return windows, skipped


def select(cat, project, edit, brief_file, refine):
    if cat.get("roots", project):
        from .library import select as library_select
        return library_select(cat, project, edit, load(brief_file), refine)
    inv, vision = cat.inventory(project), engine(cat)
    brief = load(brief_file)
    require(brief["target_s"] == 25 and brief["aspect"] == "16:9" and
            sum(s["seconds"] for s in brief["sections"]) == 25 and all(s["seconds"] > 0 for s in brief["sections"]),
            "Use the 25-second landscape pilot brief.")
    profile = load(cat.cfg.profiles / (identifier(brief["profile"]) + ".json"))
    key = sample_index_key(project, inv, vision)
    index = cat.get("samples", key, {})
    require(index, "No observations for this inventory and backend.", "Run analyze --pilot.")
    coarse = {k: v for k, v in index.items() if v}
    details = dict(vision_calls=0, failed_count=0)
    if refine:
        windows, skipped = refine_windows(inv, rank(cat, inv, coarse, profile, project=project))
        details = analyze(cat, project, inv, vision, windows)
        details.update(windows=windows, skipped=skipped)
        index = cat.get("samples", key)
    items = rank(cat, inv, index, profile, project=project)
    total = sum(len(midpoints(*a["range"])) for a in inv["assets"].values())
    stats = dict(edit_id=edit, candidate_count=len(items), observation_count=len(index),
                 missing_coarse=max(0, total-len(coarse)), **details)
    from . import tracking
    selection = dict(items=items, brief=brief, manifest=inv["id"], backend=vision.backend,
                     camera_tracks=tracking.attach(cat, project, inv, items),
                     model=vision.model_id, stats=stats)
    cat.put("selection", project + "/" + edit, selection)
    return stats


def selection(cat, project, edit):
    data = cat.get("selection", project + "/" + edit)
    require(data, "Edit missing.", "Run select first.")
    require(data["manifest"] == cat.get("manifest", project)["id"], "Inventory changed.", "Rerun select.")
    require(providers.compatible(data["backend"], cat.cfg.vision["backend"]),
            "Selected backend changed.", "Rerun select.")
    return data
