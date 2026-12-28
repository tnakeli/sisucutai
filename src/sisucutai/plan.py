"""Story selection, camera validation and immutable revision snapshots."""
import math
from pathlib import Path
import shutil
import time

from . import camera, providers, scout
from .core import SPHERICAL_KINDS, identifier, load, publish, require

BEATS = [
    {"landscape", "trees", "forest", "group", "mountain", "slope"},
    {"ski_turn", "skiing", "snowboarding", "skier", "tree_run"},
    {"snow_spray", "powder", "snow_cloud", "face_shot", "faceshot"},
    {"reaction", "laugh", "smile", "rest", "group", "laughing"}
]


def choices(index, items, *, ski=True):
    target = BEATS[index] if ski and index < len(BEATS) else set()
    for c in items:
        hits = [h for h in [c, *c["alternatives"]] if not h.get("camera", {}).get("handling")]
        if not hits:
            continue
        hit = max(hits, key=lambda h: (bool(target.intersection(h["tags"])), h["score"]))
        yield c, hit, bool(target.intersection(hit["tags"])) if ski else bool(hit["tags"])


def direct(project, edit, selection, assets):
    brief = selection["brief"]
    ski = brief.get("profile") == "powder" or any(
        s["name"].casefold() == "snow spray" for s in brief["sections"])
    # Retain several possible sequences so a short early shot cannot consume the only long take.
    states = [(0., [], [])]
    for i, section in enumerate(brief["sections"]):
        length = round(section["seconds"]*1000)
        options = list(choices(i, selection["items"], ski=ski))
        next_states = []
        for value, shots, missing in states:
            next_states.append((value, shots, missing+[section["name"]]))
            for c, hit, match in options:
                aid, peak = c["asset_id"], hit["peak_ms"]
                a = assets[aid]
                if any(s["candidate_id"] == c["candidate_id"] for s in shots):
                    continue
                if selection["backend"] != "mock" and not match:
                    continue
                lo, hi = a["range"]
                guidance = hit.get("camera", {})
                lo, hi = max(lo, guidance.get("start_ms", lo)), min(hi, guidance.get("end_ms", hi))
                previous = [s for s in shots if s["asset_id"] == aid]
                for s in previous:
                    if peak < s["source_in_ms"]:
                        hi = min(hi, s["source_in_ms"])
                    else:
                        lo = max(lo, s["source_out_ms"])
                duration = min(length, (hi-lo)//40*40)
                if duration < min(1000, length) or not lo <= peak < hi:
                    continue
                start = min(hi-duration, max(lo, peak-duration//2))
                cursor = shots[-1]["timeline_out_ms"] if shots else 0
                kind = a["kind"]
                shot = dict(shot_id=f"s{i+1}", candidate_id=c["candidate_id"], asset_id=aid, kind=kind,
                            section=section["name"], source_in_ms=start, source_out_ms=start+duration,
                            peak_ms=peak, timeline_in_ms=cursor, timeline_out_ms=cursor+duration,
                            reason=f"{section['name']} from {', '.join(hit['tags']) or 'test evidence'}. "
                                   "Independent cut. Check action and sound through the shot.",
                            alternatives=[other["candidate_id"] for other,h,m in options
                                          if m and other is not c][:3], locked=False)
                if kind in SPHERICAL_KINDS:
                    angle = camera.VIEWS[hit["view"] or c["proposed_view"]]
                    shot.update(keyframes=[dict(offset_ms=t, **angle) for t in (0, duration)], ease="smooth")
                else:
                    shot["framing"] = camera.FIT.copy()
                merit = duration/1000 + hit["score"]*.25 + match*.5
                mode = guidance.get("mode")
                if mode and ski and i < 3:
                    merit += .16 if mode in ("descent", "full_body") else -.12
                    merit += .12*(i == 0 and mode == "descent")
                    merit += .12*(i == 1 and mode == "full_body")
                elif mode:
                    merit += .10*(not guidance.get("review")) + .08*guidance.get("target_confidence", 0)
                    merit += .10*(i == 0 and mode in ("route", "scene", "follow"))
                    merit += .10*(i > 0 and mode in ("detail", "people", "action", "full_body"))
                merit += .14*(not previous) + .18*(kind in SPHERICAL_KINDS and i == 1)
                merit += .10*(kind == "flat" and i != 1) + .10*(i == 3 and bool(a["audio"]))
                merit += .10*(i == 0 and a["width"] > a["height"])
                next_states.append((value+merit, shots+[shot], missing))
        states = sorted(next_states, key=lambda x: -x[0])[:300]
    _, shots, missing = states[0]
    require(shots, "No supported story beats.", "Review candidates and import a proposed plan.")
    for shot in shots:
        steer(shot, selection)
    return dict(schema_version=1, project_id=project, edit_id=edit, brief_id=brief["id"],
                revision=1, base_revision=0, shots=shots, missing_beats=missing,
                basis=selection["backend"], visual_review="pending", cross_camera_sync="independent cuts")


def steer(shot, selection):
    """Apply the trajectory after story search, including when a secondary peak won."""
    from . import tracking
    track = selection.get("camera_tracks", {}).get(shot["asset_id"])
    if not track:
        return
    start, end, peak = shot["source_in_ms"], shot["source_out_ms"], shot["peak_ms"]
    shot["camera"] = tracking.describe(track, peak)
    if shot["kind"] == "flat":
        return
    keys = tracking.path(track, start, end, peak)
    if keys:
        shot.update(keyframes=keys, ease="linear")
        shot["reason"] += " " + {
            "descent": "Show the line down the slope.",
            "route": "Leave room along the route ahead.",
            "follow": "Frame the rider from behind with space ahead.",
            "equipment": "Keep the equipment low in frame with the route visible.",
            "full_body": "Keep the near subject and equipment in view.",
            "people": "Hold the interaction in frame.",
            "detail": "Emphasise the visible detail.",
            "action": "Frame the main action.",
            "scene": "Hold the setting."
        }[shot["camera"]["mode"]]
    else:
        shot["reason"] += " Hold the selected view and check the uncertain tracking interval."


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def validate_camera(s, duration, a):
    if s["kind"] == "flat":
        require("keyframes" not in s and "ease" not in s and "framing" in s, "Flat shot needs 2D framing only.")
        f = s["framing"]
        require(f["mode"] in ("fit", "crop") and f["rotation_applied"] is True, "Invalid flat framing.")
        if f["mode"] == "crop":
            x, y, w, h = f["rect"]
            require(f.get("reviewed") is True and all(number(v) for v in (x,y,w,h)) and
                    0 <= x < x+w <= 1 and 0 <= y < y+h <= 1, "Use a reviewed upright crop within [0,1].")
        else:
            require("rect" not in f, "A fit shot cannot specify a crop.")
    else:
        require("framing" not in s and a.get("mapping", {}).get("verified"), "Unverified spherical shot.")
        keys = s["keyframes"]
        offsets = [k["offset_ms"] for k in keys]
        require(2 <= len(keys) <= 64 and all(type(n) is int for n in offsets) and offsets[0] == 0
                and offsets[-1] == duration and offsets == sorted(set(offsets)), "Invalid keyframe boundaries.")
        require(s.get("ease", "smooth") in ("linear", "smooth"), "Invalid easing.")
        for k in keys:
            require(all(number(k[p]) for p in ("yaw", "pitch", "roll", "fov")) and -180 <= k["yaw"] <= 180
                    and -90 <= k["pitch"] <= 90 and k["roll"] == 0 and 5 <= k["fov"] <= 340,
                    "Check angles, level horizon and horizontal FOV.")


def validate(plan, assets, items, previous=None):
    cursor, ids, used, ranges = 0, set(), set(), {}
    candidates = {c["candidate_id"]: c for c in items}
    require(plan["schema_version"] == 1 and plan["shots"], "Empty or unsupported plan.")
    for s in plan["shots"]:
        sid, cid, aid = identifier(s["shot_id"]), s["candidate_id"], s["asset_id"]
        require(sid not in ids and cid not in used and cid in candidates and aid in assets, "Missing or duplicate ID.")
        ids.add(sid)
        used.add(cid)
        a, c = assets[aid], candidates[cid]
        require(aid == c["asset_id"] and s["kind"] == c["kind"] == a["kind"], "Asset or camera kind mismatch.")
        start, end, peak = s["source_in_ms"], s["source_out_ms"], s["peak_ms"]
        duration = end - start
        require(all(type(v) is int for v in (start, end, peak, s["timeline_in_ms"], s["timeline_out_ms"]))
                and a["range"][0] <= start <= peak < end <= a["range"][1], "Shot outside selected bounds.")
        require(start < c["end_ms"] and end > c["start_ms"] or
                any(start <= h["peak_ms"] < end for h in c["alternatives"]), "Shot misses its candidate.")
        require(all(start >= y or end <= x for x,y in ranges.get(aid, [])), "Repeated source frames.")
        ranges.setdefault(aid, []).append((start, end))
        require(s["timeline_in_ms"] == cursor and s["timeline_out_ms"] == cursor+duration
                and duration >= 40 and s.get("speed", 1) == 1, "Timeline must be gapless at normal speed.")
        cursor += duration
        require(cursor <= 25000 and isinstance(s["reason"], str) and s["reason"].strip()
                and isinstance(s["section"], str) and type(s.get("locked", False)) is bool,
                "Invalid shot details or pilot exceeds 25 seconds.")
        validate_camera(s, duration, a)
    if previous:
        for s in previous["shots"]:
            require(not s.get("locked") or s in plan["shots"], "Locked shot changed.")
    return cursor


def publish_revision(stage, dest):
    """Allow short Windows file locks to clear without replacing an existing revision."""
    for delay in (0.05, 0.15, 0.4, 0.8, None):
        require(not dest.exists(), "Revision folder already exists.", "Preserve the previous work and check the catalogue.")
        try:
            stage.rename(dest)
            return
        except PermissionError:
            if delay is None:
                raise
            time.sleep(delay)


def save(cat, project, edit, proposal):
    selection = scout.selection(cat, project, edit)
    require(selection["brief"]["target_s"] == 25 and selection["brief"]["aspect"] == "16:9",
            "Draft assembly currently supports the 25-second landscape pilot only.")
    inv = cat.inventory(project)
    folder = cat.edit_dir(project, edit)
    key = project + "/" + edit
    current = cat.get("latest", key, 0)
    require(current < 3, "The pilot allows at most two corrections.")
    require(proposal or not current, "A revision exists.", "Use plan --import with a new revision.")
    plan = load(proposal) if proposal else direct(project, edit, selection, inv["assets"])
    require(plan["project_id"] == project and plan["edit_id"] == edit and plan["brief_id"] == selection["brief"]["id"]
            and type(plan["revision"]) is int and type(plan["base_revision"]) is int
            and plan["revision"] == current+1 and plan["base_revision"] == current,
            "Stale plan or mismatched edit.", "Start from a copy of the latest revision.", "STALE_PLAN")
    previous = cat.get("plans", f"{key}/{current}")
    from . import feedback
    feedback.constrain(feedback.active(cat,project), plan["shots"], edit)
    duration = validate(plan, inv["assets"], selection["items"], previous)
    plan.update(visual_review="pending", basis=selection["backend"], shortfall_ms=25000-duration,
                manifest=inv["id"], cross_camera_sync="independent cuts")
    plan["missing_beats"] = [s["name"] for s in selection["brief"]["sections"]
                             if not any(h["section"] == s["name"] for h in plan["shots"])]
    from .evidence import review, report
    source = folder / "shortlist"
    if not (source / "selection.json").exists() or load(source / "selection.json") != selection:
        review(cat, project, edit)
    rev = current+1
    dest = folder / f"v{rev:03d}"
    require(not dest.exists(), "Revision folder already exists.", "Preserve the previous work and check the catalogue.")
    import tempfile
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp) / "revision"
        shutil.copytree(source, stage)
        publish(stage/"plan.json", plan)
        report(stage, selection, plan)
        publish_revision(stage, dest)
    cat.db.execute("BEGIN")
    try:
        cat.put("plans", f"{key}/{rev}", plan)
        cat.put("decisions", f"{key}/{rev}", {"manual": bool(proposal), "shots": plan["shots"]})
        cat.put("latest", key, rev)
        cat.db.commit()
    except BaseException:
        cat.db.rollback()
        raise
    return dict(revision=rev, plan_path=str(dest/"plan.json"), missing_beats=plan["missing_beats"],
                shortfall_ms=25000-duration)


def read(cat, project, edit, revision):
    plan = cat.get("plans", f"{project}/{edit}/{revision}")
    folder = cat.edit_dir(project, edit) / f"v{revision:03d}"
    require(plan and plan == load(folder/"plan.json"), "Missing or modified plan.", "Import corrections as a new revision.")
    require(providers.compatible(plan["basis"], cat.cfg.vision["backend"]), "Wrong backend for this revision.")
    require(load(folder/"selection.json")["manifest"] == plan["manifest"], "Inventory mismatch.")
    return plan, folder
