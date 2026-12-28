"""Compute, store and search moments found by the local motion and sound detectors.

A row in the detections table records which detector, version, signal, model and thresholds produced a
result. Its findings are in the moments table. Results belong to the recording's content, so every
project and edit shares them. Older results stay as history when a detector changes.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np

from . import audio, motion, published, voices
from .core import ScoutError, encode, require
from .inventory import file_hash

KINDS = ("jump", "impact", "g_force", "surge", "action", "still", "shout", "laughter")
WORDS = {"jump": "jump", "jumps": "jump", "jumping": "jump", "airborne": "jump",
         "fall": "impact", "falls": "impact", "crash": "impact", "crashes": "impact", "impact": "impact",
         "shout": "shout", "shouting": "shout", "whoop": "shout", "scream": "shout", "yell": "shout",
         "laugh": "laughter", "laughing": "laughter", "laughter": "laughter",
         "braking": "surge", "brake": "surge", "acceleration": "surge", "deceleration": "surge",
         "compression": "g_force"}
WORKERS = 4
MIN_CUE_GAP_MS = 450


DETECTORS = {"motion": motion, "voices": voices}


def latest(cat, a, detector):
    """Return the newest stored run that covers the asset's range."""
    row = cat.db.execute(
        "SELECT id, version, input, model, settings, computed FROM detections WHERE content=? AND detector=? "
        "AND start_ms<=? AND end_ms>=? ORDER BY id DESC LIMIT 1", (a["sha256"], detector, *a["range"])).fetchone()
    return dict(zip(("id", "version", "input", "model", "settings", "computed"), row)) if row else None


def current(cat, a, detector, model=""):
    run = latest(cat, a, detector)
    code = DETECTORS[detector]
    # Installing the sound model later adds laughter to earlier results.
    return bool(run and run["version"] == code.VERSION and run["settings"] == encode(code.SETTINGS)
                and (run["model"] or not model))


def save(cat, a, detector, signal, found, model="", span=None):
    code = DETECTORS[detector]
    cat.db.execute("BEGIN IMMEDIATE")
    try:
        run = cat.db.execute(
            "INSERT INTO detections(content,detector,version,input,model,settings,start_ms,end_ms,computed) "
            "VALUES(?,?,?,?,?,?,?,?,?)", (a["sha256"], detector, code.VERSION, signal, model, encode(code.SETTINGS),
                                          *(span or a["range"]), time.time())).lastrowid
        cat.db.executemany(
            "INSERT INTO moments(detection,kind,start_ms,end_ms,score,details) VALUES(?,?,?,?,?,?)",
            [(run, e["kind"], e["start_ms"], e["end_ms"], e["score"],
              encode({k: v for k, v in e.items() if k not in ("kind", "start_ms", "end_ms", "score")})) for e in found])
        cat.db.commit()
    except BaseException:
        cat.db.rollback()
        raise


def sound_model(cfg):
    """Load the optional sound model for laughter if it is installed. Return it with its identity."""
    if not audio.status(cfg)["yamnet"]:
        return None, ""
    model = audio.LocalModels(cfg, "events")
    model.scores(np.zeros(audio.RATE, np.float32))  # Load once before the worker threads share it.
    return model, "yamnet "+file_hash(model.sounds/"yamnet.onnx")[:16]


def update(cat, project, asset=None, tick=None):
    """Fill in missing results. A problem with one recording never blocks the others or an import."""
    inv = cat.get("manifest", project)
    require(inv and (not asset or asset in inv["assets"]), "Unknown recording or inventory.")
    assets = [a for aid, a in inv["assets"].items() if asset in (None, aid)]
    computed, failed, unsupported = Counter(), [], 0
    online = {}

    def available(a):
        aid = a["asset_id"]
        if aid not in online:
            try:
                cat.check_media(project, [a])
                online[aid] = None
            except (ScoutError, OSError) as exc:
                online[aid] = str(exc)
        return online[aid] is None

    def problem(a, part, exc):
        failed.append(dict(asset_id=a["asset_id"], part=part,
                           reason=str(exc) if isinstance(exc, ScoutError) else type(exc).__name__))

    for a in assets:
        if tick:
            tick()
        if a["kind"] not in motion.READERS:
            unsupported += 1
        elif not current(cat, a, "motion"):
            if not available(a):
                problem(a, "motion", ScoutError("OFFLINE", online[a["asset_id"]]))
                continue
            try:
                samples = motion.read(a)
                save(cat, a, "motion", f"{samples.source} motion sensor" if samples else "no motion sensor data",
                     motion.detect(samples) if samples else [], span=(0, a["duration_ms"]))
                computed["motion"] += 1
            except Exception as exc:  # An unknown trailer must not stop the import.
                problem(a, "motion", exc)

    installed = audio.status(cat.cfg)["yamnet"]
    pending = [a for a in assets if a.get("audio") and not current(cat, a, "voices", installed)]
    queue = []
    for a in pending:
        if available(a):
            queue.append(a)
        else:
            problem(a, "sound", ScoutError("OFFLINE", online[a["asset_id"]]))
    model, identity = None, ""
    if queue and installed:
        try:
            model, identity = sound_model(cat.cfg)
        except Exception as exc:
            # A broken optional model must not block import or repeat pitch-only work.
            installed = False
            for a in queue:
                problem(a, "sound_model", exc)
            queue = [a for a in queue if not current(cat, a, "voices")]
    pool = ThreadPoolExecutor(WORKERS)
    try:
        tasks = [(a, pool.submit(voices.analyze, cat.cfg, a, model)) for a in queue]
        for a, task in tasks:
            if tick:
                tick()
            try:
                save(cat, a, "voices", "camera sound", task.result(), identity)
                computed["sound"] += 1
            except Exception as exc:
                problem(a, "sound", exc)
    finally:
        pool.shutdown(cancel_futures=True)
    counts = Counter(e["kind"] for a in assets for e in events(cat, a))
    return dict(computed=dict(computed), without_motion_reader=unsupported, failed=failed,
                sound_model=installed, counts={k: counts[k] for k in KINDS if counts[k]})


def events(cat, a):
    """Return the newest findings inside the asset's range, each with its origin."""
    lo, hi = a["range"]
    out = []
    for detector in DETECTORS:
        run = latest(cat, a, detector)
        if run:
            origin = dict(detector=detector, version=run["version"], input=run["input"], run=run["id"],
                          **({"model": run["model"]} if run["model"] else {}))
            out += [dict(json.loads(details), kind=kind, start_ms=start, end_ms=end, score=score, source=origin)
                    for kind, start, end, score, details in cat.db.execute(
                        "SELECT kind, start_ms, end_ms, score, details FROM moments "
                        "WHERE detection=? AND start_ms<? AND end_ms>?", (run["id"], hi, lo))]
    return sorted(out, key=lambda e: (e["start_ms"], e["kind"]))


def priority(event):
    """Prefer corroborated shouts. A loud pitched sound alone can be radio speech or a whistle."""
    evidence = event.get("evidence", [])
    if event["kind"] == "shout" and "pitch" in evidence:
        return (0 if "sound_model" in evidence else 2), -event["score"]
    return 1, -event["score"]


def search(cat, project, kinds=(), asset=None, limit=20):
    """List the best supported moments first. A score of 1 is the detection threshold of that kind.

    Scores of different kinds are not comparable. A mixed list takes the best of each kind in turn.
    """
    from .recap import ordered
    inv = cat.get("manifest", project)
    require(inv and (not asset or asset in inv["assets"]), "Unknown recording or inventory.")
    require(1 <= limit <= 500, "Choose a limit from 1 to 500.")
    used = published.ranges(cat)
    installed = audio.status(cat.cfg)["yamnet"]
    rows, pending = [], 0
    for number, a in enumerate(ordered(inv), 1):
        if asset and asset != a["asset_id"]:
            continue
        pending += (a["kind"] in motion.READERS and not current(cat, a, "motion") or
                    bool(a.get("audio")) and not current(cat, a, "voices", installed))
        for e in events(cat, a):
            if not kinds or e["kind"] in kinds:
                names = published.names(used, a, e["start_ms"], e["end_ms"])
                rows.append(dict(e, asset_id=a["asset_id"], number=number,
                                 **({"published_in": names} if names else {})))
    rows.sort(key=lambda e: (priority(e), e["number"], e["start_ms"]))
    counts, order = Counter(), []
    for e in rows:
        order.append((counts[e["kind"]], KINDS.index(e["kind"])))
        counts[e["kind"]] += 1
    rows = [rows[i] for i in sorted(range(len(rows)), key=order.__getitem__)]
    return dict(items=rows[:limit], counts={k: counts[k] for k in KINDS if counts[k]}, recordings_pending=pending,
                note="Local estimates. Check each moment in the picture and sound.")


def requested(query):
    """Map ordinary search words to detector kinds."""
    return sorted({WORDS[w] for w in query.lower().replace("_", " ").split() if w in WORDS})


def cues(cat, a, limit=2):
    """Return times worth an extra look in a new visual analysis, at most two per 36 seconds."""
    lo, hi = a["range"]
    blocks = Counter()
    picked = []
    for e in sorted(events(cat, a), key=priority):
        if e["kind"] not in ("jump", "impact", "shout", "laughter"):
            continue
        t = (max(lo, e["start_ms"])+min(hi, e["end_ms"]))//2
        block = (t-lo)//36000
        # A shout and a laugh can describe the same sound. The visual pass skips samples this close.
        if blocks[block] < limit and all(abs(t-other) >= MIN_CUE_GAP_MS for other in picked):
            picked.append(t)
            blocks[block] += 1
    return sorted(picked)
