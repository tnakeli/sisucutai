"""Incremental archive index, cooperative queue and offline recording summaries."""
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid

from . import camera, inventory, moments, providers, scout, story
from .core import ScoutError, digest, encode, identifier, load, publish, require


def roots_for(cat, project, sources, replace):
    saved = cat.get("roots", project, [])
    require(saved or not cat.get("source", project), "This ID belongs to an existing pilot.",
            "Choose a separate library ID. The observation cache is shared.")
    require(not replace or sources, "Specify the replacement source folders.")
    roots = [] if replace else [Path(p) for p in saved]
    for source in sources or []:
        path = source.resolve()
        if path not in roots:
            roots.append(path)
    require(roots, "Specify at least one source folder for a new library.")
    for i, root in enumerate(roots):
        require(root.is_dir() and root.resolve() == root, "A source folder is unavailable or redirected.")
        require(cat.cfg.allows_source(root), "Source folder overlaps generated data.")
        for other in roots[:i]:
            require(not root.is_relative_to(other) and not other.is_relative_to(root),
                    "Source folders and the data directory must be separate.")
    return roots


def cache_key(asset, vision):
    key = digest("library-v1", story.VERSION, asset["sha256"], asset.get("proxy", {}).get("sha256"),
                 asset["range"], camera.view_map(asset), vision.inference_key(camera.view_map(asset)),
                 "extract-v3", 2000, 250)
    return camera.projection_key(asset, key)


def saved_key(cat, asset, vision):
    """Keep a finished analysis of either service. Otherwise plan the work for the current one."""
    keys = [cache_key(asset, e) for e in (providers.engines(cat) if vision.backend != "mock" else [vision])]
    return next((k for k in keys if cat.get("analysis", k)), keys[0])


def index(cat, project, sources=None, replace=False, verify=False, tick=None, *, projections=()):
    roots = roots_for(cat, project, sources, replace)
    prior = cat.get("manifest", project, {}).get("assets", {})
    vision = scout.engine(cat)
    require(vision.backend in (*providers.SERVICES, "mock"), "Use the Codex or Claude backend for a library.")
    inv = inventory.scan(cat, project, {}, roots=roots, verify=verify, tick=tick, projections=projections)
    assets = inv["assets"]
    old_paths = {a["path"]: aid for aid, a in prior.items()}
    changed = [aid for aid, a in assets.items() if old_paths.get(a["path"], aid) != aid or
               (aid in prior and prior[aid].get("proxy", {}).get("sha256") != a.get("proxy", {}).get("sha256"))]
    summary = inv["summary"]
    changed_paths = {assets[x]["path"] for x in changed}
    summary.update(added=len(set(assets)-set(prior)-set(changed)), changed=len(changed),
                   removed=sum(k not in assets and a["path"] not in changed_paths
                               for k, a in prior.items()),
                   relinked=sum(k in prior and prior[k]["path"] != a["path"] for k, a in assets.items()))
    previous = {aid: (key, done) for aid, key, done in cat.db.execute(
        "SELECT asset,cache_key,completed FROM library_items WHERE project=?", (project,))}
    cat.db.execute("BEGIN IMMEDIATE")
    try:
        cat.put("source", project, str(roots[0]))
        cat.put("roots", project, list(map(str, roots)))
        cat.put("manifest", project, inv)
        cat.db.execute("DELETE FROM library_items WHERE project=?", (project,))
        ready = 0
        for aid, asset in assets.items():
            key = saved_key(cat, asset, vision)
            expected = len(scout.midpoints(*asset["range"]))
            complete = bool(cat.get("analysis", key))
            ready += int(complete)
            prev_key, prev_done = previous.get(aid, (None, 0))
            done = expected if complete else prev_done if key == prev_key else 0
            cat.db.execute("INSERT INTO library_items VALUES(?,?,?,?,?,?,NULL)",
                           (project, aid, key, "ready" if complete else "pending", expected, done))
        cat.db.commit()
    except BaseException:
        cat.db.rollback()
        raise
    publish(cat.cfg.analysis_dir(project)/"manifest.json", summary)
    found = moments.update(cat, project, tick=tick)
    return {k: v for k, v in summary.items() if k not in ("coverage", "kinds")} | dict(
        project=project, roots=len(roots), ready=ready, pending=len(assets)-ready,
        unresolved_count=len(summary["unresolved"]), moments=found) | inventory.import_questions(assets, prior)


def projects(cat):
    result = []
    for project, in cat.db.execute("SELECT id FROM records WHERE category='source' ORDER BY id"):
        roots = cat.get("roots", project)
        inv = cat.get("manifest", project, {})
        result.append(dict(project=project, mode="library" if roots else "pilot", roots=len(roots or [1]),
                           recordings=len(inv.get("assets", {}))))
    return dict(projects=result)


def rows_for(cat, project):
    return cat.db.execute("SELECT asset,cache_key,state,expected,completed,issue FROM library_items "
                          "WHERE project=? ORDER BY asset", (project,)).fetchall()


def catalogue(cat, project, inv, vision):
    videos = []
    for aid, key, state, _, completed, issue in rows_for(cat, project):
        a = inv["assets"][aid]
        result = cat.get("analysis", key, {})
        videos.append(dict(asset_id=aid, kind=a["kind"], range_ms=a["range"], state=state,
                           coarse=completed, refined=result.get("refined", 0), issue=issue))
    edits = [key.split("/", 1)[1] for key, in cat.db.execute(
        "SELECT id FROM records WHERE category='selection' ORDER BY id") if key.startswith(project+"/")]
    return dict(project=project, backend=vision.backend, model=vision.model_id, videos=videos, edits=edits,
                observation_count=sum(v["coarse"] + v["refined"] for v in videos))


def summaries(cat, project, asset=None, query="", limit=20):
    from . import tracking
    require(cat.get("roots", project), "This project has no library index.")
    require(1 <= limit <= 100, "Choose a limit from 1 to 100.")
    items = []
    assets = cat.get("manifest", project)["assets"]
    for aid, key, state, _, _, _ in rows_for(cat, project):
        if asset and asset != aid:
            continue
        if state != "ready":
            continue
        result = cat.get("analysis", key)
        summary = result["summary"]
        track = tracking.saved(cat, assets[aid], project)
        if track:
            summary["camera"] = tracking.summary(track)
            for hit in summary["highlights"]:
                hit["camera"] = tracking.describe(track, hit["peak_ms"])
        text = encode(summary).casefold().replace("_", " ")
        if all(word in text for word in query.casefold().replace("_", " ").split()):
            items.append(dict(asset_id=aid, **summary))
        if len(items) == limit:
            break
    return dict(project=project, items=items)


def select(cat, project, edit, brief, refine):
    require(not refine, "Library analysis already refines the peaks. Resume the queue for missing work.")
    require(brief["sections"] and all(s["seconds"] > 0 for s in brief["sections"])
            and sum(s["seconds"] for s in brief["sections"]) == brief["target_s"]
            and brief["aspect"] in ("16:9", "9:16"), "Invalid brief.")
    inv = cat.get("manifest", project)
    vision = scout.engine(cat)
    profile = load(cat.cfg.profiles/(identifier(brief["profile"])+".json"))
    events, total, used = [], 0, 0
    for aid, key, state, _, _, _ in rows_for(cat, project):
        if state != "ready":
            continue
        require(key == saved_key(cat, inv["assets"][aid], vision), "Analysis settings changed. Resume the library.")
        result = cat.get("analysis", key)
        total += len(result["samples"])
        used += 1
        events.extend(scout.rank(cat, inv, result["samples"], profile,
                                 contexts={aid: result["summary"]}, project=project))
    require(used, "No completed recording.", "Run analyze --library first.")
    items = scout.diverse(events)
    from . import tracking
    tracks = tracking.attach(cat, project, inv, items)
    stats = dict(edit_id=edit, candidate_count=len(items), observation_count=total,
                 recordings=used, pending_recordings=len(inv["assets"])-used, vision_calls=0,
                 missing_coarse=sum(max(0, n-d) for _, _, _, n, d, _ in rows_for(cat, project)), failed_count=0)
    cat.put("selection", project+"/"+edit, dict(items=items, brief=brief, manifest=inv["id"], camera_tracks=tracks,
            backend=vision.backend, model=vision.model_id, stats=stats))
    return stats


def pause(cat, project):
    require(cat.get("roots", project), "This project has no library index.")
    cat.put("pause", project, True)
    return dict(project=project, pause_requested=True, resume="analyze --library")


def status(cat, project):
    require(cat.get("roots", project), "This project has no library index.")
    job = cat.get("library_job", project, {})
    if job.get("state") == "running":
        lock = sqlite3.connect(cat.cfg.database_dir/"worker.sqlite", timeout=0)
        try:
            lock.execute("BEGIN EXCLUSIVE")
            job["state"] = "interrupted"
        except sqlite3.OperationalError:
            pass
        finally:
            lock.close()
        job["heartbeat"] = cat.get("heartbeat", job["id"], job["started"])
    rows = rows_for(cat, project)
    ready = sum(s == "ready" for _, _, s, *_ in rows)
    failed = [dict(asset_id=a, issue=issue) for a, _, state, _, _, issue in rows if state == "failed"]
    expected = sum(n for _, _, _, n, _, _ in rows)
    done = sum(d for _, _, _, _, d, _ in rows)
    remaining = len(rows)-ready
    # Estimate only the pending work. Cached passes and retries change throughput.
    average = cat.get("library_speed", project)
    eta = None
    if average:
        elapsed = (time.time()-job["recording_started"] if job.get("state") == "running"
                   and "recording_started" in job else 0)
        eta = round(sum(max(0, average*n - (elapsed if a == job.get("asset_id") else 0))
                        for a, _, s, n, _, _ in rows if s != "ready"))
    return dict(project=project, total=len(rows), ready=ready, remaining=remaining, failed=failed,
                coarse_expected=expected, coarse_completed=done, pause_requested=cat.get("pause", project, False),
                estimated_remaining_s=max(1, eta) if remaining and eta is not None else None if remaining else 0,
                job=job,
                usage=cat.get("library_usage", project, {}))


class Paused(Exception):
    pass


class Queue:
    def __init__(self, cat, project):
        self.cat, self.project = cat, project
        self.job = dict(id=uuid.uuid4().hex, pid=os.getpid(), started=time.time(), state="running",
                        stage="index", calls=0, input_tokens=0, cached_input_tokens=0, output_tokens=0,
                        completed=0, images=0, cache_hits=0)
        self.finished = threading.Event()

    def update(self, **values):
        self.job.update(values)
        self.cat.put("library_job", self.project, self.job)

    def heartbeat(self):
        db = sqlite3.connect(self.cat.cfg.database_dir/"scout.sqlite", isolation_level=None)
        try:
            while not self.finished.wait(5):
                db.execute("INSERT OR REPLACE INTO records VALUES('heartbeat',?,?)",
                           (self.job["id"], encode(time.time())))
        finally:
            db.close()

    def stopped(self):
        return self.cat.get("pause", self.project, False)

    def check(self):
        if self.stopped():
            raise Paused

    def usage(self, batch):
        totals = self.cat.get("library_usage", self.project, {})
        for name, value in dict(calls=1, images=batch["count"], input_tokens=batch["input_tokens"],
                                cached_input_tokens=batch["cached_input_tokens"],
                                output_tokens=batch["output_tokens"]).items():
            self.job[name] += value
            totals[name] = totals.get(name, 0)+value
        self.cat.put("library_usage", self.project, totals)
        if self.job["stage"] == "coarse":
            self.cat.db.execute("UPDATE library_items SET completed=MIN(expected,completed+?) "
                                "WHERE project=? AND asset=?", (batch["count"], self.project, self.job["asset_id"]))
        self.update()

    def state(self, aid, state, done=None, issue=None):
        self.cat.db.execute("UPDATE library_items SET state=?,completed=COALESCE(?,completed),issue=? "
                            "WHERE project=? AND asset=?", (state, done, issue, self.project, aid))

    def record(self, asset, key):
        from . import tracking
        cat, project = self.cat, self.project
        aid = asset["asset_id"]
        cat.check_media(project, [asset])
        self.state(aid, "running")
        previous = cat.get("analysis", key)
        if previous and providers.service(cat.cfg):
            self.update(asset_id=aid, stage="framing", recording_started=time.time())
            tracking.ensure(cat, project, asset, usage=self.usage, check=self.check)
            self.state(aid, "ready", len(scout.midpoints(*asset["range"])))
            return
        self.update(asset_id=aid, stage="coarse", recording_started=time.time())
        inv = dict(id=key, assets={aid: asset})
        vision, *others = providers.engines(cat) if providers.service(cat.cfg) else [scout.engine(cat)]
        vision.progress = self.usage
        coarse = scout.analyze(cat, project, inv, vision, stopped=self.stopped, alternatives=others)
        self.job["cache_hits"] += coarse["cache_hits"]
        samples = cat.get("samples", scout.sample_index_key(project, inv, vision), {})
        self.state(aid, "running", coarse["sample_count"]-coarse["failed_count"]
                   if not self.stopped() else len(samples))
        self.check()
        require(not coarse["failed_count"], "Coarse extraction failed.", code="SAMPLE_FAILED")
        rows = [cat.get("observations", k) for k in samples]
        track = None
        if vision.backend in providers.SERVICES:
            self.update(stage="framing")
            tracking.ensure(cat, project, asset, usage=self.usage, check=self.check)
            self.check()
            track = tracking.saved(cat, asset, project)
            for row in rows:
                row["camera"] = tracking.hint(track, row["t"])
        self.update(stage="summary")
        story_keys = [key, *(cache_key(asset, other) for other in others)]
        summary = next((s for k in story_keys if (s := cat.get("recording_story", k))), None)
        if not summary:
            summary, usage = story.summarise(vision, rows)
            cat.put("recording_story", key, summary)
            if usage:
                self.usage(usage)
        self.check()
        spans = story.windows(asset, rows, summary)
        refined = {}
        if spans:
            self.update(stage="refine")
            detail = scout.engine(cat)
            context = story.context(summary)
            # A different story or camera hint changes the request, even at the same timestamp.
            hints = [r["camera"] for r in rows] if track else None
            for engine in (detail, *others):
                engine.key = digest(engine.key, context, hints) if track else digest(engine.key, context)
            detail.context = context
            if track:
                detail.camera_hint = lambda t: tracking.hint(track, t)
            detail.progress = self.usage
            result = scout.analyze(cat, project, inv, detail, {aid: spans}, stopped=self.stopped, alternatives=others)
            self.job["cache_hits"] += result["cache_hits"]
            self.check()
            require(not result["failed_count"], "Detail extraction failed.", code="SAMPLE_FAILED")
            refined = cat.get("samples", scout.sample_index_key(project, inv, detail), {})
            rows.extend(cat.get("observations", k) for k in refined)
        summary["highlights"] = story.highlights(summary, rows, spans)
        summary["refinement_windows_ms"] = spans
        cat.check_media(project, [asset])
        cat.put("analysis", key, dict(summary=summary, samples=list(samples)+list(refined),
                                      refined=len(refined), model=vision.model_id))
        self.state(aid, "ready", coarse["sample_count"])

    def run(self, limit=None):
        cat, project = self.cat, self.project
        require(cat.get("roots", project), "Use index --source to create a library first.")
        require(limit is None or limit > 0, "The recording limit must be positive.")
        cat.put("pause", project, False)
        self.update()
        beat = threading.Thread(target=self.heartbeat, daemon=True)
        beat.start()
        try:
            snapshot = index(cat, project, tick=self.check)
            self.update(scan={k: v for k, v in snapshot.items() if k != "unresolved"})
            assets = cat.get("manifest", project)["assets"]
            from . import tracking
            if providers.service(cat.cfg):
                for aid, _, state, *_ in rows_for(cat, project):
                    if state == "ready" and not tracking.current(cat, assets[aid], project):
                        self.state(aid, "pending")
            queue = [r for r in rows_for(cat, project) if r[2] != "ready"]
            errors = bool(snapshot["unresolved_count"])
            for aid, key, _, expected, _, _ in queue[:limit]:
                self.check()
                start = time.monotonic()
                try:
                    self.record(assets[aid], key)
                except ScoutError as exc:
                    self.state(aid, "failed", issue=exc.code)
                    cat.error(aid, exc.code, str(exc))
                    if exc.code.startswith(("CODEX", "CLAUDE", "VISION")) or exc.code in (
                            "MODEL_OFFLINE", "INVALID_SUMMARY"):
                        raise
                    errors = True
                    continue
                elapsed = time.monotonic()-start
                rate = elapsed / max(1, expected)
                old = cat.get("library_speed", project, rate)
                cat.put("library_speed", project, .6*old + .4*rate)
                self.update(completed=self.job["completed"]+1)
            state = "partial" if errors else "paused" if limit and len(queue) > limit else "complete"
        except Paused:
            state = "paused"
        except BaseException as exc:
            self.update(state="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        ended=time.time(), issue=getattr(exc, "code", type(exc).__name__))
            raise
        finally:
            self.finished.set()
            beat.join()
        if state == "paused":
            cat.db.execute("UPDATE library_items SET state='pending' WHERE project=? AND state='running'", (project,))
        self.update(state=state, ended=time.time(), stage="idle")
        return status(cat, project)
