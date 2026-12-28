"""SisuCutAI command line for Windows."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

from . import providers
from .core import Catalog, Config, ScoutError, encode, identifier, load, require, run


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ScoutError("INVALID_ARGUMENT", message, "Run sisucutai --help for command syntax.")

    def print_help(self, file=None):
        if "--json" in sys.argv:
            print(encode(dict(ok=True, data=dict(help=self.format_help()))), file=file)
        else:
            super().print_help(file)


def parser():
    p = Parser(description="SisuCutAI | Search video libraries, reframe shots and edit films")
    p.add_argument("--config", type=Path, help="Local TOML settings file")
    p.add_argument("--json", action="store_true", help="Write one UTF-8 JSON object")
    subs = p.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("doctor", "Check executable versions, storage, configured vision backend and GPU"),
        ("projects", "List registered libraries and pilots"),
        ("index", "Discover full recordings recursively and queue missing analysis"),
        ("status", "Report progress, time estimate and recorded model usage"),
        ("pause", "Stop scheduling batches and keep completed observations"),
        ("summary", "Search cached recording summaries, people, settings and highlights"),
        ("recap", "List timecoded trip observations from the adaptive library pass"),
        ("audio", "Analyse sound and speech locally. Resume missing windows only"),
        ("feedback", "List or record project preferences by viewing time, shot, source range or tag"),
        ("moments", "List jumps, impacts, strong forces, shouts and laughter found locally on import"),
        ("music", "Find the tempo, bars and sections of a local music file"),
        ("vision", "Show or choose the service that looks at reduced images: Codex or Claude"),
        ("published", "List or mark published edits so that later cuts can report reused footage"),
        ("transcript", "Search saved speech and sound events on the source clock"),
        ("film", "Prepare, review or render an explicitly named trip revision"),
        ("init", "Register a read-only sample folder"),
        ("scan", "Inventory up to three recordings"),
        ("catalog", "List stored observations per recording and edits for the active backend"),
        ("analyze", "Resume missing observations using the configured vision backend"),
        ("framing", "Analyse placement, activity and framing for X4 or ordinary recordings"),
        ("select", "Rank events for a pilot brief"),
        ("candidates", "List shortlisted events"),
        ("review", "Build an offline review with contact sheets"),
        ("plan", "Create or import a new camera plan revision"),
        ("preview", "Inspect camera moves and flat framing"),
        ("draft", "Render one revision with natural sound"),
        ("qa", "Decode and measure the rendered draft"),
    ]:
        sub = subs.add_parser(name, help=help_text, description=help_text)
        if name not in ("doctor", "projects"):
            sub.add_argument("--project", required=True, type=identifier)
        if name in ("select", "candidates", "review", "plan", "preview", "draft", "qa"):
            sub.add_argument("--edit", required=True, type=identifier)
        if name in ("index", "scan"):
            sub.add_argument("--projection", action="append", default=[], metavar="ASSET_ID=MODE",
                             help="Set an untagged 2:1 MP4 to equirect (360°) or flat. Use auto to reset. "
                                  "Repeat for multiple recordings.")
        if name == "index":
            sub.add_argument("--source", type=Path, action="append", help="Add a library root. Repeat for more roots.")
            sub.add_argument("--replace-roots", action="store_true", help="Relink the library to the supplied roots")
            sub.add_argument("--verify", action="store_true", help="Recompute full file hashes and stream metadata")
        if name == "film":
            sub.add_argument("--edit", required=True, type=identifier)
            sub.add_argument("--script", required=True, type=Path)
            sub.add_argument("--revision", type=int, required=True)
            sub.add_argument("--stage", choices=["preview", "render", "qa", "subtitles"], required=True)
        if name == "feedback":
            from .feedback import ACTIONS
            sub.add_argument("--action", choices=ACTIONS, help="Omit to list active decisions")
            for key in ("asset", "edit", "shot"):
                sub.add_argument("--"+key, type=identifier)
            for key in ("revision", "start-ms", "end-ms"):
                sub.add_argument("--"+key, type=int)
            sub.add_argument("--at", metavar="TIME", help="Viewing time in the edit, such as 0:32 or 1:10-1:14. "
                             "Omit --action to only see which shot it is")
            sub.add_argument("--tag")
            sub.add_argument("--note", default="")
            sub.add_argument("--history", action="store_true")
        if name == "moments":
            from .moments import KINDS
            sub.add_argument("--kind", choices=KINDS, action="append", default=[], help="Repeat for several kinds")
            sub.add_argument("--asset", type=identifier)
            sub.add_argument("--limit", type=int, default=20)
            sub.add_argument("--update", action="store_true",
                             help="Compute missing results for footage imported with an earlier version")
        if name == "music":
            sub.add_argument("--track", required=True, help="File inside the data root, such as music/score.wav")
            sub.add_argument("--bpm", type=float, help="Known tempo, for example to choose half or double time")
            sub.add_argument("--beats-per-bar", type=int, default=4)
            sub.add_argument("--first-downbeat", type=float, help="Known time of a first beat of a bar in seconds")
        if name == "vision":
            sub.add_argument("--use", choices=["codex", "claude", "ask"],
                             help="Save the editor's answer for this project. Use ask to clear it")
        if name == "published":
            sub.add_argument("--edit", type=identifier, help="Omit to list published edits")
            sub.add_argument("--revision", type=int)
            sub.add_argument("--name", help="Public title. Default is the name in the film script")
            sub.add_argument("--date", help="Publication date for your own records")
            sub.add_argument("--note", default="")
            sub.add_argument("--remove", action="store_true", help="Remove the mark from this revision")
        if name in ("audio", "transcript"):
            sub.add_argument("--asset", type=identifier)
            sub.add_argument("--limit", type=int, help="Recording limit for audio or result limit for transcript")
        if name == "audio":
            sub.add_argument("--language", help="Whisper language code, e.g. fi. Default is automatic")
            sub.add_argument("--mode", choices=["levels", "events", "full"], default="full")
        if name == "transcript":
            sub.add_argument("--query", default="")
        if name == "summary":
            sub.add_argument("--asset", type=identifier)
            sub.add_argument("--query", default="", help="Match all terms in stored English observations")
            sub.add_argument("--limit", type=int, default=20)
        if name == "recap":
            sub.add_argument("--refresh-sweeps", action="store_true",
                             help="Update camera sweep candidates from cached X4 snow images and refresh the gallery")
            sub.add_argument("--query", help="Rank stored moments by activity, camera or visual evidence")
            sub.add_argument("--limit", type=int, default=20)
        if name == "framing":
            from .viewpoint import MOUNTS
            sub.add_argument("--asset", type=identifier, help="Restrict camera analysis to one recording")
            sub.add_argument("--mount", choices=["auto", *MOUNTS],
                             help="Set a project override for --asset. Use auto to restore inference.")
        if name == "status":
            sub.add_argument("--quota", action="store_true", help="Also read shared Codex account usage windows")
        if name == "init":
            sub.add_argument("--source", type=Path, required=True)
        if name == "scan":
            sub.add_argument("--options", type=Path, help="JSON ranges and kind overrides by relative filename")
        if name == "catalog":
            sub.add_argument("--backup", action="store_true", help="Snapshot the entire local SQLite catalogue")
        if name == "analyze":
            sub.add_argument("--recap", action="store_true", help="Use adaptive trip analysis on the current index")
            sub.add_argument("--sampling", choices=["general","legacy"], help=(
                "General uses up to five context samples for new full recordings by default. "
                "Medium effort checks action and framing together in one thread per recording. "
                "High reviews difficult events. Legacy resumes the original ski pass."))
            sub.add_argument("--asset", type=identifier, help="Restrict general adaptive analysis to one recording")
            sub.add_argument("--start-ms", type=int, help="Targeted range start on source clock")
            sub.add_argument("--end-ms", type=int, help="Exclusive range end, up to 30 seconds from start")
            mode = sub.add_mutually_exclusive_group(required=True)
            mode.add_argument("--pilot", action="store_true")
            mode.add_argument("--library", action="store_true", help="Rescan and resume queued recordings")
            sub.add_argument("--limit", type=int, help="Process at most this many library recordings")
        if name == "select":
            sub.add_argument("--brief", type=Path, required=True)
            sub.add_argument("--refine", action="store_true")
        if name == "candidates":
            sub.add_argument("--limit", type=int, default=20)
        if name == "plan":
            sub.add_argument("--import", type=Path, dest="proposal", help="Revised JSON plan")
        if name in ("preview", "draft", "qa"):
            sub.add_argument("--revision", type=int, required=True)
        if name == "qa":
            sub.add_argument("--local-review", action="store_true",
                             help="Describe decoded draft frames with the local Ollama model")
    return p


def doctor(cfg):
    from .audio import status as audio_status
    from .vision import model, usage
    versions = {}
    max_error = None
    for name in cfg.tools:
        try:
            flag = "--version" if name.startswith("reframe360") else "-version"
            versions[name] = run([cfg.tool(name), flag], 10).decode(errors="replace").splitlines()[0]
            if name == "reframe360":
                for cmd in ("list-clips", "inspect-sphere", "preview-reframe", "reframe-clip"):
                    run([cfg.tool(name), cmd, "--help"], 10)
            if name == "reframe360_max":
                for action in (("recording", "inspect"), ("shot", "preview"), ("clip", "export")):
                    help_text = run([cfg.tool(name), *action, "--help"], 10)
                    if cfg.max_nvidia and action[0] != "recording":
                        require(b"--encoder" in help_text and b"nvenc" in help_text,
                                "Missing MAX NVENC option.")
                        if action[0] == "clip":
                            require(b"--decoder" in help_text and b"nvdec" in help_text,
                                    "Missing MAX NVDEC option.")
                if cfg.max_nvidia:
                    ffmpeg = cfg.max_video_tool("ffmpeg")
                    cfg.max_video_tool("ffprobe")
                    # An encoder listed by FFmpeg can still require a newer driver.
                    max_error = ("MAX NVENC startup failed. Check the FFmpeg build, NVIDIA GPU and driver "
                                 "or set render.max_backend to software.")
                    run([ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180",
                         "-frames:v", 1, "-c:v", "h264_nvenc", "-preset", "p6", "-f", "null", "-"], 15)
                    max_error = None
                require(b"GoPro MAX" in run([cfg.tool(name), "shot", "init", "--help"], 10),
                        "Select a reframe360 build with GoPro MAX support.")
            if name == "reframe360_video":
                help_text = run([cfg.tool(name), "clip", "export", "--help"], 10)
                require(b"nvenc" in help_text and b"nvdec" in help_text, "Missing NVIDIA video options.")
        except (ScoutError, IndexError):
            versions[name] = None
    disk = next(p for p in (cfg.root, *cfg.root.parents) if p.exists())
    free = round(shutil.disk_usage(disk).free / 2**30, 2)
    flat = bool(versions["ffmpeg"] and versions["ffprobe"])
    backend, services = cfg.vision["backend"], {}
    if providers.service(cfg):
        found = providers.ready()
        services = dict(vision_services=providers.describe(cfg, found))
        usable = [s.model for k, s in providers.SERVICES.items() if k in found and backend in (k, "auto")]
        model_id = ", ".join(usable) or None
        name = model_id if backend == "auto" else providers.SERVICES[backend].model
    else:
        name, model_id = cfg.vision["model"], model(cfg)
    return dict(config=str(cfg.path), data_root=str(cfg.root), database_dir=str(cfg.database_dir),
                tools=cfg.tools, versions=versions, audio=audio_status(cfg),
                gopro_max_available=flat and bool(versions.get("reframe360_max")),
                max_backend="nvidia" if cfg.max_nvidia else "software", max_encoder_error=max_error,
                flat_available=flat, x4_available=flat and bool(versions["reframe360"]) and
                (not cfg.nvidia or bool(versions["reframe360_video"])),
                free_gib=free, space_ok=free >= cfg.settings["resources"]["min_free_gib"],
                backend=backend, model=name, model_digest=model_id, **services,
                workers=cfg.vision["workers"], allow_codex_images=cfg.settings["privacy"]["allow_codex_images"],
                model_available=bool(model_id), resources=usage(cfg, bool(model_id)),
                encoder=cfg.encode_args()[1], decoder="nvdec" if cfg.nvidia else "software")


def dispatch(cat, args):
    from . import inventory, library, scout
    cmd, p, e = args.command, getattr(args, "project", None), getattr(args, "edit", None)
    if cmd == "projects":
        return library.projects(cat)
    if cmd == "index":
        auto = providers.resolve(cat, p)
        result = library.index(cat, p, args.source, args.replace_roots, args.verify, projections=args.projection)
        return result | (providers.import_note(cat, p) if auto else {})
    if cmd == "init":
        require(not cat.get("roots", p), "Choose a separate ID for the pilot.")
        return inventory.register(cat, p, args.source)
    cat.source(p)
    if cmd == "vision":
        return providers.command(cat, p, args.use)
    pilot_refine = cmd == "select" and args.refine and not cat.get("roots", p)
    auto = providers.resolve(cat, p, work=cmd in ("analyze", "framing") or pilot_refine)
    if cmd == "feedback":
        from . import feedback
        return feedback.command(cat, args)
    if cmd == "moments":
        from . import moments
        done = dict(update=moments.update(cat, p, args.asset)) if args.update else {}
        return done | moments.search(cat, p, args.kind, args.asset, args.limit)
    if cmd == "music":
        from . import music
        grid = music.analyze(cat, args.track, args.bpm, args.beats_per_bar, args.first_downbeat)
        return {k: v for k, v in grid.items() if k != "beats"}
    if cmd == "published":
        from . import published
        return published.command(cat, args)
    if cmd in ("audio", "transcript"):
        from . import audio
        if cmd == "transcript":
            return audio.search(cat, p, args.asset, args.query, 20 if args.limit is None else args.limit)
        return audio.analyze(cat, p, args.asset, args.mode, args.language, args.limit)
    if cmd == "recap":
        from .recap import report, search
        if args.refresh_sweeps:
            from .adaptive import _report
            with cat.job(p, "refresh-sweeps"):
                data, _ = _report(cat, p, refresh_sweeps=True)
        else:
            data = report(cat, p)
        if args.query is None:
            return data
        from . import moments
        from .feedback import active
        found = search(data, args.query, args.limit, active(cat,p))
        if kinds := moments.requested(args.query):
            found["moments"] = moments.search(cat, p, kinds, limit=args.limit)["items"]
        return found
    if cmd == "film":
        from . import film
        if args.stage == "subtitles":
            from . import audio
            folder = cat.edit_dir(p,e)/f"v{args.revision:03d}"
            data = load(folder/"plan.json")
            inv = cat.get("manifest", p)
            require(data["script"] == load(args.script) and data["script"]["manifest"] == inv["id"],
                    "Choose a matching plan and script.")
            cues = data["speech"] if "speech" in data else audio.timeline(cat, inv, data["shots"])
            return audio.subtitles(folder, cues)
        folder, data = film.plan(cat, p, load(args.script), e, args.revision)
        if args.stage == "preview":
            return film.preview(cat, data, folder)
        from . import finish
        if args.stage == "render":
            return finish.render(cat, data, folder)
        return finish.qa(cat, data, folder)
    if cmd == "status":
        result = library.status(cat, p)
        if progress := cat.get("recap_progress", p):
            from .recap import report, overview
            result["recap"] = dict(**overview(report(cat, p)), last_run=progress)
        if film_progress := cat.get("film_progress", p):
            result["film"] = film_progress
        if args.quota:
            from .luna import quota
            # Claude Code shows its usage windows only in its own /usage view.
            result["account_windows"] = quota() if cat.cfg.vision["backend"] == "codex" else None
        return result
    if cmd == "pause":
        return library.pause(cat, p)
    if cmd == "summary":
        return library.summaries(cat, p, args.asset, args.query, args.limit)
    if cmd == "scan":
        result = inventory.scan(cat, p, load(args.options) if args.options else None, projections=args.projection)
        return result | (providers.import_note(cat, p) if auto else {})
    if cmd == "catalog":
        data = scout.catalogue(cat, p)
        if cat.get("recap_progress", p):
            from .recap import report, overview
            data["recap"] = overview(report(cat, p))
        if args.backup:
            data["backup_path"] = str(cat.backup())
        return data
    if cmd == "framing":
        from . import tracking
        return tracking.analyze(cat, p, args.asset, args.mount)
    if cmd == "analyze":
        specific = args.asset or args.start_ms is not None or args.end_ms is not None
        require(args.recap or not (args.sampling or specific), "Use --library --recap for adaptive options.")
        if args.recap:
            from .recap import recap
            from . import adaptive
            require(args.library, "Use --library --recap with an indexed library.")
            require(not (specific and args.sampling == "legacy"), "Use general sampling for targeted work.")
            default = cat.get("adaptive_strategy",p)
            if not default:
                default = "legacy" if cat.get("recap_progress",p) else "general"
            strategy = args.sampling or ("general" if specific else default)
            cat.put("adaptive_strategy",p,default if specific else strategy)
            if strategy == "general":
                return adaptive.analyze(cat,p,args.limit,args.asset,args.start_ms,args.end_ms)
            return recap(cat, p, args.limit)
        if args.library:
            return library.Queue(cat, p).run(args.limit)
        require(not cat.get("roots", p) and args.limit is None, "Use --library for a library queue or limit.")
        start = time.monotonic()
        result = scout.analyze(cat, p)
        if providers.service(cat.cfg) and not result["failed_count"]:
            from . import tracking
            result["framing"] = tracking.analyze(cat, p)
            result["vision_calls"] += result["framing"]["vision_calls"]
            for batch in result["framing"]["usage"]:
                result["resources"]["batches"].append(dict(stage="framing", **batch))
                for field in ("input_tokens", "cached_input_tokens", "output_tokens"):
                    result["resources"][field] += batch[field]
            result["elapsed_s"] = round(time.monotonic()-start, 3)
        return result
    if cmd == "select":
        return scout.select(cat, p, e, args.brief, args.refine)
    if cmd == "candidates":
        require(0 <= args.limit <= 20, "Choose a limit between 0 and 20.")
        return dict(items=scout.selection(cat, p, e)["items"][:args.limit])
    from . import evidence, plan
    if cmd == "review":
        return evidence.review(cat, p, e)
    if cmd == "plan":
        return plan.save(cat, p, e, args.proposal)
    saved, folder = plan.read(cat, p, e, args.revision)
    if cmd == "preview":
        return evidence.preview(cat, p, saved, folder)
    from . import assembly
    if cmd == "draft":
        return assembly.draft(cat, p, saved, folder)
    return assembly.qa(cat, saved, folder, args.local_review)


def execute(args):
    cfg = Config(args.config)
    if args.command == "doctor":
        return doctor(cfg)
    sources = []
    if args.command == "init":
        sources = [args.source]
    elif args.command == "index":
        sources = args.source or []
    for path in sources:
        source = path.resolve()
        require(source.is_dir() and cfg.allows_source(source),
                "Missing sample directory or overlap with the data directory.", "Use separate source and data roots.")
    cat = Catalog(cfg)
    try:
        if (args.command in ("catalog", "projects", "status", "pause", "summary", "recap", "transcript")
                or args.command == "feedback" and not args.action
                or args.command == "moments" and not args.update
                or args.command == "published" and not args.edit
                or args.command == "vision" and not args.use):
            return dispatch(cat, args)
        with cat.job(args.project, args.command) as result:
            result.update(dispatch(cat, args))
            return result
    finally:
        cat.db.close()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        args = parser().parse_args()
        reply = dict(ok=True, data=execute(args))
        status = 0
    except (Exception, KeyboardInterrupt) as exc:
        if isinstance(exc, KeyboardInterrupt):
            exc = ScoutError("CANCELLED", "Operation interrupted.", "Repeat to resume.", 130)
        elif isinstance(exc, (ValueError, KeyError, TypeError, IndexError, FileNotFoundError)):
            exc = ScoutError("INVALID_INPUT", "Malformed or missing input.", "Check settings, IDs and JSON files.")
        elif not isinstance(exc, ScoutError):
            exc = ScoutError("RUNTIME_ERROR", f"Operation failed ({type(exc).__name__}).",
                             "Check available space, tools and file permissions.", 1)
        status = exc.status
        reply = dict(ok=False, error=dict(code=exc.code, message=str(exc), hint=exc.hint))
    print(encode(reply) if "--json" in sys.argv else json.dumps(reply, indent=2, ensure_ascii=False))
    return status


if __name__ == "__main__":
    sys.exit(main())
