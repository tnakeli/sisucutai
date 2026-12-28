"""Local configuration, subprocess boundary and persistent catalogue."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import time
import tomllib
import uuid
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[2]
SPHERICAL_KINDS = ("x4", "equirect", "gopro_max")


class ScoutError(Exception):
    def __init__(self, code, message, hint="Check the inputs and retry.", status=2):
        super().__init__(message)
        self.code, self.hint, self.status = code, hint, status


def require(value, message, hint="Check the inputs and retry.", code="INVALID_INPUT"):
    if not value:
        raise ScoutError(code, message, hint)


def identifier(name):
    require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", name)
            and not re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", name),
            "Use a short identifier with letters, digits, underscores or hyphens.")
    return name


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def digest(*values):
    return hashlib.sha256(encode(values).encode()).hexdigest()


def publish(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(value if isinstance(value, str) else json.dumps(
        value, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def retain_review(path, report, checksum):
    """Keep editorial fields only for the same bytes. Archive unbound or old reports."""
    if not path.is_file():
        return
    old = load(path)
    previous = old.get("video_sha256") or old.get("draft_sha256") or old.get("delivery_sha256")
    if previous != checksum:
        archive = path.with_name("qa-history") / (digest(old) + ".json")
        if not archive.exists():
            publish(archive, old)
        return
    for key in ("visual_review", "human_approval", "notes", "delivery", "delivery_sha256",
                "listening", "reviewer", "approved_at", "pending", "editor_feedback"):
        if key in old:
            report[key] = old[key]


def run(args, timeout=300):
    try:
        p = subprocess.run(list(map(str, args)), shell=False, stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ScoutError("TOOL_UNAVAILABLE", f"{Path(args[0]).name} could not finish.",
                         "Check doctor, tool paths and available resources.", 1) from exc
    if p.returncode:
        # Keep arbitrary tool output and paths out of the CLI and the model session.
        raise ScoutError("TOOL_ERROR", f"{Path(args[0]).name} exited with {p.returncode}.",
                         "Verify stream layout, input readability and the installed build.", 1)
    return p.stdout


class Config:
    def __init__(self, path=None):
        example = ROOT / "settings.example.toml"
        self.path = Path(path or os.getenv("SISUCUTAI_CONFIG") or ROOT / "settings.local.toml").resolve()
        if self.path == ROOT / "settings.local.toml" and not self.path.exists():
            with self.path.open("xb") as f:
                f.write(example.read_bytes())
        require(self.path.is_file(), "Configuration file missing.", "Use --config PATH or run scripts/setup.ps1.")
        local = tomllib.loads(self.path.read_text(encoding="utf-8-sig"))
        if "config_file" in local:
            require(len(local) == 1 and isinstance(local["config_file"], str) and local["config_file"],
                    "A settings pointer must contain only a nonempty config_file path.")
            self.path = (self.path.parent / local["config_file"]).resolve()
            require(self.path.is_file(), "External configuration file missing.", "Check config_file.")
            local = tomllib.loads(self.path.read_text(encoding="utf-8-sig"))
            require("config_file" not in local, "Configuration pointers cannot be chained.")
        base = self.path.parent
        self.settings = tomllib.loads(example.read_text(encoding="utf-8-sig"))
        for k, v in local.items():
            if isinstance(v, dict):
                self.settings.setdefault(k, {}).update(v)
            else:
                self.settings[k] = v
        self.root = (base / self.settings["data_root"]).resolve()
        layout = self.settings.get("storage_layout", "classic")
        require(layout in ("classic", "split"), "Unknown storage_layout. Choose classic or split.")
        self.split = layout == "split"
        self.profiles = (base / self.settings["profiles_dir"]).resolve()
        self.vision = self.settings["vision"]
        require(self.vision["backend"] in ("mock", "ollama", "codex", "claude", "auto"), "Unsupported vision backend.")
        if self.vision["backend"] in ("codex", "claude", "auto"):
            require(self.vision["backend"] != "codex" or self.vision["model"] == "gpt-6-luna",
                    "The Codex backend uses gpt-6-luna.")
            require(type(self.vision["astra_context"]) is bool, "Use true or false for vision.astra_context.")
            require(type(self.vision["workers"]) is int and 1 <= self.vision["workers"] <= 4,
                    "Choose between one and four analysis workers.")
        configured = {k: (base / v).resolve() for k, v in self.settings["tools"].items() if v}
        self.tools = {}
        for name in ("ffmpeg", "ffprobe", "reframe360"):
            paths = [configured.get(name), *(p.with_name(name + ".exe") for k, p in configured.items()
                                             if k != "reframe360_max" or name != "reframe360")]
            found = next((p for p in paths if p and p.is_file()), None) or shutil.which(name)
            self.tools[name] = str(found) if found else None
        # MAX uses the shot/clip CLI. The legacy X4 adapter requires different commands.
        maximum = configured.get("reframe360_max")
        self.tools["reframe360_max"] = str(maximum) if maximum and maximum.is_file() else None
        render = self.settings["render"]
        require(render["backend"] in ("software", "nvidia"), "Unknown render backend.")
        require(render["max_backend"] in ("software", "nvidia"), "Unknown MAX render backend.")
        self.nvidia = render["backend"] == "nvidia"
        self.max_nvidia = render["max_backend"] == "nvidia"
        if self.nvidia:
            video = (base / render["reframe360_video"]).resolve()
            self.tools["reframe360_video"] = str(video) if video.is_file() else None

    @property
    def database_dir(self):
        return self.root / "database" if self.split else self.root

    def analysis_dir(self, project):
        folder = self.root / "projects" / identifier(project)
        return folder / "analysis" if self.split else folder

    def allows_source(self, source):
        """Check resolved paths. Split workspaces reserve sources exclusively for inputs."""
        if source.is_relative_to(self.root):
            inputs = self.root / "sources"
            return self.split and inputs.resolve() == inputs and source.is_relative_to(inputs)
        return not self.root.is_relative_to(source)

    def decode_args(self):
        return ["-hwaccel", "cuda"] if self.nvidia else []

    def encode_args(self, quality=16):
        if self.nvidia:
            return ["-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq",
                    "-rc", "vbr", "-cq", quality, "-b:v", 0]
        return ["-c:v", "libx264", "-preset", "veryfast", "-crf", quality]

    def max_inspect_id(self):
        """Original frame inspection never uses the optional video pipeline."""
        return digest("max-world-v1", fingerprint(Path(self.tool("reframe360_max"))))

    def max_video_tool(self, name):
        """Match the native MAX renderer's helper lookup independently of the film tools."""
        override = os.getenv(name.upper())
        sibling = Path(self.tool("reframe360_max")).with_name(name + ".exe")
        if override:
            path = override if Path(override).is_file() else shutil.which(override)
        else:
            path = sibling if sibling.is_file() else shutil.which(name)
        require(path, f"MAX video renderer requires {name}.",
                "Check the portable MAX build and its FFmpeg tools.", "TOOL_MISSING")
        return Path(path)

    def render_id(self, kind):
        """Invalidate only video renders when the GPU pipeline changes."""
        if kind == "gopro_max":
            build = self.max_inspect_id()
            if self.max_nvidia:
                return digest("max-nvenc-nvdec-v1", build, fingerprint(self.max_video_tool("ffmpeg")),
                              fingerprint(self.max_video_tool("ffprobe")))
            return build
        if not self.nvidia:
            return "software"
        ff = Path(self.tool("ffmpeg"))
        if kind == "x4":
            exe = Path(self.tool("reframe360_video"))
            ff = Path(os.getenv("FFMPEG") or exe.with_name("ffmpeg.exe"))
            return digest("nvdec-nvenc-stereo-v1", fingerprint(exe), fingerprint(ff))
        return digest(self.decode_args(), self.encode_args(), fingerprint(ff))

    def tool(self, name):
        if not self.tools[name]:
            raise ScoutError("TOOL_MISSING", f"{name} unavailable.", "Check settings.local.toml and doctor.", 1)
        return self.tools[name]

    def ff(self, *args, timeout=300):
        return run([self.tool("ffmpeg"), "-nostdin", "-v", "error", "-xerror", *args], timeout)

    def probe(self, path, *args):
        return json.loads(run([self.tool("ffprobe"), "-v", "error", "-of", "json",
                               *(args or ("-show_format", "-show_streams")), path]))


class Catalog:
    """Atomic document checkpoints. Observations and extractions are shared across edits."""
    def __init__(self, cfg):
        self.cfg = cfg
        other = cfg.root if cfg.split else cfg.root / "database"
        require(not (other / "scout.sqlite").exists(), "Found a catalogue in another layout.",
                "Check storage_layout before opening or migrating the catalogue.")
        cfg.database_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cfg.database_dir / "scout.sqlite", isolation_level=None)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS records (
                category TEXT, id TEXT, body TEXT NOT NULL, PRIMARY KEY(category,id)
            );
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, project TEXT, command TEXT, started REAL, elapsed REAL, result TEXT
            );
            CREATE TABLE IF NOT EXISTS errors (
                at REAL, sample TEXT, code TEXT, detail TEXT
            );
            CREATE TABLE IF NOT EXISTS library_items (
                project TEXT NOT NULL, asset TEXT NOT NULL, cache_key TEXT NOT NULL,
                state TEXT NOT NULL, expected INTEGER NOT NULL, completed INTEGER NOT NULL,
                issue TEXT, PRIMARY KEY(project,asset)
            );
            CREATE TABLE IF NOT EXISTS schema_versions (
                version INTEGER PRIMARY KEY, applied REAL NOT NULL
            );
            INSERT OR IGNORE INTO schema_versions VALUES(1, unixepoch());

            -- One row per local detector run on one recording. This is where each moment comes from.
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY,
                content TEXT NOT NULL,      -- SHA-256 of the recording, shared by every project
                detector TEXT NOT NULL,     -- motion or voices
                version TEXT NOT NULL,
                input TEXT NOT NULL,        -- the measured signal, such as the insta360 motion sensor
                model TEXT NOT NULL,        -- optional sound model and its file hash, otherwise empty
                settings TEXT NOT NULL,     -- thresholds as JSON
                start_ms INTEGER NOT NULL,  -- analysed part of the recording
                end_ms INTEGER NOT NULL,
                computed REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS detections_by_content ON detections(content, detector);
            CREATE TABLE IF NOT EXISTS moments (
                id INTEGER PRIMARY KEY,
                detection INTEGER NOT NULL REFERENCES detections(id),
                kind TEXT NOT NULL,
                start_ms INTEGER NOT NULL,  -- original video clock
                end_ms INTEGER NOT NULL,
                score REAL NOT NULL,        -- 1 is the detection threshold of this kind
                details TEXT NOT NULL       -- measurements of this kind as JSON
            );
            CREATE INDEX IF NOT EXISTS moments_by_detection ON moments(detection, start_ms);
            CREATE INDEX IF NOT EXISTS moments_by_kind ON moments(kind, score);
            INSERT OR IGNORE INTO schema_versions VALUES(2, unixepoch());
        """)

    def get(self, category, key, default=None):
        row = self.db.execute("SELECT body FROM records WHERE category=? AND id=?", (category, key)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, category, key, obj):
        self.db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?)", (category, key, encode(obj)))

    def error(self, sample, code, detail):
        self.db.execute("INSERT INTO errors VALUES (?,?,?,?)", (time.time(), sample, code, detail))

    def backup(self):
        """Snapshot the entire catalogue, including committed WAL pages."""
        folder = self.cfg.root / "backups"
        folder.mkdir(exist_ok=True)
        name = time.strftime("scout-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        path = folder / (name + ".sqlite")
        temp = path.with_suffix(".partial")
        dest = sqlite3.connect(temp)
        try:
            self.db.backup(dest)
            require(dest.execute("PRAGMA integrity_check").fetchall() == [("ok",)],
                    "Catalogue backup integrity check failed.")
        finally:
            dest.close()
        temp.replace(path)
        return path

    @contextmanager
    def job(self, project, name):
        # A separate database holds the process lock so each sample can commit independently.
        lock = sqlite3.connect(self.cfg.database_dir / "worker.sqlite", timeout=0)
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            lock.close()
            raise ScoutError("BUSY", "A job is already running.", "Retry after it finishes.", 1) from exc
        token, start, result = uuid.uuid4().hex, time.monotonic(), {}
        try:
            # With exclusive access, an unfinished row can only be from an earlier process.
            self.db.execute("UPDATE runs SET result=? WHERE result IS NULL",
                            (encode({"error": "INTERRUPTED"}),))
            self.db.execute("INSERT INTO runs VALUES (?,?,?,?,NULL,NULL)", (token, project, name, time.time()))
            yield result
        except BaseException as exc:
            result["error"] = getattr(exc, "code", type(exc).__name__)
            raise
        finally:
            self.db.execute("UPDATE runs SET elapsed=?,result=? WHERE id=?",
                            (time.monotonic() - start, encode(result), token))
            lock.close()

    def source(self, project):
        folder = self.get("source", project)
        require(folder, "Unknown project.", "Register it with init --project ID --source DIR.", "PROJECT_NOT_FOUND")
        return Path(folder)

    def edit_dir(self, project, edit):
        return self.cfg.root / "projects" / project / "edits" / edit

    def inventory(self, project):
        inv = self.get("manifest", project)
        require(inv, "No inventory.", "Run scan first.")
        self.check_media(project, inv["assets"].values())
        return inv

    def check_media(self, project, assets):
        roots = [Path(p) for p in self.get("roots", project, [str(self.source(project))])]
        for a in assets:
            for media in [a, a.get("proxy")]:
                if media:
                    p = Path(media["path"])
                    require(any(root.resolve() == root and p.resolve().is_relative_to(root) for root in roots) and p.is_file()
                            and fingerprint(p) == media["quick"], "Source changed or offline.", "Run scan again.")


def fingerprint(path):
    stat = path.stat()
    with path.open("rb") as f:
        start = f.read(65536)
        f.seek(max(0, stat.st_size - 65536))
        end = f.read()
    return [stat.st_size, stat.st_mtime_ns, hashlib.sha256(start + end).hexdigest()]
