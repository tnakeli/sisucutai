import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from PIL import Image

from sisucutai import camera, claude, inventory, library, luna, scout, story, viewpoint, vision
from sisucutai.core import Catalog, Config, ROOT, ScoutError, load


@pytest.fixture
def archive(tmp_path, monkeypatch):
    cfg = Config(ROOT/"settings.example.toml")
    cfg.vision.update(backend="mock", workers=2)
    cfg.root = tmp_path/"data"
    cat = Catalog(cfg)
    a = tmp_path/"one"/"nested"
    b = tmp_path/"two"
    a.mkdir(parents=True)
    b.mkdir()
    for i in range(5):
        ((a if i < 3 else b)/f"clip {i}.mp4").write_bytes(bytes([i]))

    def inspect(cfg, path):
        return dict(path=str(path), quick=inventory.fingerprint(path), duration_ms=130000,
                    start_s=0, frame_rate="25/1", nominal_rate="25/1", video_index=0, audio=None,
                    width=20, height=10, stereo=False,
                    layout=[[20, 10]], rotation=0, sar="1:1", spherical=False, creation_time=None,
                    colour=dict(color_transfer=None, color_primaries=None, color_space=None))

    monkeypatch.setattr(inventory, "inspect", inspect)
    monkeypatch.setattr(camera, "presentation", lambda cat, a:
                        [[t, t] for t in range(0, a["duration_ms"], 40)])
    monkeypatch.setattr(camera, "extract", lambda cfg, a, samples:
                        [Image.new("RGB", (20, 10), (t%255, 0, 0)) for t, _ in samples])
    monkeypatch.setattr(scout, "measures", lambda *args: [])
    def simulate_camera(images, kind, views):
        assert kind == "flat"
        row = dict(mount="table", placement="Small stand", mount_confidence=.8, situation="interaction",
                   activity="dining", setting="restaurant", intent="people", target="Diners",
                   target_confidence=.92, view="flat", x=.5, y=.5, evidence="People share a table.")
        return [row.copy() for _ in images], dict(count=len(images), input_tokens=42,
                                                  cached_input_tokens=5, output_tokens=7)
    monkeypatch.setattr(viewpoint, "request", simulate_camera)
    try:
        yield cat, a.parent, b
    finally:
        cat.db.close()


def test_lens_question_groups_new_verified_x4_originals(archive, monkeypatch, tmp_path):
    cat, _, folder = archive
    cat.cfg.tools["reframe360"] = "mock"
    monkeypatch.setattr(inventory, "align", lambda cfg, a: {"verified": True})
    assert "x4_lens_question" not in library.index(cat, "p", [folder])

    for i in range(3):
        (folder/f"VID_20260101_120000_00_00{i}.insv").write_bytes(f"original {i}".encode())
        if i < 2:
            (folder/f"LRV_20260101_120000_01_00{i}.lrv").write_bytes(f"proxy {i}".encode())
    result = library.index(cat, "p")
    assert result["unresolved_count"] == 1
    assert len(result["mp4_projection_question"]["asset_ids"]) == 2
    ids = result["x4_lens_question"]["asset_ids"]
    assert len(ids) == 2 and all(aid.startswith("x4-") for aid in ids)
    assert "lens guards" in result["x4_lens_question"]["question"]
    assert "x4_lens_question" not in cat.get("manifest", "p")["summary"]

    relocated = folder.rename(tmp_path/"moved")
    (relocated/"LRV_20260101_120000_01_000.lrv").write_bytes(b"new proxy")
    assert "x4_lens_question" not in library.index(cat, "p", [relocated], replace=True)
    (relocated/"LRV_20260101_120000_01_002.lrv").write_bytes(b"missing proxy")
    (relocated/"VID_20260101_120000_00_001.insv").write_bytes(b"replacement original")
    new = library.index(cat, "p")["x4_lens_question"]["asset_ids"]
    assert len(new) == 2 and set(new).isdisjoint(ids)
    assert "x4_lens_question" not in library.index(cat, "p", verify=True)


def test_stitched_spherical_mp4_indexes_without_x4_proxy(archive, monkeypatch):
    cat, root, _ = archive
    inspect = inventory.inspect

    def spherical(cfg, path):
        return dict(inspect(cfg, path), spherical=True, equirect=True)

    monkeypatch.setattr(inventory, "inspect", spherical)
    cat.cfg.tools["reframe360"] = None
    info = library.index(cat, "p", [root])
    assert info["asset_count"] == 3 and not info["unresolved"]
    assert "mp4_projection_question" not in info
    for asset in cat.inventory("p")["assets"].values():
        assert asset["kind"] == "equirect" and "proxy" not in asset
        assert set(camera.view_map(asset)) == {"v1", "v2", "v3", "v4"}


def test_projection_choices_follow_content_and_are_project_local(archive, tmp_path):
    cat, _, folder = archive
    shutil.copyfile(folder/"clip 4.mp4", folder/"duplicate.mp4")
    question = "mp4_projection_question"
    first = library.index(cat, "p", [folder])
    a, b = first[question]["asset_ids"]
    assert library.index(cat, "p")[question] == first[question]
    assert scout.catalogue(cat, "p")[question] == first[question]
    assert first[question]["recordings"][a] == dict(width=20, height=10, duration_ms=130000)
    original = cat.inventory("p")
    assert question not in original["summary"] and set(original["assets"]) == {a, b}
    old_keys = {row[0]: row[1] for row in library.rows_for(cat, "p")}
    answer = library.index(cat, "p", projections=[a+"=equirect", b+"=flat"])
    assert question not in answer and answer["duplicates"] == 1
    assert question not in scout.catalogue(cat, "p")
    confirmed = cat.inventory("p")
    new = a.replace("flat-", "equirect-")
    assert set(confirmed["assets"]) == {new, b}
    assert confirmed["assets"][new]["mapping"]["verified"]
    assert confirmed["id"] != original["id"]
    keys = {row[0]: row[1] for row in library.rows_for(cat, "p")}
    assert keys[new] != old_keys[a] and keys[b] == old_keys[b]
    assert library.index(cat, "other", [folder])[question] == first[question]
    moved = folder.rename(tmp_path/"moved")
    assert question not in library.index(cat, "p", [moved], replace=True, verify=True)
    assert set(cat.inventory("p")["assets"]) == {new, b}
    assert library.index(cat, "p", projections=[new+"=auto"])[question]["asset_ids"] == [a]
    assert question not in library.index(cat, "p", projections=[a+"=flat"])
    (moved/"clip 3.mp4").write_bytes(b"replacement")
    replacement = library.index(cat, "p")[question]["asset_ids"]
    assert len(replacement) == 1 and replacement[0] not in (a, b)


def test_invalid_projection_answer_keeps_previous_inventory(archive):
    cat, _, folder = archive
    info = library.index(cat, "p", [folder])
    a, b = info["mp4_projection_question"]["asset_ids"]
    before = cat.inventory("p")
    for answers in ([a+"=bad"], [a+"=equirect", a+"=flat"], ["unknown=flat"]):
        with pytest.raises(ScoutError):
            library.index(cat, "p", projections=answers)
    Path(before["assets"][a]["path"]).write_bytes(b"replacement")
    with pytest.raises(ScoutError, match="changed"):
        library.index(cat, "p", projections=[a+"=equirect", b+"=flat"])
    assert cat.get("manifest", "p") == before


def test_legacy_untagged_metadata_is_checked_for_stereo(archive, monkeypatch):
    cat, _, folder = archive
    inspect = inventory.inspect
    for path in folder.glob("*.mp4"):
        old = inspect(cat.cfg, path)
        del old["stereo"]
        cat.put("stream_v3", inventory.file_hash(path), old)
    monkeypatch.setattr(inventory, "inspect", lambda cfg, p: dict(inspect(cfg, p), stereo=True))
    result = library.index(cat, "p", [folder])
    assert "mp4_projection_question" not in result
    assert all(a["stereo"] for a in cat.inventory("p")["assets"].values())


@pytest.mark.parametrize("changes", [
    dict(stereo=True), dict(rotation=90), dict(width=16), dict(layout=[[20, 10], [20, 10]]),
    dict(spherical=True), dict(spherical=True, equirect=True),
])
def test_unsupported_or_tagged_mp4_cannot_be_forced(archive, monkeypatch, changes):
    cat, _, folder = archive
    inspect = inventory.inspect
    monkeypatch.setattr(inventory, "inspect", lambda cfg, p: dict(inspect(cfg, p), **changes))
    result = library.index(cat, "p", [folder])
    assert "mp4_projection_question" not in result
    for aid in cat.inventory("p")["assets"]:
        with pytest.raises(ScoutError, match="untagged"):
            library.index(cat, "p", projections=[aid+"=equirect"])


def test_incremental_roots_dedup_relink_and_offline(archive, tmp_path):
    cat, a, b = archive
    shutil.copyfile(b/"clip 4.mp4", b/"duplicate.mp4")
    info = library.index(cat, "p", [a, b])
    assert info["asset_count"] == 5 and info["covered_ms"] == 650000 and info["duplicates"] == 1
    assert library.index(cat, "p")["hashed_files"] == 0
    assert library.index(cat, "p", verify=True)["hashed_files"] == 6
    with pytest.raises(ScoutError):
        library.index(cat, "p", [a/"nested"])
    with pytest.raises(ScoutError):
        library.index(cat, "other", [cat.cfg.root])
    with pytest.raises(ScoutError):
        inventory.scan(cat, "p")
    clip = a/"nested/clip 0.mp4"
    clip.rename(a/"nested/renamed.mp4")
    assert library.index(cat, "p")["relinked"] == 1
    (a/"nested/clip 1.mp4").write_bytes(b"changed")
    info = library.index(cat, "p")
    assert info["changed"] == 1 and info["hashed_files"] == 1 and info["removed"] == 0
    relocated = tmp_path/"relocated"
    b.rename(relocated)
    with pytest.raises(ScoutError):
        library.index(cat, "p")
    assert library.status(cat, "p")["total"] == 5
    assert library.index(cat, "p", [a, relocated], replace=True)["relinked"] == 2
    assert library.projects(cat)["projects"][0]["roots"] == 2


def test_resumable_queue_shared_story_across_edits_and_projects(archive, monkeypatch):
    cat, a, b = archive
    library.index(cat, "p", [a, b])
    q = library.Queue(cat, "p").run(limit=1)
    assert q["ready"] == 1 and q["job"]["state"] == "paused"
    assert q["estimated_remaining_s"] is not None
    q = library.Queue(cat, "p").run()
    assert q["ready"] == 5 and q["job"]["completed"] == 4
    detail = library.summaries(cat, "p", query="synthetic highlight")
    assert len(detail["items"]) == 5
    assert all(r["highlights"][0]["samples"] > 1 for r in detail["items"])
    assert library.summaries(cat, "p", query="no-such-event")["items"] == []
    assert scout.catalogue(cat, "p")["observation_count"] > 325
    monkeypatch.setattr(camera, "extract", lambda *_: pytest.fail("No frame extraction on cache hit"))
    assert library.Queue(cat, "p").run()["job"]["completed"] == 0
    assert library.index(cat, "second", [b])["ready"] == 2
    b.rename(b.with_name("disconnected"))
    for edit, brief in [("long", "powder-150"), ("short", "powder-reel-45")]:
        r = scout.select(cat, "p", edit, ROOT/f"briefs/{brief}.json", False)
        assert r["vision_calls"] == 0 and 1 <= r["candidate_count"] <= 20
    assert scout.catalogue(cat, "p")["edits"] == ["long", "short"]


def test_pause_during_recording_and_resume(archive, monkeypatch):
    cat, a, b = archive
    library.index(cat, "p", [b])
    original = vision.Vision.observe
    def stop(self, *args):
        result = original(self, *args)
        if self.calls == 2:
            library.pause(cat, "p")
        return result
    with monkeypatch.context() as m:
        m.setattr(vision.Vision, "observe", stop)
        with cat.job("p", "analyze"):
            result = library.Queue(cat, "p").run()
        assert result["job"]["state"] == "paused" and result["coarse_completed"] == 2
    resumed = library.Queue(cat, "p").run()
    assert resumed["ready"] == 2 and resumed["job"]["cache_hits"] == 2


def test_summary_context_luna_and_usage(archive, monkeypatch):
    cat, a, b = archive
    cat.cfg.vision.update(backend="codex")
    cat.cfg.settings["privacy"]["allow_codex_images"] = True
    monkeypatch.setattr(luna, "available", lambda: True)
    costs = dict(input_tokens=42, cached_input_tokens=5, output_tokens=7)
    calls = []

    def invoke(prompt, schema, images=(), views=None):
        assert str(b) not in prompt and "clip 3.mp4" not in prompt
        if not images:
            data = json.loads(prompt.splitlines()[-1])
            assert data["observations"][1]["camera"]["activity"] == "dining"
            t = data["observations"][1]["time_ms"]
            return dict(synopsis="A test recording.", people=["red coat"], activities=["skiing"],
                        environment=["forest"], uncertainties=["uncertain board"],
                        events=[dict(time_ms=t, label="turn", evidence="A turn.")]), dict(count=0, **costs)
        calls.append("red coat" in prompt)
        return [vision.fixture(1000, views) for _ in images], dict(count=len(images), **costs)

    monkeypatch.setattr(luna, "invoke", invoke)
    library.index(cat, "p", [b])
    r = library.Queue(cat, "p").run(limit=1)
    assert any(calls) and not all(calls)
    assert r["usage"]["input_tokens"] == (len(calls)+1+6)*42 and r["usage"]["calls"] == len(calls)+1+6
    assert library.summaries(cat, "p", query="forest red coat")["items"]
    camera_info = library.summaries(cat, "p", query="restaurant dining")["items"][0]
    assert camera_info["highlights"][0]["camera"]["mode"] == "fit"


def test_summary_evidence_bounded_and_invalid_timestamp_rejected(monkeypatch):
    rows = [dict(t=i*2000, observation=vision.fixture(i*2000, ["flat"])) for i in range(500)]
    data = story.evidence(rows)
    assert data["total_samples"] == 500 and len(data["observations"]) == 96
    assert data["observations"][-1]["time_ms"] == 998000
    monkeypatch.setattr(luna, "invoke", lambda *_: (dict(events=[dict(time_ms=555)]), {}))
    with pytest.raises(ScoutError, match="missing or duplicate"):
        story.summarise(type("Engine", (), dict(backend="codex", check=lambda: None)), rows)


@pytest.mark.parametrize("stage, resume, hits", [
    ("coarse", "codex", 12), ("coarse", "claude", 12),
    ("framing", "claude", 65), ("refine", "claude", 65+12),
])
def test_service_failure_resumes_only_missing_batches(archive, monkeypatch, stage, resume, hits):
    cat, _, b = archive
    cat.cfg.vision.update(backend="codex", workers=1)
    cat.cfg.settings["privacy"]["allow_codex_images"] = True
    monkeypatch.setattr(luna, "available", lambda: True)
    library.index(cat, "p", [b])
    seen = []
    camera_request = viewpoint.request
    summaries = []

    def interrupt(part, images):
        if part == stage:
            seen.append(len(images))
        if part == stage and len(seen) == 2:
            raise ScoutError("CODEX_FAILED", "Limit reached.")

    def framing(images, kind, views, **kwargs):
        interrupt("framing", images)
        return camera_request(images, kind, views)

    def request(images, kind, views, context=None, **kwargs):
        interrupt("refine" if context else "coarse", images)
        return [vision.fixture(1000, views) for _ in images], dict(
            count=len(images), input_tokens=3, cached_input_tokens=0, output_tokens=2)

    def summarise(v, rows):
        summaries.append(v.backend)
        rows = sorted(rows, key=lambda row: row["t"])
        return dict(synopsis="Test.", people=[], environment=[], activities=[], uncertainties=[],
                    events=[dict(time_ms=rows[i]["t"], label="test", evidence="test") for i in (0, 10)]), {}

    monkeypatch.setattr(viewpoint, "request", framing)
    monkeypatch.setattr(luna, "request", request)
    monkeypatch.setattr(story, "summarise", summarise)
    with pytest.raises(ScoutError, match="Limit reached"):
        library.Queue(cat, "p").run()
    assert library.status(cat, "p")["job"]["state"] == "failed"
    assert seen == [12, 12]
    cat.cfg.vision.update(backend=resume)
    cat.cfg.settings["privacy"]["allow_claude_images"] = True
    monkeypatch.setattr(claude, "available", lambda: True)
    with cat.job("p", "analyze"):
        result = library.Queue(cat, "p").run(limit=1)
    assert result["job"]["cache_hits"] == hits and result["ready"] == 1
    assert result["usage"]["images"] == 65 + 24 + 68  # Six viewpoint batches with three context images.
    assert summaries == ["codex" if stage == "refine" else resume]
    key = next(r[1] for r in library.rows_for(cat, "p") if r[2] == "ready")
    samples = cat.get("analysis", key)["samples"]
    assert len(set(samples)) == 65+24
    assert sum(cat.get("observations", k)["backend"] == "codex" for k in samples) == (
        hits if resume == "claude" else len(samples))


def test_real_cli_synthetic_tree_and_offline_reuse(tmp_path):
    cfg = Config(ROOT/"settings.example.toml")
    media = tmp_path/"Camera clips ☃"
    sub = media/"day 2"
    sub.mkdir(parents=True)
    settings = tmp_path/"test.toml"
    settings.write_text(
        f"profiles_dir='{(ROOT/'profiles').as_posix()}'\n"
        + "[vision]\nbackend='mock'\n[tools]\n"
        + f"ffmpeg='{cfg.tool('ffmpeg')}'\nffprobe='{cfg.tool('ffprobe')}'\n", encoding="utf-8")
    for i in range(4):
        cfg.ff("-f", "lavfi", "-i", f"testsrc2=size=128x72:duration={3+i}:rate=12",
               "-c:v", "libx264", "-threads", "1", (sub if i else media)/f"clip {i}.mp4")
    initial = {p: (p.stat().st_mtime_ns, inventory.file_hash(p)) for p in media.rglob("*.mp4")}

    def cli(*args):
        p = subprocess.run([sys.executable, "-m", "sisucutai.cli", "--json", "--config", settings,
                            args[0], "--project", "test", *args[1:]], capture_output=True, encoding="utf-8")
        assert p.returncode == 0, (p.stdout, p.stderr)
        return json.loads(p.stdout)["data"]

    assert cli("index", "--source", media)["added"] == 4
    assert cli("analyze", "--library", "--limit", "2")["ready"] == 2
    assert cli("status")["job"]["state"] == "paused"
    assert cli("analyze", "--library")["ready"] == 4
    assert cli("analyze", "--library")["job"]["completed"] == 0
    assert {p: (p.stat().st_mtime_ns, inventory.file_hash(p)) for p in media.rglob("*.mp4")} == initial
    media.rename(tmp_path/"offline")
    assert len(cli("summary")["items"]) == 4
    assert cli("select", "--edit", "again", "--brief", ROOT/"briefs/powder-150.json")["vision_calls"] == 0
    assert Path(cli("catalog", "--backup")["backup_path"]).is_file()
