"""Verify the MAX world-space protocol without invoking an external renderer."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sisucutai import camera, cli, film, inventory, recap
from sisucutai.core import Config, ROOT, ScoutError, digest, fingerprint


@pytest.fixture
def max_shot(tmp_path, monkeypatch):
    cfg = Config(ROOT / "settings.example.toml")
    cfg.root = tmp_path
    cfg.tools["reframe360_max"] = "max-renderer"
    source = tmp_path / "card" / "example.360"
    a = dict(kind="gopro_max", path=str(source), range=[0, 10010], paired_frames=300,
             nominal_rate="30000/1001", start_pts=0, time_base="1/90000",
             mapping=dict(verified=True, projection="gopro_eac"))
    keys = [dict(t=8.008, yaw=178, pitch=-5, fov=100), dict(t=10.01, yaw=-179, pitch=-7, fov=95)]
    calls = []
    result = dict(rendered_from=str(source), validation=dict(valid=True), interpolated_frames=0,
                  verification=dict(verified=True, width=3840, height=2160, frame_count=60),
                  is_preview=True, source_quality="original", start_frame=0, end_frame=60)

    def run(args, timeout):
        assert args[0] == "max-renderer"
        if args[1:] == ["shot", "preview", "--help"]:
            return b"Usage: shot preview [OPTIONS] --original"
        assert args[-2] == "-o"
        assert timeout > 0
        spec = json.loads(Path(args[3]).read_text(encoding="utf-8"))
        calls.append((args, spec))
        args[-1].write_bytes(b"mock output")
        return json.dumps(result).encode()

    monkeypatch.setattr(camera, "run", run)
    return cfg, a, keys, result, calls


def test_max_pairs_and_world_curves_match_between_preview_and_export(max_shot):
    cfg, a, keys, result, calls = max_shot
    assert not cfg.max_nvidia
    cfg.nvidia = True  # The X4 and film setting must not select MAX hardware.
    assert camera.probe_frames(cfg, a, 9960, 10010) == [[9977, 299 * 3003]]
    for original in (False, True):
        result["is_preview"] = not original
        response = camera.native(cfg, a, "reframe-clip", cfg.root / "clip.mp4", keys,
                                 size=(3840, 2160), original=original)
        assert response["reference_frame"] == "world"
        assert response["decoder"] == "software"
        assert "--encoder" not in calls[-1][0] and "--decoder" not in calls[-1][0]
    assert calls[0][0][1:3] == ["shot", "preview"]
    assert calls[1][0][1:3] == ["clip", "export"]
    spec = calls[0][1]
    assert spec == calls[1][1]
    assert spec["recording"] == a["path"] and spec["sound"] == "none"
    assert spec["projection"] == "stereographic" and spec["reference_frame"] == "world"
    assert spec["frame_rate"] == {"frames": 30000, "seconds": 1001}
    assert spec["duration_frames"] == 60
    assert spec["source_time_s"][0]["value"] == pytest.approx(8.008)
    assert spec["source_time_s"][1]["value"] == pytest.approx(10.01)
    assert spec["yaw_deg"][1]["frame"] == pytest.approx(60)
    assert not Path(calls[0][0][3]).exists()


def test_max_stills_are_trim_relative_and_clamped_to_paired_tail(max_shot):
    cfg, a, keys, _, calls = max_shot
    camera.native(cfg, a, "preview-reframe", cfg.root / "sheet.jpg", keys, [0, 1001, 2001])
    args = calls[0][0]
    assert args[args.index("--frames") + 1] == "0,30,59"
    with pytest.raises(ScoutError):
        camera.native(cfg, a, "preview-reframe", cfg.root / "bad.jpg", keys, [2100])


@pytest.mark.parametrize("change", [
    {"rendered_from": "wrong.360"}, {"interpolated_frames": 1}, {"validation": {"valid": False}},
    {"verification": {"verified": True, "frame_count": 59, "width": 3840, "height": 2160}},
])
def test_max_rejects_mismatched_native_result(max_shot, change):
    cfg, a, keys, result, _ = max_shot
    result["is_preview"] = False
    result.update(change)
    with pytest.raises(ScoutError):
        camera.native(cfg, a, "reframe-clip", cfg.root / "bad.mp4", keys, size=(3840, 2160), original=True)


def test_max_rejects_proxy_and_x4_lens_override(max_shot):
    cfg, a, keys, result, calls = max_shot
    result["source_quality"] = "proxy"
    with pytest.raises(ScoutError):
        camera.native(cfg, a, "reframe-clip", cfg.root / "proxy.mp4", keys)
    with pytest.raises(ScoutError):
        camera.native(cfg, a, "reframe-clip", cfg.root / "guard.mp4", keys, lens_profile="guard")
    assert len(calls) == 1


def add_companion(a, suffix=".LRV"):
    source = Path(a["path"])
    source.parent.mkdir()
    sibling = source.with_suffix(suffix)
    sibling.write_bytes(b"indexed companion")
    a["max_lrv"] = dict(path=str(sibling), sha256=inventory.file_hash(sibling), quick=fingerprint(sibling))
    return sibling


def test_max_nvidia_video_uses_lrv_for_preview_and_verified_original_for_export(max_shot):
    cfg, a, keys, result, calls = max_shot
    cfg.max_nvidia = True
    sibling = add_companion(a)
    result.update(rendered_from=str(sibling), source_quality="proxy")
    result["validation"]["recording"] = a["path"]
    camera.native(cfg, a, "preview-reframe", cfg.root / "still.jpg", keys, [0])
    assert "--encoder" not in calls[-1][0] and "--decoder" not in calls[-1][0]

    result.update(encoder="h264_nvenc")
    preview = camera.native(cfg, a, "reframe-clip", cfg.root / "preview.mp4", keys)
    args, spec = calls[-1]
    assert args[1:3] == ["shot", "preview"] and args[4:6] == ["--encoder", "nvenc"]
    assert "--decoder" not in args and spec["recording"] == a["path"]
    assert preview["source_quality"] == "proxy" and preview["decoder"] == "software"
    assert preview["encoder"] == "h264_nvenc" and not cfg.nvidia

    result.update(is_preview=False, decoder="nvdec")
    with pytest.raises(ScoutError, match="companion"):
        camera.native(cfg, a, "reframe-clip", cfg.root / "wrong.mp4", keys, size=(3840, 2160), original=True)
    result.update(rendered_from=a["path"], source_quality="original")
    export = camera.native(cfg, a, "reframe-clip", cfg.root / "clip.mp4", keys, size=(3840, 2160), original=True)
    args, original_spec = calls[-1]
    assert args[1:3] == ["clip", "export"] and original_spec == dict(spec, width=3840, height=2160)
    assert args[4:8] == ["--encoder", "nvenc", "--decoder", "nvdec"]
    assert export["encoder"] == "h264_nvenc" and export["decoder"] == "nvdec"
    assert export["source_quality"] == "original" and export["verification"]["verified"]


@pytest.mark.parametrize("original,codecs", [
    (False, {}), (False, {"encoder": "libx264"}), (True, {"decoder": "nvdec"}),
    (True, {"encoder": "h264_nvenc"}), (True, {"encoder": "h264_nvenc", "decoder": "software"}),
])
def test_max_nvidia_refuses_silent_software_fallback(max_shot, original, codecs):
    cfg, a, keys, result, _ = max_shot
    cfg.max_nvidia = True
    result.update(is_preview=not original, **codecs)
    with pytest.raises(ScoutError, match="NVIDIA codecs"):
        camera.native(cfg, a, "reframe-clip", cfg.root / "bad.mp4", keys, size=(3840, 2160), original=original)


def test_max_nvidia_does_not_change_sphere_inspection(max_shot, monkeypatch):
    cfg, a, _, _, _ = max_shot
    cfg.max_nvidia = True
    path = cfg.root / "sheet.jpg"

    def inspect(args, timeout):
        assert args[1:5] == ["recording", "inspect", Path(a["path"]), "--original"]
        assert "--encoder" not in args and "--decoder" not in args
        path.write_bytes(b"mock sheet")
        return json.dumps(dict(camera="GoPro MAX", shown_frames=[0], shown_at_s=[0], looked_at=a["path"]))

    monkeypatch.setattr(camera, "run", inspect)
    assert camera.native(cfg, a, "inspect-sphere", path, [], [0])["shown_at"] == [0]


@pytest.fixture
def max_build(tmp_path, monkeypatch):
    portable = tmp_path / "max"
    portable.mkdir()
    for folder in (portable, tmp_path):
        for tool in ("reframe360", "ffmpeg", "ffprobe"):
            (folder / (tool + ".exe")).write_bytes(b"synthetic executable")
    for name in ("FFMPEG", "FFPROBE"):
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "test.toml"
    config.write_text("""[tools]
reframe360_max = "max/reframe360.exe"
reframe360 = "reframe360.exe"
ffmpeg = "ffmpeg.exe"
ffprobe = "ffprobe.exe"
[render]
max_backend = "nvidia"
[vision]
backend = "mock"
""", encoding="utf-8")
    return Config(config)


def test_max_cache_separates_hardware_and_helper_builds_from_inspection(max_build, monkeypatch):
    cfg = max_build
    assert cfg.max_nvidia and not cfg.nvidia and cfg.render_id("x4") == cfg.render_id("flat") == "software"
    exe = Path(cfg.tool("reframe360_max"))
    software = digest("max-world-v1", fingerprint(exe))
    assert cfg.max_inspect_id() == software
    gpu = cfg.render_id("gopro_max")
    assert gpu != software and camera.tracking_video_key(cfg, {"kind": "gopro_max"}, "video") != "video"
    Path(cfg.tool("ffmpeg")).write_bytes(b"unrelated film encoder")
    assert cfg.render_id("gopro_max") == gpu
    exe.with_name("ffmpeg.exe").write_bytes(b"new portable encoder")
    updated = cfg.render_id("gopro_max")
    assert updated != gpu
    monkeypatch.setenv("FFMPEG", cfg.tool("ffmpeg"))
    assert cfg.render_id("gopro_max") != updated and cfg.max_inspect_id() == software
    cfg.max_nvidia = False
    assert cfg.render_id("gopro_max") == software
    assert camera.tracking_video_key(cfg, {"kind": "gopro_max"}, "video") == "video"
    cfg.path.write_text('[render]\nmax_backend = "auto"\n', encoding="utf-8")
    with pytest.raises(ScoutError, match="MAX render backend"):
        Config(cfg.path)


def test_doctor_checks_max_video_flags_only_when_selected(max_build, monkeypatch):
    cfg = max_build
    flags = {("shot", "init"): b"GoPro MAX", ("shot", "preview"): b"--encoder [software|nvenc]",
             ("clip", "export"): b"--encoder [software|nvenc] --decoder [software|nvdec]"}
    monkeypatch.setattr(cli, "run", lambda args, timeout: flags.get(tuple(args[1:3]), b"mock"))
    monkeypatch.setattr("sisucutai.vision.usage", lambda *args: {})
    report = cli.doctor(cfg)
    assert report["max_backend"] == "nvidia" and report["gopro_max_available"]
    assert report["encoder"] == "libx264" and report["x4_available"]
    assert report["max_encoder_error"] is None
    with monkeypatch.context() as m:
        def incompatible(args, timeout):
            if "h264_nvenc" in args:
                assert "testsrc2=size=320x180" in args and "null" in args
                raise ScoutError("TOOL_ERROR", "Incompatible driver")
            return flags.get(tuple(args[1:3]), b"mock")

        m.setattr(cli, "run", incompatible)
        skipped = cli.doctor(cfg)
        assert not skipped["gopro_max_available"] and "driver" in skipped["max_encoder_error"]
        assert skipped["flat_available"] and skipped["x4_available"]
        m.setattr(cfg, "max_nvidia", False)
        assert cli.doctor(cfg)["gopro_max_available"]
    with monkeypatch.context() as m:
        m.setenv("FFPROBE", str(cfg.root / "missing-ffprobe.exe"))
        assert not cli.doctor(cfg)["gopro_max_available"]
    for action in (("shot", "preview"), ("clip", "export")):
        with monkeypatch.context() as m:
            m.setitem(flags, action, b"--encoder [software|nvenc]" if action[0] == "clip" else b"--frames")
            assert not cli.doctor(cfg)["gopro_max_available"]
    flags[("shot", "preview")] = flags[("clip", "export")] = b"--color-grade"
    cfg.max_nvidia = False
    assert cli.doctor(cfg)["gopro_max_available"]


def test_tracking_checks_find_the_same_measurements_when_the_proxy_changes(max_shot):
    cfg, a, _, _, _ = max_shot
    a["sha256"] = "original-hash"
    shot = dict(source_in_ms=0, source_out_ms=6000, mode="route")
    original = film.path_for(a, shot)
    sibling = add_companion(a)
    proxy = film.path_for(a, shot)
    assert proxy != original
    cat = SimpleNamespace(cfg=cfg, get=lambda k, i: {("film_motion", proxy): [[1000]]}[k, i])
    assert film.measure(cat, a, shot) == [[1000]]
    sibling.unlink()
    assert film.path_for(a, shot) == original


@pytest.mark.parametrize("suffix", [".LRV", ".lrv"])
def test_max_companion_can_supply_preview_pixels_only(max_shot, suffix):
    cfg, a, keys, result, calls = max_shot
    a["sha256"] = "original-hash"
    prior = recap.visual_key(a)
    sibling = add_companion(a, suffix)
    result.update(rendered_from=str(sibling), source_quality="proxy")
    result["validation"]["recording"] = a["path"]
    for action, out, times in (("preview-reframe", "sheet.jpg", [0, 1001]), ("reframe-clip", "video.mp4", [])):
        facts = camera.native(cfg, a, action, cfg.root / out, keys, times)
        assert facts["source_quality"] == "proxy"
        args, spec = calls[-1]
        assert spec["recording"] == a["path"] and spec["sound"] == "none"
        assert args[1:3] == ["shot", "preview"] and "--original" not in args
        assert str(sibling) not in json.dumps(facts)
    assert camera.preview_key(a, "pixels") != "pixels" and recap.visual_key(a) == prior

    # A rejected pair must still be able to render the full-quality original.
    result.update(rendered_from=a["path"], source_quality="original")
    response = camera.native(cfg, a, "reframe-clip", cfg.root / "fallback.mp4", keys)
    assert response["source_quality"] == "original"
    for field in ("source_quality", "is_preview"):
        result.pop(field)
    response = camera.native(cfg, a, "reframe-clip", cfg.root / "final.mov", keys, original=True, size=(3840, 2160))
    assert response["source_quality"] == "original" and calls[-1][0][1:3] == ["clip", "export"]


@pytest.mark.parametrize("changed", ["unindexed", "replaced", "missing"])
def test_max_stale_or_missing_companion_falls_back_to_original(max_shot, changed):
    cfg, a, keys, result, calls = max_shot
    sibling = add_companion(a)
    if changed == "unindexed":
        del a["max_lrv"]
    elif changed == "replaced":
        sibling.write_bytes(b"replacement")
    else:
        sibling.unlink()
    assert camera.preview_key(a, "pixels") == "pixels"
    response = camera.native(cfg, a, "reframe-clip", cfg.root / "fallback.mp4", keys)
    assert response["source_quality"] == "original"
    if changed != "missing":
        assert "--original" in calls[-1][0]
    result.update(rendered_from=str(sibling), source_quality="proxy")
    result["validation"]["recording"] = a["path"]
    with pytest.raises(ScoutError):
        camera.native(cfg, a, "reframe-clip", cfg.root / "wrong.mp4", keys)


@pytest.mark.parametrize("failure", ["wrong_pair", "wrong_original", "no_original", "mislabelled", "export"])
def test_max_requires_exact_companion_and_original_identity(max_shot, failure):
    cfg, a, keys, result, _ = max_shot
    sibling = add_companion(a)
    result.update(rendered_from=str(sibling), source_quality="proxy")
    if failure != "no_original":
        result["validation"]["recording"] = a["path"]
    if failure == "wrong_pair":
        result["rendered_from"] = str(sibling.with_name("another.LRV"))
    if failure == "wrong_original":
        result["validation"]["recording"] = "different.360"
    if failure == "mislabelled":
        result["source_quality"] = "original"
    if failure == "export":
        result["is_preview"] = False
    with pytest.raises(ScoutError):
        camera.native(cfg, a, "reframe-clip", cfg.root / "bad.mp4", keys,
                      size=(3840, 2160), original=failure == "export")


def test_film_preview_reports_actual_max_source_and_original_cache_survives_lrv_loss(max_shot, monkeypatch):
    cfg, a, _, result, calls = max_shot
    a["sha256"] = "original-hash"
    sibling = add_companion(a)
    result.update(rendered_from=str(sibling), source_quality="proxy")
    result["validation"]["recording"] = a["path"]
    shot = dict(shot_id="S1", asset_id="A", kind="gopro_max", source_in_ms=8008, source_out_ms=10010,
                keyframes=[dict(offset_ms=t, yaw=0, pitch=0, roll=0, fov=100) for t in (0, 2002)])
    data = dict(project="p", edit="edit", revision=1, script={"manifest": "id", "aspect": "16:9"},
                shots=[shot], size=[3840, 2160])
    facts = {}
    cat = SimpleNamespace(cfg=cfg, inventory=lambda _: dict(id="id", assets={"A": a}),
                          put=lambda k, i, v: facts.update({(k, i): v}),
                          get=lambda k, i, default: facts.get((k, i), default))
    monkeypatch.setattr(cfg, "render_id", lambda _: "build")
    monkeypatch.setattr(cfg, "probe", lambda _: dict(streams=[
        dict(codec_type="video", duration=2.002, width=3840, height=2160)]))
    monkeypatch.setattr(film.tracking, "video", lambda _: nullcontext(SimpleNamespace(get=lambda _: 0)))
    monkeypatch.setattr("sisucutai.cutcheck.summary", lambda *args: [])
    assert film.preview(cat, data, cfg.root)["max_source_quality"] == {"S1": "proxy"}
    proxy = film.clips(cat, data)
    assert len(calls) == 1
    result.update(is_preview=False, rendered_from=a["path"], source_quality="original")
    export = film.clips(cat, data, original=True)
    sibling.unlink()
    result.update(is_preview=True)
    assert film.preview(cat, data, cfg.root)["max_source_quality"] == {"S1": "original"}
    assert film.clips(cat, data) != proxy
    assert film.clips(cat, data, original=True) == export
    assert len(calls) == 3

    cfg.max_nvidia = True
    monkeypatch.setattr(cfg, "render_id", lambda _: "gpu-build")
    result.update(is_preview=False, encoder="h264_nvenc", decoder="nvdec")
    gpu = film.clips(cat, data, original=True)
    assert gpu != export and len(calls) == 4
    entry = ("clip_verification", gpu[0].stem)
    saved = facts[entry]
    assert saved["encoder"] == "h264_nvenc" and saved["decoder"] == "nvdec"
    assert film.clips(cat, data, original=True) == gpu and len(calls) == 4
    # Even a leftover file at the expected cache path needs codec evidence.
    del facts[entry]
    assert film.clips(cat, data, original=True) == gpu and len(calls) == 5


def test_max_and_ordinary_footage_on_one_timeline(max_shot):
    _, a, _, _, _ = max_shot
    inv = dict(id="test", assets={"A": dict(a, asset_id="A", creation_time="1"),
                                  "B": dict(kind="flat", asset_id="B", range=[0, 2000], creation_time="2")})
    order = [item["kind"] for item in film.recap.ordered(inv)]
    script = dict(manifest="test", cuts=[
        [order.index("flat")+1, 0, 1, "flat", [], "Set the scene."],
        [order.index("gopro_max")+1, 8, 2, "keys", [[0, 178, 0, 100], [2, -179, 0, 100]], "Pan."],
    ])
    shots = film.compile_shots(inv, script)
    assert shots[0]["timeline_out_ms"] == shots[1]["timeline_in_ms"] == 1000
    assert shots[1]["timeline_out_ms"] == 3000
    assert shots[1]["kind"] == "gopro_max" and shots[1]["source_in_ms"] == 8000
