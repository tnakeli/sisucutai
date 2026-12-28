"""Synthetic sensor and sound data. Real recordings are checked separately."""
import json
import struct

import numpy as np
import pytest

from sisucutai import adaptive, audio, camera, cli, moments, motion, published, recap, voices
from sisucutai.core import Catalog, Config, ROOT, ScoutError, publish


def field(number, value):
    def varint(n):
        out = b""
        while n > 127:
            out += bytes([n & 127 | 128])
            n >>= 7
        return out+bytes([n])
    if isinstance(value, bytes):
        return varint(number << 3 | 2)+varint(len(value))+value
    return varint(number << 3)+varint(value)


def insv(path, accel, gyro=None, first=150_000, ranges=(32, 2000), start=7_000_000):
    """Write a small file with the same trailer layout as an X4 recording."""
    n = len(accel)
    gyro = np.zeros((n, 3)) if gyro is None else gyro
    values = np.column_stack([accel/ranges[0], np.degrees(gyro)/ranges[1]])*32768+32768
    rows = np.zeros(n, [("t", "<u8"), ("v", "<u2", (6,))])
    rows["t"], rows["v"] = start+np.arange(n)*1000, values.round()
    info = field(24, start+first)+field(65, field(1, ranges[0])+field(2, ranges[1]))
    parts = {1: info, 3: rows.tobytes()}
    body = b"".join(parts.values())
    table, offset = b"", 0
    for kind, data in parts.items():
        table += struct.pack("<BBII", kind, 0, len(data), offset)
        offset += len(data)
    length = len(body)+len(table)+78
    tail = struct.pack("<HI", 0, len(table))+bytes(32)+struct.pack("<II", length, 3)+motion.INSTA360
    path.write_bytes(b"video data"*50+body+table+tail)
    return dict(kind="x4", path=str(path))


def rest(seconds, seed=0):
    accel = np.random.default_rng(seed).normal(0, .03, (seconds*1000, 3))
    accel[:, 1] += 1
    return accel


def of(kind, events):
    return [e for e in events if e["kind"] == kind]


def test_jump_uses_the_video_clock_and_estimates_air_time(tmp_path):
    accel = rest(12)
    accel[5150:5550] = np.random.default_rng(1).normal(0, .03, (400, 3))
    accel[5550:5650, 1] = 3.5
    accel[8000:8100] = 0  # Too short for a jump.
    events = motion.detect(motion.read(insv(tmp_path/"a.insv", accel)))
    jump, = of("jump", events)
    # The first video frame comes 150 ms after the first sensor sample.
    assert abs(jump["start_ms"]-5000) < 25 and abs(jump["air_s"]-.4) < .04
    assert jump["rise_m"] == pytest.approx(9.80665*jump["air_s"]**2/8, abs=.01)
    assert jump["drop_m"] == pytest.approx(4*jump["rise_m"], abs=.03) and jump["landing_g"] > 3
    assert not of("impact", events) and not of("surge", events)


def test_tumble_is_separate_from_vibration_and_stillness(tmp_path):
    rng = np.random.default_rng(2)
    accel, gyro = rest(30), np.zeros((30000, 3))
    accel[10000:13000] += rng.normal(0, 3, (3000, 3))
    gyro[10000:13000, 0] = 2.5
    events = motion.detect(motion.read(insv(tmp_path/"a.insv", accel, gyro)))
    fall, = of("impact", events)
    assert fall["tumble"] and fall["start_ms"] < 10000 < 12800 < fall["end_ms"]
    spans = of("still", events)
    assert len(spans) == 2 and spans[0]["end_ms"] <= 10000 and spans[1]["start_ms"] >= 12500


@pytest.mark.parametrize("spin", [0, 1.2])
def test_braking_and_sustained_load_survive_a_turning_camera(tmp_path, spin):
    """Rotate the camera while a constant world-space push is applied."""
    n = 24000
    t = np.arange(n)/1000
    angle = spin*t
    world = np.zeros((n, 3))
    world[:, 1] = 1                      # Vertical axis.
    world[12000:13500, 0] = -.8          # 1.5 seconds of braking.
    world[18000:18600, 1] = 2.6          # A compression.
    accel = np.column_stack([np.cos(angle)*world[:, 0]-np.sin(angle)*world[:, 2], world[:, 1],
                             np.sin(angle)*world[:, 0]+np.cos(angle)*world[:, 2]])
    gyro = np.zeros((n, 3))
    gyro[:, 1] = spin
    events = motion.detect(motion.read(insv(tmp_path/"a.insv", accel+rest(24, 3)*[1, 0, 1], gyro)))
    surge, = of("surge", events)
    assert surge["start_ms"] < 12100 and abs(surge["speed_change_kmh"]-.8*9.80665*1.5*3.6) < 6
    load, = of("g_force", events)
    assert abs(load["peak_ms"]-18150) < 300 and load["peak_g"] > 2.3
    assert not of("jump", events)


def test_unknown_trailers_are_reported_or_skipped(tmp_path):
    plain = tmp_path/"plain.insv"
    plain.write_bytes(b"no trailer here"*20)
    assert motion.read(dict(kind="x4", path=str(plain))) is None
    assert motion.read(dict(kind="flat", path=str(plain))) is None
    with pytest.raises(ScoutError, match="Unsupported"):
        motion.read(without_ranges(tmp_path/"old.insv"))


def without_ranges(path):
    asset = insv(path, rest(2))
    data = path.read_bytes()
    # Remove the sensor range field, as on a camera that has not been verified.
    path.write_bytes(data.replace(field(65, field(1, 32)+field(2, 2000)), field(66, field(1, 32)+field(2, 2000))))
    return asset


def sound(seconds=20, seed=4):
    rng = np.random.default_rng(seed)
    noise = np.cumsum(rng.normal(0, .004, seconds*audio.RATE))
    noise -= np.convolve(noise, np.ones(800)/800, "same")
    return (noise+rng.normal(0, .002, len(noise))).astype(np.float32)


def tone(samples, start, seconds, pitch, gain):
    n = round(seconds*audio.RATE)
    t = np.arange(n)/audio.RATE
    wave = sum(np.sin(2*np.pi*pitch*k*t)/k for k in range(1, 6))
    samples[round(start*audio.RATE):][:n] += (gain*wave*np.hanning(n)**.3).astype(np.float32)


def test_shout_found_and_low_speech_not_mistaken_for_an_overtone():
    samples = sound()
    tone(samples, 5, .8, 440, .2)
    tone(samples, 12, .8, 140, .2)
    shout, = voices.detect(voices.measure(samples), 0)
    assert abs(shout["start_ms"]-5000) < 150 and abs(shout["end_ms"]-5800) < 150
    assert abs(shout["pitch_hz"]-440) < 12 and shout["evidence"] == ["pitch"]
    assert voices.detect(voices.measure(sound(seed=5)), 0) == []
    assert voices.detect(voices.measure(np.zeros(100, np.float32)), 0) == []


def test_sound_model_adds_laughter_and_supports_a_shout():
    scores = np.zeros((20, 521), np.float32)
    scores[2, 9] = .4
    scores[10:12, 13] = .3, .5
    labels = voices.classify(scores, 60000)
    assert [(e["kind"], e["start_ms"], e["end_ms"]) for e in labels] == [
        ("laughter", 64800, 66240), ("shout", 60960, 61920)]
    known = dict(kind="shout", start_ms=61000, end_ms=61500, score=1., evidence=["pitch"])
    joined = voices.combine([known], labels)
    assert len(joined) == 2 and joined[0]["evidence"] == ["pitch", "sound_model"] and joined[0]["score"] > 1
    assert joined[1]["model_score"] == .5


@pytest.fixture
def library(tmp_path, monkeypatch):
    cfg = Config(ROOT/"settings.example.toml")
    cfg.root = tmp_path/"data"
    cat = Catalog(cfg)
    accel = rest(12)
    accel[5150:5550] = 0
    a = dict(insv(tmp_path/"a.insv", accel), asset_id="x4-a", sha256="A", range=[0, 11000], duration_ms=11000,
             creation_time="1", audio=dict(codec="aac"), mapping=dict(verified=True))
    b = dict(kind="flat", path="offline.mp4", asset_id="flat-b", sha256="B", range=[0, 9000], duration_ms=9000,
             creation_time="2", audio=dict(codec="aac"), mapping=None)
    for p in ("p", "q"):
        cat.put("source", p, str(tmp_path))
        cat.put("roots", p, [str(tmp_path)])
        cat.put("manifest", p, dict(id="M", assets={"x4-a": a, "flat-b": b}))

    def check(project, assets):
        for item in assets:
            if item["kind"] == "flat":
                raise ScoutError("INVALID_INPUT", "Source changed or offline.")
    monkeypatch.setattr(cat, "check_media", check)
    monkeypatch.setattr(audio, "status", lambda cfg: dict(whisper=False, yamnet=False))
    samples = sound(11)
    tone(samples, 7, .8, 440, .2)
    monkeypatch.setattr(audio, "decode", lambda cfg, a, lo, hi: samples[lo*16:hi*16])
    try:
        yield cat, a
    finally:
        cat.db.close()


def test_results_keep_their_origin_and_are_shared_between_projects(library, monkeypatch):
    cat, a = library
    first = moments.update(cat, "p")
    assert first["computed"] == dict(motion=1, sound=1) and first["without_motion_reader"] == 1
    assert [f["asset_id"] for f in first["failed"]] == ["flat-b"]
    assert moments.update(cat, "q")["computed"] == {}
    listed = moments.search(cat, "q", ["jump", "shout"])
    assert {e["kind"]: e["source"]["input"] for e in listed["items"]} == {
        "jump": "insta360 motion sensor", "shout": "camera sound"}
    assert listed["items"][0]["number"] == 1 and listed["recordings_pending"] == 1
    run = cat.db.execute("SELECT content, detector, version, input, model, settings, start_ms, end_ms, computed "
                         "FROM detections WHERE detector='motion'").fetchone()
    assert run[:5] == ("A", "motion", motion.VERSION, "insta360 motion sensor", "")
    assert json.loads(run[5]) == motion.SETTINGS and run[6:8] == (0, 11000) and run[8] > 0
    assert cat.db.execute("SELECT count(*) FROM moments m LEFT JOIN detections d ON d.id=m.detection "
                          "WHERE d.id IS NULL").fetchone() == (0,)
    # A changed threshold adds a new run. The earlier one stays as history.
    monkeypatch.setitem(motion.SETTINGS, "min_air_ms", 600)
    assert moments.search(cat, "p")["recordings_pending"] == 2
    assert moments.update(cat, "p", "x4-a")["computed"] == dict(motion=1)
    assert not moments.search(cat, "p", ["jump"])["items"]
    assert cat.db.execute("SELECT count(*) FROM detections WHERE detector='motion'").fetchone() == (2,)


def test_broken_sound_model_keeps_pitch_and_retries_only_the_upgrade(library, monkeypatch):
    cat, a = library
    monkeypatch.setattr(audio, "status", lambda cfg: dict(yamnet=True))

    def broken(cfg):
        raise RuntimeError("Cannot load model")

    monkeypatch.setattr(moments, "sound_model", broken)
    result = moments.update(cat, "p", "x4-a")
    assert result["failed"] == [dict(asset_id="x4-a", part="sound_model", reason="RuntimeError")]
    assert not result["sound_model"] and result["counts"]["shout"] and result["counts"]["jump"]
    assert moments.search(cat, "p", asset="x4-a")["recordings_pending"] == 1
    assert moments.update(cat, "p", "x4-a")["computed"] == {}
    monkeypatch.setattr(moments, "sound_model", lambda cfg: (object(), "fixed"))
    monkeypatch.setattr(voices, "analyze", lambda cfg, a, model: [])
    assert moments.update(cat, "p", "x4-a")["computed"] == dict(sound=1)
    assert moments.latest(cat, a, "voices")["model"] == "fixed"
    assert not moments.search(cat, "p", asset="x4-a")["recordings_pending"]


def test_shout_evidence_affects_ranking_and_distinct_cues_without_losing_hits(library):
    cat, a = library
    moments.save(cat, a, "voices", "camera sound", [
        dict(kind="shout", start_ms=1000, end_ms=1500, score=7, evidence=["pitch"]),
        dict(kind="shout", start_ms=3000, end_ms=4000, score=2, evidence=["pitch", "sound_model"]),
        dict(kind="laughter", start_ms=2800, end_ms=3700, score=3, evidence=["sound_model"]),
    ], "test")
    moments.save(cat, a, "motion", "sensor", [dict(kind="jump", start_ms=7000, end_ms=7300, score=1.5)])
    shouts = moments.search(cat, "p", ["shout"])["items"]
    assert [s["start_ms"] for s in shouts] == [3000, 1000]
    assert moments.search(cat, "p", ["laughter"])["counts"] == {"laughter": 1}
    assert moments.cues(cat, a) == [3500, 7150]


def test_sensor_problem_does_not_stop_the_import(library, monkeypatch):
    cat, a = library
    monkeypatch.setattr(motion, "READERS", {"x4": (lambda path: 1/0,)})
    result = moments.update(cat, "p", "x4-a")
    assert result["computed"] == dict(sound=1)
    assert result["failed"] == [dict(asset_id="x4-a", part="motion", reason="ZeroDivisionError")]


def test_new_analysis_visits_moments_but_finished_recordings_keep_their_samples(library):
    cat, a = library
    moments.update(cat, "p", "x4-a")
    cues = moments.cues(cat, a)
    assert len(cues) == 2 and abs(cues[0]-5200) < 50
    rows = [dict(t=t, db=None, motion=0, burst=0) for t in range(0, 11000, 200)]
    plain, guided = adaptive.coarse(rows, 0, 11000, []), adaptive.coarse(rows, 0, 11000, [], cues)
    assert set(plain) < set(guided) and set(guided)-set(plain) <= set(cues)


def options(*args):
    return cli.parser().parse_args(["--json", *args])


def test_published_ranges_are_information_only(library, monkeypatch):
    cat, a = library
    shot = dict(shot_id="s01", asset_id="x4-a", source_in_ms=1000, source_out_ms=3000)
    publish(cat.edit_dir("p", "first")/"v002"/"plan.json", dict(script=dict(name="First film"), shots=[shot]))
    run = lambda *args: cli.dispatch(cat, options("published", "--project", "p", *args))
    marked = run("--edit", "first", "--revision", "2", "--date", "2026-01-31")
    assert marked["name"] == "First film" and marked["seconds"] == 2 and len(marked["plan"]) == 64
    run("--edit", "first", "--revision", "2", "--name", "Renamed")
    assert [r["name"] for r in run()["items"]] == ["Renamed"]
    assets = cat.get("manifest", "q")["assets"]
    new = [dict(shot, source_in_ms=2500, source_out_ms=4500), dict(shot, shot_id="s02", source_in_ms=6000,
                                                                 source_out_ms=8000)]
    report = published.reuse(cat, assets, new, "second")
    assert report == dict(shots=[dict(shot_id="s01", seconds=.5, published_in=["Renamed"])], new_share=.875)
    assert published.reuse(cat, assets, new, "first")["new_share"] == 1
    assert run("--edit", "first", "--revision", "2", "--remove") and run()["items"] == []
    with pytest.raises(ScoutError):
        run("--edit", "first", "--revision", "2", "--remove")


def test_recap_search_adds_sensor_moments(library, monkeypatch):
    cat, a = library
    moments.update(cat, "p", "x4-a")
    monkeypatch.setattr(recap, "report", lambda *args, **kw: dict(videos=[]))
    monkeypatch.setattr(recap, "search", lambda *args: dict(items=[]))
    found = cli.dispatch(cat, options("recap", "--project", "p", "--query", "jump"))
    assert [e["kind"] for e in found["moments"]] == ["jump"]
    assert "moments" not in cli.dispatch(cat, options("recap", "--project", "p", "--query", "ridge"))
