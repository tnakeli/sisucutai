"""Music timing, manual camera flow, delivery limits and feedback by viewing time."""
import numpy as np
from PIL import Image
import pytest

from sisucutai import cli, cutcheck, equirect, feedback, film, finish, music
from sisucutai.core import Catalog, Config, ROOT, ScoutError, encode, publish


def clicks(bpm=120, seconds=40, first=.5, seed=1):
    """Decaying noise bursts with a bass note on the first beat of each four-beat bar."""
    rate = music.RATE
    rng = np.random.default_rng(seed)
    out = rng.normal(0, 1e-3, seconds*rate)
    beats = np.arange(first, seconds-1, 60/bpm)
    for i, t in enumerate(beats):
        at = round(t*rate)
        out[at:at+2000] += rng.normal(0, .3, 2000)*np.exp(-np.arange(2000)/400)
        if i % 4 == 0:
            out[at:at+6000] += .7*np.sin(2*np.pi*70*np.arange(6000)/rate)*np.exp(-np.arange(6000)/2000)
    return out.astype(np.float32), beats


@pytest.mark.parametrize("bpm", [96, 128])
def test_beats_and_bars_match_a_known_click_track(bpm):
    samples, beats = clicks(bpm)
    grid = music.measure(samples)
    assert grid["steady"] and abs(grid["bpm"]-bpm) < .05 and not grid["half_beat_ambiguous"]
    assert abs(grid["first_downbeat_s"]-.5) < .015
    found = np.array(grid["beats"])
    assert max(abs(found-t).min() for t in beats) < .02
    moved = music.measure(samples, first_downbeat=.5+60/bpm)
    assert abs(moved["first_downbeat_s"]-.5-60/bpm) < .001


@pytest.mark.parametrize("first", [0, .5])
def test_sections_use_the_music_clock_at_the_start_of_the_track(first):
    samples, _ = clicks()
    grid = music.measure(samples, first_downbeat=first)
    assert grid["sections"][0]["start_s"] == grid["first_downbeat_s"] == first
    assert all(np.isfinite(s["level_db"]) for s in grid["sections"])
    encode(grid)
    with pytest.raises(ScoutError, match="inside the track"):
        music.measure(samples, first_downbeat=40)


def test_bar_lengths_land_on_beats_across_a_music_splice(tmp_path, monkeypatch):
    beats = [round(.5+.545454*i, 5) for i in range(300)]
    monkeypatch.setattr(music, "analyze", lambda cat, name, **kw: dict(beats=beats, bpm=110, beats_per_bar=4))
    script = dict(music="music/a.wav", cues=[[0, .5, 17.5, 0, 0], [17.45, .5+.545454*64-.004, "end", 0, 0]],
                  cuts=[[1, 0, "2 bars", "flat", [], "a"], [2, 0, "3 beats", "flat", [], "b"],
                        [3, 0, 1.5, "flat", [], "c"], [4, 0, "6 bars", "flat", [], "d"], [5, 0, "1 bar", "flat", [], "e"]])
    timed = music.fit(None, script)
    ends = np.cumsum([c[2] for c in timed["cuts"]])
    assert script["cuts"][0][2] == "2 bars"
    assert all(abs(t*30-round(t*30)) < .04 for i, t in enumerate(ends) if i != 2)
    assert abs(ends[0]-8*.545454) < .02 and abs(ends[1]-11*.545454) < .02 and timed["cuts"][2][2] == 1.5
    pulse = [b-.5 for b in beats if b-.5 < 17.45]+[17.45+b-(.5+.545454*64-.004) for b in beats[64:]]
    assert min(abs(ends[4]-t) for t in pulse) < .02
    assert music.cue_times([2, 5, "end", .1, .2], 12) == [2, 5, 10, .1, .2]
    plain = dict(script, cuts=[[1, 0, 2, "flat", [], "a"]])
    assert music.fit(None, plain) is plain
    for bad in ("0 bars", "half bar", "1.1 bars"):
        with pytest.raises(ScoutError, match="shot 1"):
            music.fit(None, dict(script, cuts=[[1, 0, bad, "flat", [], ""]]))


def test_manual_keys_flow_without_stops_overshoot_or_a_seam():
    rows = film.flow([[0, 170, -20, 100], [2, 190, -20, 110], [4, 230, -10, 120], [5, 230, -10, 120], [6, 200, -10, 90]])
    at, yaw, pitch = np.array(rows).T[:3]
    assert len(rows) <= 61 and rows[0][:2] == [0, 170] and rows[-1] == [6, 200, -10, 90]
    speed = np.gradient(yaw, at)
    assert abs(speed[abs(at-2).argmin()]) > 8           # Keeps moving through the second key.
    assert np.ptp(yaw[(at >= 4) & (at <= 5)]) < .01      # Holds between equal keys.
    assert yaw.max() <= 230.001 and pitch.max() <= -9.999
    seam = np.array(film.flow([[0, 170, 0, 90], [1, -170, 0, 90], [2, -150, 0, 90]]))
    assert np.all(np.diff(seam[:, 1]) > 0) and seam[-1, 1] == 210


def test_flow_keeps_short_moves_and_all_64_manual_keys():
    keys = [[0, 0, 0, 120], [1, 0, 0, 120], [1.2, 15, -5, 80], [1.5, 0, 0, 120], [30, 0, 0, 120]]
    rows = film.flow(keys)
    assert all(k in rows for k in keys)
    assert len(rows) == 61 and np.all(np.diff(np.array(rows)[:, 0]) > 0)
    full = [[i, i, 0, 120] for i in range(64)]
    assert film.flow(full) == full


def test_plan_flows_by_default_and_can_step(tmp_path, monkeypatch):
    cfg = Config(ROOT/"settings.example.toml")
    cfg.root = tmp_path
    cat = Catalog(cfg)
    try:
        asset = dict(asset_id="x4-a", creation_time=None, kind="x4", range=[0, 60000], mapping={"verified": True})
        monkeypatch.setattr(cat, "inventory", lambda project: dict(id="demo", assets={"x4-a": asset}))
        keys = [[0, 0, -30, 120], [2, 30, -30, 120], ["end", 80, -30, 120]]
        script = dict(aspect="16:9", manifest="demo", cuts=[
            [1, 0, 4, "keys", keys, "a"], [1, 10, 4, "keys", keys, "b"], [1, 20, 4, "keys", [keys[0], keys[2]], "c"]],
            stepped_shots=["s02"])
        one, two, three = film.plan(cat, "p", script, "movie", 1)[1]["shots"]
        assert one["ease"] == "linear" and len(one["keyframes"]) > 40 and one["keyframes"][-1]["offset_ms"] == 4000
        assert two["ease"] == "smooth" and len(two["keyframes"]) == 3
        assert three["ease"] == "smooth" and len(three["keyframes"]) == 2
        with pytest.raises(ScoutError, match="stepped_shots"):
            film.plan(cat, "p", dict(script, linear_shots=["s02"]), "movie", 2)
    finally:
        cat.db.close()


def shot(i, start, end, yaw=(0, 0), **kw):
    keys = [dict(offset_ms=t, yaw=y, pitch=0, roll=0, fov=100) for t, y in zip((0, end-start), yaw)]
    return dict(shot_id=f"s{i:02d}", asset_id="x4-a", source_in_ms=start+10000, source_out_ms=end+10000,
                timeline_in_ms=start, timeline_out_ms=end, mode="keys", kind="x4", keyframes=keys, ease="linear") | kw


def test_cut_checks_report_cameras_pans_and_tracking_gaps(monkeypatch):
    shots = [shot(1, 0, 2000), shot(2, 2000, 3000, (170, -90)), shot(3, 3000, 6000), shot(4, 6000, 10000)]
    share, run = cutcheck.cameras(["helmet", "helmet", "selfie", "helmet"], shots)
    assert share["helmet"] == dict(shots=3, seconds=7., share=.7) and list(share) == ["helmet", "selfie"]
    assert run == dict(mount="helmet", shots=2, first="s01", last="s02")
    assert cutcheck.pans(shots[1])[0] == 100 and cutcheck.pans(dict(shots[1], ease="smooth"))[0] == 150
    assert cutcheck.unmeasured(shots[2], [[13100], [13300], [14900], [15900]]) == (1600, 13300)


def test_feedback_by_viewing_time(tmp_path):
    cfg = Config(ROOT/"settings.example.toml")
    cfg.root = tmp_path
    cat = Catalog(cfg)
    try:
        cat.put("source", "p", str(tmp_path))
        cat.put("manifest", "p", dict(id="M", assets={"x4-a": dict(range=[0, 200000])}))
        plan = dict(shots=[shot(1, 0, 30000, reason="Opening"), shot(2, 30000, 34000), shot(3, 34000, 80000)])
        publish(cat.edit_dir("p", "film")/"v003"/"plan.json", plan)

        def run(*args):
            return cli.dispatch(cat, cli.parser().parse_args(
                ["feedback", "--project", "p", "--edit", "film", "--revision", "3", *args]))
        assert [r["shot"] for r in run("--at", "0:32")["items"]] == ["s02"] and not cat.get("feedback", "p")
        saved, = run("--at", "00:32", "--action", "reject", "--note", "Leave out")["items"]
        assert (saved["start_ms"], saved["end_ms"], saved["shot"], saved["id"]) == (40000, 44000, "s02", 1)
        both = run("--at", "0:33-0:35.5", "--action", "prefer")["items"]
        assert [(r["shot"], r["start_ms"], r["end_ms"], r["id"]) for r in both] == [
            ("s02", 43000, 44000, 2), ("s03", 44000, 45500, 3)]
        assert len(feedback.active(cat, "p")) == 3
        for bad in ("2:00", "0:75", "0:35-0:33", "soon"):
            with pytest.raises(ScoutError):
                run("--at", bad)
        with pytest.raises(ScoutError):
            run("--at", "0:32", "--shot", "s02")
    finally:
        cat.db.close()


@pytest.fixture(scope="module")
def tools():
    cfg = Config(ROOT/"settings.example.toml")
    if not cfg.tools["ffmpeg"] or not cfg.tools["ffprobe"]:
        pytest.skip("Needs FFmpeg and FFprobe")
    return cfg


def test_hot_mix_is_lowered_until_the_encoded_peak_fits(tools, tmp_path):
    rng = np.random.default_rng(7)
    hot = .91*np.tanh(rng.normal(0, 3, (finish.RATE*3, 2)))
    trim, peak = finish.settle(tools, tmp_path/"mix.wav", hot)
    assert trim < 0 and peak <= finish.CEILING and not (tmp_path/"mix-trial.m4a").exists()
    assert finish.settle(tools, tmp_path/"mix.wav", hot*.1)[0] == 0


def test_size_budget_and_custom_artwork(tools, tmp_path, monkeypatch):
    assert finish.budget(tools, {}, 100, False) == (None, [])
    limit, args = finish.budget(tools, {}, 100, True)
    assert limit == 2_000_000_000 and args[1] == 8*1_900_000_000//100-256_000
    assert finish.budget(tools, {}, 2, True)[1][1] == 240_000_000
    with pytest.raises(ScoutError):
        finish.budget(tools, dict(max_bytes="2 GB"), 100, True)

    cfg = Config(ROOT/"settings.example.toml")
    cfg.root = tmp_path
    size = (320, 180)
    frames = tmp_path/"title"
    frames.mkdir()
    for i in range(30):
        Image.new("RGBA", size, (255, 0, 0, 255 if i < 15 else 0)).save(frames/f"{i:04d}.png")
    Image.new("RGBA", size, (0, 0, 255, 255)).save(tmp_path/"credit.png")
    clip = tmp_path/"clip.mp4"
    cfg.ff("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=4,format=yuv420p", "-c:v", "libx264", clip)
    monkeypatch.setattr(film, "SIZES", {"16:9": size})
    monkeypatch.setattr(film, "clips", lambda *args, **kw: [clip])
    monkeypatch.setattr(finish, "lettering", lambda size, path, *_: Image.new("RGBA", size).save(path))
    audio = tmp_path/"mix.wav"
    finish.write_wave(audio, np.zeros((finish.RATE*4, 2)))
    monkeypatch.setattr(finish, "mix", lambda *_: audio)
    monkeypatch.setattr(film, "cache", lambda cfg: tmp_path)
    script = dict(name="Test", title=["A", "B"], credit="c", license="l", aspect="16:9", title_time=[1, 2],
                  credit_time=[2.5, 3.5], title_art="title", credit_art="credit.png", max_bytes=1_500_000,
                  grade=[1, 1], end_fade=.2)
    row = shot(1, 0, 4000)
    data = dict(script=script, shots=[row], edit="art", project="p")
    from sisucutai.core import digest
    publish(tmp_path/"preview.json", dict(plan=digest(data)))

    class Cat:
        pass
    cat = Cat()
    cat.cfg = cfg
    done = finish.render(cat, data, tmp_path)
    assert done["bytes"] < 1_500_000

    def colour(t):
        raw = cfg.ff("-ss", t, "-i", done["video"], "-frames:v", 1, "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
        return np.frombuffer(raw, np.uint8).reshape(-1, 3).mean(axis=0)
    red, clear, blue = colour(1.2), colour(1.8), colour(3)
    assert red[0] > 220 and red[1:].max() < 40
    assert abs(clear[0]-clear[2]) < 60
    assert blue[2] > 220 and blue[:2].max() < 40
    with pytest.raises(ScoutError, match="artwork"):
        finish.artwork(cfg, "../outside.png")


def test_full_scale_audio_fails_the_technical_check(tools, tmp_path):
    cfg = Config(ROOT/"settings.example.toml")
    cfg.root = tmp_path
    cfg.ff("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=2,format=yuv420p", "-f", "lavfi", "-i",
           "aevalsrc='2*sin(2*PI*300*t)|2*sin(2*PI*300*t)':s=48000:d=2", "-c:v", "libx264", "-c:a", "aac",
           "-t", 2, tmp_path/"loud.mp4")

    class Cat:
        pass
    cat = Cat()
    cat.cfg = cfg
    data = dict(script=dict(aspect="16:9"), size=[320, 180], revision=1, edit="loud", shots=[shot(1, 0, 2000)])
    with pytest.raises(ScoutError, match="dBFS"):
        finish.qa(cat, data, tmp_path)
    assert (tmp_path/"qa.json").is_file()
