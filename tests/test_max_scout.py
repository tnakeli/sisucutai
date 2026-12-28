from types import SimpleNamespace

from sisucutai import adaptive, camera, follow, library, luna, plan, recap, recording_context
from sisucutai import scout, tiered, tracking, viewpoint
from sisucutai.core import digest


def test_max_uses_spherical_analysis_and_camera_keys(monkeypatch):
    a = dict(kind="gopro_max", range=[0, 4000], width=4096, height=1344, audio=True)
    monkeypatch.setattr(luna, "invoke", lambda prompt, *args: prompt)
    assert luna.request([None], a["kind"], camera.VIEWS) == luna.request([None], "x4", camera.VIEWS)
    assert adaptive.combined_policy(a["kind"]) == adaptive.combined_policy("x4")
    assert viewpoint.schema(a["kind"], 1) == viewpoint.schema("x4", 1)
    assert recording_context.LAYOUT[a["kind"]] == recording_context.LAYOUT["x4"]
    assert recap.shape(a["kind"], 1) == recap.shape("x4", 1)

    hit = dict(asset_id="A", candidate_id="c", peak_ms=2000, score=1,
               tags=["ridge"], view="v4", alternatives=[])
    brief = dict(id="test", sections=[dict(name="View", seconds=2)])
    selection = dict(items=[hit], brief=brief, backend="mock")
    shot = plan.direct("p", "edit", selection, {"A": a})["shots"][0]
    assert shot["kind"] == "gopro_max" and "framing" not in shot
    assert [(k["t"], k["yaw"]) for k in camera.recording_times(shot)] == [(1, -90), (3, -90)]
    shot["guide"] = dict(box=[10, 20, 200, 300])
    assert follow.anchors(None, a, shot)[0]["view"] == "down"
    base = [dict(items=[dict(t=2000, view="v4")])]
    review = [dict(stage="verify", items=[dict(t=2000, view="v1", cue="ridge")])]
    result = tiered.combine(base, review, a["kind"])[0]["items"][0]
    assert result["view"] == "v4" and result["cue"] == "ridge"


def test_max_world_projection_isolates_visual_caches_only(monkeypatch):
    a = dict(kind="gopro_max", sha256="test", range=[0, 4000])
    engine = SimpleNamespace(key="test", inference_key=lambda views: "mock")

    def keys(asset):
        inv = dict(id="i", assets={"A": asset})
        return (library.cache_key(asset, engine), scout.sample_index_key("p", inv, engine),
                recap.batch_key(asset, [1000]), adaptive.signature(asset), recording_context.key(asset),
                tracking.cache_id(asset, "auto"))

    others = [dict(a, kind=kind) for kind in ("x4", "equirect", "flat")]
    previous = list(map(keys, others))
    current = keys(a)
    override = tracking.option_key("p", a)
    raw = digest(recap.VERSION, a["sha256"], None, a["range"], recap.STEP)
    assert recap.signal_key(a) == raw and recap.visual_key(a) != raw
    monkeypatch.setattr(camera, "MAX_PROJECTION", "max-eac-level-2")
    assert all(x != y for x, y in zip(current, keys(a), strict=True))
    assert list(map(keys, others)) == previous
    assert tracking.option_key("p", a) == override and recap.signal_key(a) == raw
    assert tracking.legacy(None, a, "auto") is None


def test_max_signal_measurements_include_both_strips_without_projection():
    a = dict(kind="gopro_max", video_index=0, second_video_index=5, path="test.360",
             range=[0, 1000], audio=None, sha256="test")
    calls = []

    def decode(*args):
        graph = args[args.index("-filter_complex")+1]
        assert "[0:0][0:5]vstack=shortest=1" in graph
        calls.append(graph)
        return bytes(5 * (48*27 if "48:27" in graph else 128*64))

    cat = SimpleNamespace(get=lambda *args: None, put=lambda *args: None, cfg=SimpleNamespace(ff=decode))
    assert len(scout.measures(cat, a)) == len(recap.signals(cat, a)) == 5
    assert len(calls) == 2
