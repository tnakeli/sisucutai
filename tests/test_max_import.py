"""GoPro MAX inventory tests with a simulated native inspector and no media jobs."""
import json

import pytest

from sisucutai import inventory
from sisucutai.core import Catalog, Config, ROOT, ScoutError, digest


@pytest.fixture
def card(tmp_path, monkeypatch):
    cfg = Config(ROOT / "settings.example.toml")
    cfg.root = tmp_path / "data"
    cfg.tools["reframe360_max"] = "mock-max"
    monkeypatch.setattr(cfg, "render_id", lambda kind: "mock-build-1")
    cat = Catalog(cfg)
    folder = tmp_path / "card"
    folder.mkdir()
    source = folder / "GS000001.360"
    source.write_bytes(b"synthetic max")
    video = dict(codec_type="video", width=4096, height=1344, r_frame_rate="30000/1001",
                 time_base="1/90000", duration="834.200", nb_frames="25001")
    meta = dict(format={"duration": "835.0"}, streams=[
        dict(video, index=0), dict(index=1, codec_type="audio", channels=2),
        dict(index=3, codec_type="data", codec_tag_string="gpmd"),
        dict(video, index=5, duration="834.167", nb_frames="25000")])
    monkeypatch.setattr(cfg, "probe", lambda path: meta)
    result = dict(camera="GoPro MAX", frame_count=25000, frames_per_second=29.97,
                  seconds=834.17, shown_frames=[0])
    calls = []

    def run(args):
        executable, noun, verb, path, original, flag, index, out, sheet = args
        assert [executable, noun, verb] == ["mock-max", "recording", "inspect"]
        assert original == "--original"
        assert [flag, index, out] == ["--frames", 0, "-o"]
        assert path.suffix == ".360" and sheet.is_relative_to(cfg.root)
        calls.append(path)
        sheet.write_bytes(b"mock sheet")
        return json.dumps({"looked_at": str(path), **result}).encode()

    monkeypatch.setattr(inventory, "run", run)
    try:
        yield cat, source, result, calls
    finally:
        cat.db.close()


def test_max_pairs_one_original_without_sharing_legacy_probe(card, monkeypatch):
    cat, source, _, calls = card
    other = source.with_name("duplicate.360")
    other.write_bytes(source.read_bytes())
    source.with_suffix(".LRV").write_bytes(b"dual fisheye")
    other.with_suffix(".lrv").write_bytes(b"duplicate companion")
    sha = inventory.file_hash(source)
    cat.put("stream_v3", sha, {"spherical": True})

    def scan(**kwargs):
        return inventory.scan(cat, "p", roots=[source.parent], **kwargs)

    inv = scan()
    aid = "gopro_max-" + sha[:20]
    assert list(inv["assets"]) == [aid]
    a = inv["assets"][aid]
    assert a["range"] == [0, 834167] and a["paired_frames"] == 25000
    assert a["frame_rate"] == "30000/1001" and a["second_video_index"] == 5 and a["gravity_track"] == 3
    assert a["mapping"] == {"verified": True, "projection": "gopro_eac"}
    assert a["spherical"] and not a["equirect"] and "proxy" not in a
    assert inv["id"] == digest([(aid, a["range"], None)])
    assert not inv["summary"]["unresolved"] and inv["summary"]["duplicates"] == 1
    assert not inventory.import_questions(inv["assets"], {})
    assert scan()["id"] == inv["id"] and len(calls) == 1
    monkeypatch.setattr(cat.cfg, "render_id", lambda kind: "mock-build-2")
    assert scan()["id"] == inv["id"] and len(calls) == 2
    assert scan(verify=True)["id"] == inv["id"] and len(calls) == 3
    assert not list(cat.cfg.root.rglob("*.jpg"))


@pytest.mark.parametrize("suffix", [".LRV", ".lrv"])
def test_max_companion_is_optional_private_and_independent_of_original_probe(card, suffix):
    cat, source, _, calls = card
    sibling = source.with_suffix(suffix)

    def scan():
        return inventory.scan(cat, "p", roots=[source.parent])

    initial = scan()
    aid, = initial["assets"]
    assert "max_lrv" not in initial["assets"][aid]
    sibling.write_bytes(b"first companion")
    paired = scan()
    a = paired["assets"][aid]
    assert a["max_lrv"]["sha256"] == inventory.file_hash(sibling)
    assert a["max_lrv"]["path"] == str(sibling)
    assert "proxy" not in a and "max_lrv" not in paired["summary"]["coverage"][0]
    assert str(sibling) not in json.dumps(paired["summary"])
    sibling.write_bytes(b"replacement companion")
    replaced = scan()
    assert replaced["assets"][aid]["max_lrv"]["sha256"] != a["max_lrv"]["sha256"]
    sibling.unlink()
    absent = scan()
    assert "max_lrv" not in absent["assets"][aid]
    assert initial["id"] == paired["id"] == replaced["id"] == absent["id"]
    assert calls == [source]


def test_max_unreadable_lrv_does_not_disqualify_original(card, monkeypatch):
    cat, source, _, _ = card
    sibling = source.with_suffix(".LRV")
    sibling.write_bytes(b"broken")
    fingerprint = inventory.fingerprint

    def disallow_lrv(path):
        if path == sibling:
            raise PermissionError
        return fingerprint(path)

    monkeypatch.setattr(inventory, "fingerprint", disallow_lrv)
    result = inventory.scan(cat, "p", roots=[source.parent])
    a, = result["assets"].values()
    assert "max_lrv" not in a and not result["summary"]["unresolved"]


@pytest.mark.parametrize("change", [{"frame_count": 25001}, {"frames_per_second": 30}, {"seconds": None},
                                    {"looked_at": "other.360"}, {"camera": "Insta360 X4"}, {"shown_frames": []}])
def test_max_unverified_original_is_never_imported_as_flat(card, change):
    cat, source, result, _ = card
    result.update(change)
    inv = inventory.scan(cat, "p", roots=[source.parent])
    assert not inv["assets"] and len(inv["summary"]["unresolved"]) == 1
    assert str(source) not in str(inv["summary"])


def test_max_missing_tool_leaves_original_unresolved(card):
    cat, source, _, calls = card
    cat.cfg.tools["reframe360_max"] = None
    inv = inventory.scan(cat, "p", roots=[source.parent])
    assert not inv["assets"] and not calls
    assert "reframe360_max" in inv["summary"]["unresolved"][0]["reason"]


def test_max_pilot_and_unrelated_lrv(card, monkeypatch):
    cat, source, _, calls = card
    unrelated = source.parent / "other.lrv"
    unrelated.write_bytes(b"other")
    inventory.register(cat, "p", source.parent)
    monkeypatch.setattr("sisucutai.moments.update", lambda *args, **kwargs: {})
    with pytest.raises(ScoutError, match="native camera"):
        inventory.scan(cat, "p", {source.name: {"kind": "flat"}})
    summary = inventory.scan(cat, "p")
    assert len(calls) == 1 and summary["covered_ms"] == 600000
    assert summary["kinds"] == ["gopro_max"]
    assert [i["reason"] for i in summary["unresolved"]] == ["Orphan LRV."]
