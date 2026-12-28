"""Exercise provider changes against a MAX catalogue without decoding or sending images."""
from types import SimpleNamespace

import pytest

from sisucutai import adaptive, camera, claude, luna, providers, recap, recording_context, tracking
from sisucutai.core import ScoutError


@pytest.fixture
def max_project():
    asset = dict(asset_id="A", kind="gopro_max", sha256="original", range=[0, 4000], creation_time=None)
    records = {("roots", "p"): ["card"], ("vision_service", "p"): dict(service="claude", chosen=True)}
    cfg = SimpleNamespace(vision=dict(backend="auto", workers=1),
                          settings=dict(privacy=dict(allow_codex_images=True, allow_claude_images=False)))
    cat = SimpleNamespace(cfg=cfg, inventory=lambda project: dict(assets={"A": asset}),
                          get=lambda k, i, default=None: records.get((k, i), default),
                          put=lambda k, i, v: records.update({(k, i): v}))
    return cat, asset


def test_max_recap_requires_consent_for_the_selected_service(max_project, monkeypatch):
    cat, _ = max_project
    monkeypatch.setattr(providers, "ready", lambda: pytest.fail("The project already chose Claude"))
    monkeypatch.setattr(luna, "available", lambda: pytest.fail("Codex was not selected"))
    monkeypatch.setattr(claude, "available", lambda: True)
    monkeypatch.setattr(recap, "signals", lambda c, a: [dict(t=1000, burst=0, motion=0, db=None)])
    monkeypatch.setattr(recap, "projected", lambda *args: pytest.fail("Images requested before consent"))
    providers.resolve(cat, "p", work=True)
    with pytest.raises(ScoutError) as err:
        recap.recap(cat, "p")
    assert err.value.code == "CLAUDE_IMAGES_DISABLED"


def test_codex_reuses_haiku_results_only_for_the_same_max_projection(max_project, monkeypatch):
    cat, asset = max_project
    cat.cfg.vision["backend"] = "codex"
    times = [1000, 2000]
    saved = dict(model=claude.MODEL)
    cat.put("adaptive_complete", adaptive.completion(asset, claude.MODEL), True)
    cat.put("recap_batch", recap.batch_key(asset, times, claude.MODEL), saved)
    cat.put("recording_profile", recording_context.key(asset, claude.MODEL), saved)
    cat.put("tracking", tracking.cache_id(asset, "auto", claude.MODEL), saved)
    assert adaptive.complete(cat, asset)
    assert recap.saved_batch(cat, asset, times) == saved
    assert recording_context.saved(cat, asset)[1] == saved
    assert tracking.saved(cat, asset, "p") == saved

    raw = recap.signal_key(asset)
    monkeypatch.setattr(camera, "MAX_PROJECTION", "changed-world-reference")
    assert recap.signal_key(asset) == raw
    assert not adaptive.complete(cat, asset)
    assert recap.saved_batch(cat, asset, times) is None
    assert recording_context.saved(cat, asset)[1] is None
    assert tracking.saved(cat, asset, "p") is None
