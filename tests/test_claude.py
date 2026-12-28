"""Offline checks for Haiku requests, the choice of service and switching between services."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import uuid

import numpy as np
from PIL import Image
import pytest

from sisucutai import (adaptive, camera, claude, cli, luna, luna_worker, providers, recap, recording_context, story,
                       scout, tiered, tracking, viewpoint, vision)
from sisucutai import library as dense
from sisucutai.core import Catalog, Config, ROOT, ScoutError

SHAPE = story.structure(word=story.TEXT)


def reply(data=None, *, session="s", model=claude.MODEL, tools=("StructuredOutput",), **result):
    events = [dict(type="system", subtype="init", tools=list(tools)),
              dict(type="assistant", message=dict(model=model, content=[
                  dict(type="tool_use", name="StructuredOutput", input=data)])),
              dict(type="rate_limit_event", rate_limit_info=dict(status="allowed")),
              dict(type="result", subtype="success", is_error=False, session_id=session, usage=dict(
                  input_tokens=2, cache_creation_input_tokens=30, cache_read_input_tokens=10, output_tokens=7,
                  output_tokens_details=dict(thinking_tokens=4))) | ({} if data is None else dict(structured_output=data)) | result]
    return "\n".join(map(json.dumps, events))


def test_request_boundary_and_resume(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_DEFAULT_MODEL", "CLAUDE_CODE_SESSION_ID", "CLAUDECODE"):
        monkeypatch.setenv(name, "unused")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "kept")
    monkeypatch.setattr(claude, "executable", lambda: "claude.exe")
    calls = []

    def run(args, **kw):
        assert not {"ANTHROPIC_API_KEY", "ANTHROPIC_DEFAULT_MODEL", "CLAUDE_CODE_SESSION_ID", "CLAUDECODE"} & set(kw["env"])
        assert kw["env"]["CLAUDE_CONFIG_DIR"] == "kept"
        assert args[args.index("--model")+1] == "claude-haiku-5-5" and args[args.index("--tools")+1] == ""
        assert {"--safe-mode", "--strict-mcp-config", "--disable-slash-commands"} <= set(args)
        assert "--continue" not in args and not list(Path(kw["cwd"]).iterdir())
        first, one, second, two, text = json.loads(kw["input"])["message"]["content"]
        assert first["text"] == "Slot 1:" and second["text"] == "Slot 2:" and text["text"] == "look"
        assert one["type"] == two["type"] == "image" and "private" not in kw["input"]
        calls.append(args)
        flag = next((f for f in ("--session-id", "--resume") if f in args), None)
        return subprocess.CompletedProcess(args, 0, stdout=reply(
            dict(word="ok"), session=args[args.index(flag)+1] if flag else "temporary"))

    monkeypatch.setattr(claude.subprocess, "run", run)
    sample = Image.new("RGB", (32, 32))
    sample.info["comment"] = b"private"
    worker = claude.Worker()
    data, usage = worker.invoke("look", SHAPE, [sample, sample], thread="", effort="medium")
    assert data == dict(word="ok") and usage["input_tokens"] == 42 and usage["cached_input_tokens"] == 10
    assert usage["transport"] == claude.TRANSPORT and usage["reasoning_output_tokens"] == 4
    worker.invoke("look", SHAPE, [sample]*2, thread=usage["thread_id"], effort="high")
    assert calls[1][calls[1].index("--resume")+1] == usage["thread_id"]
    _, stats = claude.invoke("look", SHAPE, [sample]*2)
    assert "--no-session-persistence" in calls[2] and "thread_id" not in stats
    _, again = worker.invoke("look", SHAPE, [sample]*2, thread=usage["thread_id"], effort="low", restart=True)
    assert calls[3][calls[3].index("--session-id")+1] == again["thread_id"] != usage["thread_id"]
    assert again["replaces"] == usage["thread_id"] and "replaces" not in usage
    with pytest.raises(ScoutError, match="thread ID"):
        worker.invoke("look", SHAPE, [sample], thread="latest", effort="low")
    with pytest.raises(ScoutError, match="reduced images"):
        worker.invoke("look", SHAPE, [Image.new("RGB", (769, 10))], thread="", effort="low")
    with pytest.raises(ScoutError):
        worker.invoke("look", SHAPE, [], thread="", effort="low")


@pytest.mark.parametrize("output, code, expected", [
    (reply(is_error=True, api_error_status=429, result="private account text"), 1, "CLAUDE_LIMIT"),
    (reply(is_error=True, api_error_status=404, result="private account text"), 1, "CLAUDE_FAILED"),
    (reply(is_error=True, startup_failure_reason="resume_target_not_found"), 1, "CLAUDE_HISTORY"),
    ("", 1, "CLAUDE_FAILED"),
    (reply(is_error=True, subtype="error_max_structured_output_retries"), 1, "CLAUDE_RESPONSE"),
    (reply(result="I could not do that"), 0, "CLAUDE_RESPONSE"),
    (reply(dict(word=3)), 0, "CLAUDE_RESPONSE"),
    ("not json", 0, "CLAUDE_RESPONSE"),
    (reply(dict(word="ok"), model="claude-other"), 0, "CLAUDE_MODEL"),
    (reply(dict(word="ok"), tools=["StructuredOutput", "Bash"]), 0, "CLAUDE_TOOL"),
    (reply(dict(word="ok"), session="another"), 0, "CLAUDE_THREAD"),
])
def test_failures_are_named_without_model_text(output, code, expected):
    with pytest.raises(ScoutError) as err:
        claude.decode(output, code, SHAPE, "s")
    assert err.value.code == expected and "private" not in str(err.value)
    # A limit, a changed model or an unexpected tool must stop the run instead of repeating it.
    assert (expected in providers.RETRY) == (expected in ("CLAUDE_FAILED", "CLAUDE_RESPONSE"))


def test_sign_in_needs_the_subscription(monkeypatch):
    monkeypatch.setattr(claude, "executable", lambda: "claude.exe")
    status = {}
    monkeypatch.setattr(claude.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=json.dumps(status)))
    assert not claude.available()
    status.update(loggedIn=True, authMethod="api_key")
    assert not claude.available()
    status.update(authMethod="claude.ai")
    assert claude.available()
    monkeypatch.setattr(claude, "executable", lambda: None)
    assert not claude.available()


def test_one_schema_serves_every_batch_and_the_count_is_still_checked():
    for build in (adaptive.conversation_schema, lambda kind, n: tiered.camera_schema(n), viewpoint.schema):
        shapes = [build("x4", n) for n in (1, 7, luna.LIMIT)]
        assert len({json.dumps(claude.outline(s)) for s in shapes}) == 1
        assert "maxLength" not in json.dumps(claude.outline(shapes[0]))
        assert next(iter(claude.outline(shapes[0])["properties"])) == "items"
        assert [s["properties"]["items"]["minItems"] for s in shapes] == [1, 7, luna.LIMIT]
    assert claude.outline(SHAPE)["properties"]["word"]["description"] == "At most 240 characters."
    row = dict(slot=1, mount="ski", view="v1", subject="rider", box=[0]*4, confidence=.9)
    with pytest.raises(ScoutError) as err:
        claude.decode(reply(dict(summary="One of two", items=[row])), 0, tiered.camera_schema(2))
    assert err.value.code == "CLAUDE_RESPONSE"


def test_long_text_and_extra_keys_do_not_reject_an_answer():
    shape = tiered.camera_schema(1)
    row = dict(slot=1, mount="ski", view="v1", subject="rider "*60, box=[0]*4, confidence=.9, framing_confidence=.8)
    text = "The rider turns. " * 13 + "Then the snow covers the lens completely"
    data, _ = claude.decode(reply(dict(summary=text, items=[row])), 0, shape)
    assert data["summary"] == ("The rider turns. " * 13).strip() and "framing_confidence" not in data["items"][0]
    assert len(data["items"][0]["subject"]) <= 240 and data["items"][0]["subject"].endswith("rider…")
    # A wrong value is still an error.
    for wrong in (dict(row, view="v9"), dict(row, box=[0]*3), {k: v for k, v in row.items() if k != "mount"}):
        with pytest.raises(ScoutError):
            claude.decode(reply(dict(summary="ok", items=[wrong])), 0, shape)


def test_haiku_measures_pixels_and_codex_keeps_its_wording_and_keys():
    for text in (adaptive.PROMPT, tiered.CAMERA):
        assert tiered.wording(text, luna.MODEL) == text
        assert "pixels of the whole" in tiered.wording(text, claude.MODEL).replace("\n", " ")
        assert "0..1000" not in tiered.wording(text, claude.MODEL)
    assert viewpoint.wording(luna.MODEL) == viewpoint.PROMPT
    pixels = viewpoint.wording(claude.MODEL)
    assert "absolute pixels" in pixels and "fractions" not in pixels and "0.5" not in pixels
    # Only Haiku gets the definitions of labels and values. Its context samples use the same labels.
    assert adaptive.instructions(luna.MODEL) == adaptive.PROMPT
    assert adaptive.instructions(claude.MODEL).endswith(tiered.LABELS+tiered.VALUES)
    assert recording_context.instructions(luna_worker.ASTRA) == recording_context.PROMPT
    assert recording_context.instructions(claude.MODEL).endswith(tiered.LABELS)
    a = dict(kind="x4", sha256="a", range=[0, 1000])
    for key in (adaptive.signature, adaptive.independent_signature, recording_context.key, viewpoint.key):
        assert key(a) != key(a, claude.MODEL)
    assert adaptive.combined_policy("x4") != adaptive.combined_policy("x4", claude.MODEL)


def painted(image):
    """Ignore the labels, which have other colours."""
    ys, xs = np.nonzero((np.asarray(image) == (255, 0, 0)).all(2))
    return [int(v) for v in (xs.min(), ys.min(), xs.max()+1, ys.max()+1)]


@pytest.mark.parametrize("tile", range(4))
def test_position_decides_the_view(tile):
    """Find a painted target in the sheets that the model really sees."""
    left, top = tile%2*320, tile//2*180
    plain = Image.new("RGB", (640, 680))
    plain.paste((255, 0, 0), (left+80, top+45, left+240, top+90))
    neighbour = f"v{(tile ^ 1)+1}"
    for image in (plain, tiered.sheet(plain)):
        for named in (f"v{tile+1}", neighbour):
            assert tiered.local_box(painted(image), named, image.size) == (f"v{tile+1}", [250, 250, 750, 500])
    views = [Image.new("RGB", (384, 216)) for _ in range(4)]
    views[tile].paste((255, 0, 0), (96, 54, 97, 55))
    sheet = camera.mosaic(views, list(camera.VIEWS), 2, (384, 216))
    x, y, *_ = painted(sheet)
    item = dict(view=neighbour, x=x, y=y, target_confidence=.9)
    assert viewpoint.local_point(item, sheet.size) == dict(view=f"v{tile+1}", x=.25, y=.25, target_confidence=.9)


def test_positions_outside_the_views_are_not_targets():
    assert tiered.local_box([0]*4, "v2", (648, 736)) == ("v2", [0]*4)
    # The downward panel, the gap between tiles and an empty area.
    for box in ([200, 450, 400, 700], [320, 100, 328, 120], [100, 100, 100, 100]):
        assert tiered.local_box(box, "v2", (648, 736)) == ("v2", [0]*4)
    # A box that reaches over its view is cut at the edge.
    assert tiered.local_box([160, 28, 326, 208], "v1", (648, 736)) == ("v1", [500, 0, 1000, 1000])
    assert tiered.local_box([192, 108, 384, 216], "flat", (768, 432)) == ("flat", [250, 250, 500, 500])
    lost = dict(view=None, x=.5, y=.5, target_confidence=0)
    for item in (dict(view=None, x=0, y=0), dict(view="v1", x=384, y=600), dict(view="v1", x=10, y=5)):
        assert viewpoint.local_point(dict(item, target_confidence=.9), (768, 720)) == lost
    assert viewpoint.local_point(dict(view="flat", x=384, y=108, target_confidence=.9), (768, 432)) == dict(
        view="flat", x=.5, y=.25, target_confidence=.9)


def test_batches_share_validation_and_keep_separate_keys(monkeypatch):
    cat = SimpleNamespace(cfg=SimpleNamespace(vision=dict(workers=1, backend="claude"),
                                              settings=dict(privacy=dict(allow_claude_images=False))))
    engine = providers.service(cat.cfg).engine(cat)
    assert engine.key != luna.Luna(cat).key and engine.model_id == claude.MODEL
    items = [dict(vision.fixture(0, ["flat"]), slot=i) for i in (2, 1)]
    monkeypatch.setattr(claude, "request", lambda prompt, shape, images, **kw: (dict(items=items), dict(count=2)))
    monkeypatch.setattr(luna, "invoke", lambda *a, **k: pytest.fail("Codex must not see these images"))
    result, _ = engine.bind(luna.request)([Image.new("RGB", (8, 8))]*2, "flat", ["flat"])
    assert result == [vision.fixture(0, ["flat"])]*2
    with pytest.raises(ScoutError) as err:
        engine.check()
    assert err.value.code == "CLAUDE_IMAGES_DISABLED"


@pytest.fixture
def library(tmp_path, monkeypatch):
    cfg = Config(ROOT/"settings.example.toml")
    assert cfg.vision["backend"] == "auto" and cfg.settings["privacy"]["allow_claude_images"] is False
    cfg.root = tmp_path/"data"
    cfg.vision.update(workers=1, retry_limit=0)
    cat = Catalog(cfg)
    assets = {i: dict(asset_id=i, kind="flat", sha256=i, duration_ms=52000, range=[0, 52000], creation_time=None)
              for i in ("a", "b")}
    cat.put("manifest", "p", dict(id="M", assets=assets))
    for category, value in (("roots", ["example"]), ("source", "example")):
        cat.put(category, "p", value)
    monkeypatch.setattr(Catalog, "check_media", lambda *a: None)
    monkeypatch.setattr(camera, "presentation", lambda *a: [[i, i] for i in range(0, 52000, 40)])
    monkeypatch.setattr(recap, "signals", lambda *a: [])
    monkeypatch.setattr(recap, "projected", lambda c, a, ts: [Image.new("RGB", (32, 16)) for _ in ts])
    for engine in (luna.Luna, claude.Haiku):
        monkeypatch.setattr(engine, "check", lambda self: None)
    try:
        yield cat, assets
    finally:
        cat.db.close()


def signed_in(monkeypatch, *names, claude_code=True):
    monkeypatch.setattr(luna, "available", lambda: "codex" in names)
    monkeypatch.setattr(claude, "available", lambda: "claude" in names)
    if claude_code:
        monkeypatch.setenv("CLAUDECODE", "1")
    else:
        monkeypatch.delenv("CLAUDECODE", raising=False)


def test_only_ask_when_claude_directs_and_both_are_signed_in(library, monkeypatch):
    cat, _ = library

    def pick(project="p", work=True):
        cat.cfg.vision["backend"] = "auto"
        providers.resolve(cat, project, work=work)
        return cat.cfg.vision["backend"]

    signed_in(monkeypatch, "claude")
    assert pick() == "claude"
    # Codex appears later. An automatic choice does not answer the question.
    signed_in(monkeypatch, "claude", "codex")
    with pytest.raises(ScoutError) as err:
        pick()
    assert err.value.code == "VISION_CHOICE" and "--use claude" in err.value.hint
    assert pick(work=False) == "claude"
    cat.cfg.vision["backend"] = "auto"
    assert "Codex" in providers.import_note(cat, "p")["vision_question"]["question"]
    info = providers.command(cat, "p", "codex")
    assert info["chosen"] and info["service"] == "codex" and "vision_question" not in info
    monkeypatch.setattr(luna, "available", lambda: pytest.fail("The answer is already saved"))
    assert pick() == "codex"
    signed_in(monkeypatch, "claude", "codex")
    cat.cfg.vision["backend"] = "auto"
    assert "vision_question" in providers.command(cat, "p", "ask")
    # A saved answer is never replaced silently, even when that service is signed out.
    providers.command(cat, "p", "claude")
    signed_in(monkeypatch, "codex")
    assert pick() == "claude"
    # Codex keeps its earlier default outside Claude Code.
    signed_in(monkeypatch, "claude", "codex", claude_code=False)
    assert pick("other") == "codex"
    signed_in(monkeypatch)
    assert pick("empty") == "codex" and not cat.get("vision_service", "empty")
    cat.cfg.vision["backend"] = "codex"
    with pytest.raises(ScoutError, match="fixed"):
        providers.command(cat, "p", "claude")


def test_automatic_service_tracks_sign_ins_until_the_editor_chooses(library, monkeypatch):
    cat, _ = library
    signed_in(monkeypatch, "claude", claude_code=False)
    assert providers.command(cat, "p")["service"] == "claude"
    signed_in(monkeypatch, "claude", "codex", claude_code=False)
    providers.resolve(cat, "p", work=True)
    assert cat.cfg.vision["backend"] == "codex"
    cat.cfg.vision["backend"] = "auto"
    assert providers.command(cat, "p", "claude")["chosen"]
    assert providers.command(cat, "p")["service"] == "claude"
    assert providers.command(cat, "p", "ask")["service"] == "codex"


def test_pilot_refinement_asks_before_image_work(library, monkeypatch):
    cat, _ = library
    signed_in(monkeypatch, "claude", "codex")
    cat.put("roots", "p", [])
    monkeypatch.setattr(scout, "select", lambda *args: args[-1])
    args = ["select", "--project", "p", "--edit", "demo", "--brief", "test"]
    with pytest.raises(ScoutError) as err:
        cli.dispatch(cat, cli.parser().parse_args([*args, "--refine"]))
    assert err.value.code == "VISION_CHOICE"
    assert cli.dispatch(cat, cli.parser().parse_args(args)) is False


def test_command_line_stops_before_any_image(library, monkeypatch):
    cat, _ = library
    signed_in(monkeypatch, "claude", "codex")
    monkeypatch.setattr(adaptive, "observe", lambda *a: pytest.fail("Ask first"))
    args = cli.parser().parse_args(["analyze", "--library", "--recap", "--project", "p"])
    with pytest.raises(ScoutError) as err:
        cli.dispatch(cat, args)
    assert err.value.code == "VISION_CHOICE"
    answer = cli.dispatch(cat, cli.parser().parse_args(["vision", "--project", "p", "--use", "claude"]))
    assert answer["services"]["claude"] == dict(model=claude.MODEL, signed_in=True, images_allowed=False)


def install(monkeypatch, worker, log):
    """Answer every turn from the prompt's own schema and record who was asked."""
    threads = {}

    def infer(self, prompt, shape, images, *, thread, effort, model=None):
        log.append((worker.visual_model, model or worker.visual_model, thread, effort, len(images)))
        usage = dict(input_tokens=20, cached_input_tokens=5, output_tokens=4, effort=effort, transport="test")
        if "recording_summary" not in shape["properties"]:
            assert thread is None and len(images) == 5
            return dict(items=[dict(slot=i+1, mount="helmet", mount_confidence=.9, activity="cycling",
                                    activity_confidence=.9, setting="trail", setting_confidence=.9, changed=[],
                                    evidence="bars") for i in range(5)]), usage
        # The first turn starts a conversation. Later turns of that recording continue it.
        if not thread:
            thread = str(uuid.uuid4())
            threads[thread] = 0
        assert thread in threads
        row = dict(mount="helmet", view="flat", subject="rider", box=[20, 40, 230, 610], confidence=.9,
                   activity="cycling", setting="trail", visibility=.8, spray=0, depth=0, value=4, cue="turn", tags=["bike"])
        if effort != "high":
            row["framing_confidence"] = .8
        return dict(items=[dict(row, slot=i+1) for i in range(len(images))], summary="Batch",
                    recording_summary=worker.visual_model), dict(usage, thread_id=thread)

    monkeypatch.setattr(worker, "invoke", infer)


def test_switch_reuses_everything_and_sends_only_missing_work(library, monkeypatch):
    cat, assets = library
    log = []
    install(monkeypatch, luna_worker.Worker, log)
    install(monkeypatch, claude.Worker, log)
    cat.cfg.vision["backend"] = "codex"
    first = adaptive.analyze(cat, "p", limit=1)
    assert first["service"] == "codex" and first["general_ready"] == 1 and first["astra_calls"] == 1
    assert {entry[0] for entry in log} == {luna.MODEL} and {e[3] for e in log if e[2] is not None} == {"medium"}
    before = adaptive.items(cat, assets["a"])

    log.clear()
    cat.cfg.vision["backend"] = "claude"
    second = adaptive.analyze(cat, "p")
    assert second["service"] == "claude" and second["model"] == claude.MODEL and second["general_ready"] == 2
    # Only the unfinished recording was sent, including its sparse context samples.
    assert {entry[:2] for entry in log} == {(claude.MODEL, claude.MODEL)} and log[0][2] is None
    assert {e[3] for e in log if e[2] is not None} == {"low"} and second["base_effort"] == "low"
    assert adaptive.items(cat, assets["a"]) == before
    assert not adaptive.history(cat, assets["a"], claude.MODEL)
    turns = adaptive.history(cat, assets["b"], claude.MODEL)
    assert turns and all(b["model"] == claude.MODEL for b in turns)
    assert cat.get("recording_profile", recording_context.key(assets["b"], claude.MODEL))["model"] == claude.MODEL
    stats = recap.overview(recap.report(cat, "p"))
    assert stats["images_by_model"] == {luna.MODEL: len(before), claude.MODEL: len(adaptive.items(cat, assets["b"]))}

    # A targeted window adds samples through the current service without reopening the recording.
    log.clear()
    window = adaptive.analyze(cat, "p", asset="a", start=0, end=1000)
    assert window["general_ready"] == 2 and [entry[2] for entry in log] == [""]
    mixed = next(v for v in recap.report(cat, "p")["videos"] if v["asset_id"] == "a")
    assert mixed["recording_summary"] == luna.MODEL and mixed["conversation_turns"] > 1
    times = [s["t"] for s in adaptive.items(cat, assets["a"])]
    assert len(times) == len(set(times)) > len(before)

    log.clear()
    for backend in ("codex", "claude"):
        cat.cfg.vision["backend"] = backend
        assert adaptive.analyze(cat, "p")["calls"] == 0
        assert adaptive.analyze(cat, "p", asset="a", start=0, end=1000)["calls"] == 0
    assert not log


@pytest.mark.parametrize("code", ["CLAUDE_HISTORY", "CLAUDE_RESPONSE"])
def test_lost_or_confused_conversation_starts_again_with_its_summary(library, monkeypatch, code):
    """Claude Code removes old sessions, and a rejected answer would stay in the conversation."""
    cat, assets = library
    log, prompts = [], []
    install(monkeypatch, claude.Worker, log)
    cat.cfg.vision["backend"] = "claude"
    adaptive.analyze(cat, "p", asset="a")
    thread = cat.get("adaptive_thread", adaptive.signature(assets["a"], claude.MODEL))
    before = adaptive.items(cat, assets["a"])
    answer = claude.Worker.invoke

    def gone(self, prompt, shape, images, *, thread, effort, model=None, restart=False):
        prompts.append((restart, prompt))
        if not restart and len(prompts) == 1:
            raise ScoutError(code, "Gone")
        data, usage = answer(self, prompt, shape, images, thread="" if restart else thread, effort=effort)
        return data, usage | (dict(replaces=thread) if restart else {})

    monkeypatch.setattr(claude.Worker, "invoke", gone)
    result = adaptive.analyze(cat, "p", asset="a", start=0, end=1000)
    assert result["retries"] == 0 and [restart for restart, _ in prompts] == [False, True]
    assert prompts[1][1].endswith(f"Saved summary: {claude.MODEL}\n")
    fresh = cat.get("adaptive_thread", adaptive.signature(assets["a"], claude.MODEL))
    assert fresh != thread and cat.get("adaptive_owner", fresh) == cat.get("adaptive_owner", thread)
    assert "replaces" not in json.dumps(adaptive.history(cat, assets["a"], claude.MODEL))
    # The new conversation continues normally.
    monkeypatch.setattr(claude.Worker, "invoke", answer)
    assert adaptive.analyze(cat, "p", asset="a", start=3000, end=4000)["calls"] > 0
    assert cat.get("adaptive_thread", adaptive.signature(assets["a"], claude.MODEL)) == fresh
    after = adaptive.items(cat, assets["a"])
    assert len(after) > len(before) and all(s in after for s in before)


def test_switch_finishes_a_paused_recording(library, monkeypatch):
    cat, assets = library
    log = []
    install(monkeypatch, luna_worker.Worker, log)
    install(monkeypatch, claude.Worker, log)
    a = assets["a"]
    answer = luna_worker.Worker.invoke

    def pause_after_first(self, *args, **kw):
        if kw["thread"] == "":
            other = Catalog(cat.cfg)
            other.put("pause", "p", True)
            other.db.close()
        return answer(self, *args, **kw)

    monkeypatch.setattr(luna_worker.Worker, "invoke", pause_after_first)
    cat.cfg.vision["backend"] = "codex"
    assert adaptive.analyze(cat, "p", asset="a")["paused"]
    done = {s["t"] for s in adaptive.items(cat, a)}
    assert len(done) == 12 and not adaptive.complete(cat, a)
    log.clear()
    cat.cfg.vision["backend"] = "claude"
    result = adaptive.analyze(cat, "p", asset="a")
    # The Codex profile and its 12 samples stay. Haiku sees only the remaining frame.
    assert result["general_ready"] == 1 and result["astra_calls"] == 0
    assert [(entry[0], entry[2], entry[4]) for entry in log] == [(claude.MODEL, "", 1)]
    assert done < {s["t"] for s in adaptive.items(cat, a)}


def test_event_review_from_one_service_covers_samples_of_the_other(library, monkeypatch):
    cat, assets = library
    log = []
    install(monkeypatch, claude.Worker, log)
    a = assets["a"]
    thread = str(uuid.uuid4())
    clock = camera.presentation(cat, a)
    times = [camera.nearest(clock, t)[0] for t in adaptive.coarse([], 0, 52000, [])]
    for i in range(0, len(times), 12):
        group = times[i:i+12]
        rows = [dict(slot=n+1, mount="ski", view="flat", subject="rider", box=[0]*4, confidence=.9, activity="skiing",
                     setting="snow", visibility=.1 if t == times[3] else .8, spray=0, depth=0, value=3, cue="run",
                     tags=[], framing_confidence=.9) for n, t in enumerate(group)]
        adaptive._save_turn(cat, adaptive.signature(a), "a", "coarse", group, dict(
            items=rows, summary="Batch", recording_summary="Luna", usage=dict(
                thread_id=thread, input_tokens=1, cached_input_tokens=0, output_tokens=1)), thread if i else "")
    cat.cfg.vision.update(backend="claude", astra_context=False)
    assert adaptive.analyze(cat, "p", asset="a")["general_ready"] == 1
    assert [entry[3] for entry in log] == ["high"]
    row = next(s for s in adaptive.items(cat, a) if s["t"] == times[3])
    assert row["visibility"] == .8 and row["verified_by"] == "high" and row["mount"] == "ski"
    review = adaptive.history(cat, a, claude.MODEL)[0]
    assert review["review"] == tiered.review_version("verify", claude.MODEL) != tiered.review_version("verify")
    assert adaptive.analyze(cat, "p", asset="a")["calls"] == 0


def test_dense_and_legacy_results_stay_ready_after_a_switch(library):
    cat, assets = library
    a, times = assets["a"], [1000, 2000]
    cat.cfg.vision["backend"] = "claude"
    codex, haiku = luna.Luna(cat), claude.Haiku(cat)
    assert dense.saved_key(cat, a, haiku) == dense.cache_key(a, haiku)
    assert recap.saved_batch(cat, a, times) is None and tracking.stored(cat, a, "auto") is None
    cat.put("analysis", dense.cache_key(a, codex), dict(summary={}))
    cat.put("recap_batch", recap.batch_key(a, times), dict(summary="Luna"))
    cat.put("tracking", tracking.cache_id(a, "auto"), dict(model=luna.MODEL))
    assert dense.saved_key(cat, a, haiku) == dense.cache_key(a, codex)
    assert recap.saved_batch(cat, a, times)["summary"] == "Luna"
    assert tracking.saved(cat, a, "p")["model"] == luna.MODEL and tracking.current(cat, a, "p")
    # The current service's own result comes first.
    cat.put("tracking", tracking.cache_id(a, "auto", claude.MODEL), dict(model=claude.MODEL))
    assert tracking.saved(cat, a, "p")["model"] == claude.MODEL


def test_saved_edits_stay_open_after_a_switch():
    assert providers.compatible("codex", "claude") and providers.compatible("claude", "auto")
    assert not providers.compatible("mock", "claude") and not providers.compatible("codex", "ollama")
    assert providers.compatible("mock", "mock")
