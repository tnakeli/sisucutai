"""Sample placement, action and target independently of the original event labels."""
import math

from PIL import Image

from . import camera, luna, story
from .core import ROOT, digest, require

MOUNTS = ("helmet", "chest", "ski", "selfie", "backpack", "handlebar", "vehicle",
          "table", "tripod", "handheld", "observer", "other", "unknown")
SITUATIONS = ("snow_run", "moving", "interaction", "detail", "other")
INTENTS = ("route", "equipment", "follow", "full_body", "people", "detail", "action", "scene")
PROMPT = (ROOT / "templates/viewpoint-prompt.txt").read_text(encoding="utf-8-sig")
ANGLES = dict(camera.VIEWS, down=dict(yaw=0, pitch=-90, roll=0, fov=286))
LAYOUT = {
    "x4": ("Each sheet shows ONE instant. The first two rows are v1, v2, v3, v4 in reading order. "
           "Their centres face world yaw 0, 90, 180 and -90 degrees. The bottom panel is an "
           "overhead fisheye with ground directly below at its centre and v1 towards its top. "
           "Use it for placement only. Pick a target in v1, v2, v3 or v4."),
    "flat": ("Each image is an upright, ordinary frame called flat. The camera cannot look outside "
             "this rectangle. Describe the composition as filmed."),
}
LAYOUT["gopro_max"] = LAYOUT["equirect"] = LAYOUT["x4"]
UNIT = dict(type="number", minimum=0, maximum=1)
TAG = dict(type="string", pattern="^[a-z][a-z0-9_]{0,47}$")


def schema(kind, count):
    item = story.structure(
        slot=dict(type="integer", minimum=1, maximum=count),
        mount=dict(type="string", enum=list(MOUNTS)), placement=story.TEXT, mount_confidence=UNIT,
        situation=dict(type="string", enum=list(SITUATIONS)), activity=TAG, setting=TAG,
        intent=dict(type="string", enum=list(INTENTS)), target=story.TEXT,
        view=dict(type=["string", "null"], enum=[*camera.view_map({"kind": kind}), None]),
        x=UNIT, y=UNIT, target_confidence=UNIT, evidence=story.TEXT)
    return story.structure(items=dict(type="array", minItems=count, maxItems=count, items=item))


def key(a):
    kind = a["kind"]
    base = digest("perspective-2s-v1", kind, a["sha256"], a.get("proxy", {}).get("sha256"),
                  a["range"], luna.MODEL, luna.EFFORT, PROMPT, LAYOUT[kind], ANGLES,
                  schema(kind, luna.LIMIT))
    return camera.projection_key(a, base)


def request(images, kind, views):
    n = len(images)
    require(1 <= n <= luna.LIMIT, "Invalid viewpoint batch.")
    data, stats = luna.invoke(PROMPT.format(count=n, layout=LAYOUT[kind]), schema(kind, n), images)
    items = sorted(data["items"], key=lambda item: item["slot"])
    for slot, item in enumerate(items, 1):
        require(item.pop("slot") == slot and all(math.isfinite(item[k]) for k in (
            "x", "y", "mount_confidence", "target_confidence")), "Invalid viewpoint sample.",
            "Resume camera analysis.", "CODEX_RESPONSE")
    return items, stats


def sheets(cfg, a, samples):
    if a["kind"] == "flat":
        return list(camera.extract(cfg, a, samples))
    panels = camera.project(cfg, a, [t for t, _ in samples], ANGLES, angles=ANGLES)
    result = []
    for t, _ in samples:
        views = panels[t]
        top = camera.mosaic([views[v] for v in camera.VIEWS], list(camera.VIEWS), 2, (384, 216))
        down = camera.mosaic([views["down"]], ["Down / placement"], 1, (384, 216))
        image = Image.new("RGB", (768, 720), "#101c24")
        image.paste(top)
        image.paste(down, (192, 480))
        result.append(image)
    return result


# Framing priorities apply to the visible activity. A stationary camera wearer
# may be watching somebody else, eating or examining an object.
TRAVEL = {"helmet": "route", "chest": "route", "handlebar": "route", "vehicle": "route",
          "ski": "equipment", "backpack": "follow", "selfie": "full_body"}


def decide(item, override="auto"):
    known = override != "auto" or item["mount_confidence"] >= .70
    mount = override if override != "auto" else item["mount"] if known else "unknown"
    situation, intent = item["situation"], item["intent"]
    moving = situation in ("moving", "snow_run")
    words = set(item["activity"].split("_"))
    handling = bool(words & {"adjusting", "positioning", "mounting", "removing", "repositioning"}
                    and words & {"helmet", "camera", "lens", "mount"})
    if handling or situation == "detail" or (situation == "interaction" and intent == "detail"):
        mode = "detail"
    elif situation == "interaction":
        mode = "people"
    elif moving and mount in TRAVEL:
        mode = TRAVEL[mount]
    elif intent in ("people", "action", "detail", "scene") or (moving and mount not in ("observer", "tripod", "table")):
        mode = intent
    else:
        mode = "scene"
    if mode == "route" and situation == "snow_run":
        mode = "descent"

    signal = None
    if mode in ("descent", "route", "equipment", "follow") and known and mount != "unknown":
        signal = "flow"
    if mode == "full_body" and situation == "snow_run" and mount == "selfie":
        signal = "skier"
    return dict(item, inferred_mount=item["mount"], mount=mount, mode=mode, signal=signal, handling=handling,
                overridden=override != "auto")


def target_aim(item, *, stereographic=False):
    """Unproject the target centre using the same optics as the selected tile."""
    if item["view"] not in camera.VIEWS or item["target_confidence"] < .60:
        return None
    view = camera.VIEWS[item["view"]]
    dx = 2*item["x"]-1
    dy = (1-2*item["y"])*9/16
    if item["mode"] == "action":
        # A passing subject can cross most of a tile between samples. Retain lead room.
        dx *= .6
        dy *= .6
    radius = max(1e-8, math.hypot(dx, dy))
    curve = 2 if stereographic else 1 + (view["fov"]-100)/100
    angle = curve * math.atan(radius * math.tan(math.radians(view["fov"]/2/curve)))
    side, up = dx/radius*math.sin(angle), dy/radius*math.sin(angle)
    tilt = math.radians(view["pitch"])
    front = math.cos(tilt)*math.cos(angle) - math.sin(tilt)*up
    yaw = view["yaw"] + math.degrees(math.atan2(side, front))
    pitch = math.degrees(math.asin(math.sin(tilt)*math.cos(angle) + math.cos(tilt)*up))
    mode = item["mode"]
    fov = {"detail": 78, "people": 106, "scene": 112, "action": 122, "follow": 154,
           "full_body": 178, "route": 112, "equipment": 130, "descent": 110}[mode]
    if mode in ("full_body", "follow"):
        pitch = min(pitch, -12)
    return (yaw+180) % 360-180, max(-60, min(55, pitch)), fov


def batches(samples):
    """Include preceding context for a short tail. Never publish overlapping answers twice."""
    for i in range(0, len(samples), luna.LIMIT):
        batch = samples[i:i+luna.LIMIT]
        extra = min(i, max(0, 8-len(batch))) if len(batch) < 6 else 0
        yield samples[i-extra:i+len(batch)], extra


def infer(cat, a, usage, check):
    """Reuse complete batches on retry, including when another edit overrides the mount."""
    from .scout import midpoints
    source = key(a)
    result_key = digest(source, "tail-context-v2")
    ready = cat.get("viewpoints", result_key)
    if ready:
        return ready
    frames = camera.presentation(cat, a)
    samples = sorted({tuple(camera.nearest(frames, t)) for t in midpoints(*a["range"])})
    engine = luna.Luna(cat)
    engine.progress = usage
    observations = {}

    def save(row, item):
        if row["context"]:
            return
        cat.put("viewpoint_sample", row["id"], item)
        observations[row["t"]] = item

    def groups():
        for batch, extra in batches(samples):
            check()
            rows = [dict(t=t, id=digest(source, batch, pts), asset_id=a["asset_id"],
                         context=j < extra, kind=a["kind"], views=camera.view_map(a))
                    for j, (t, pts) in enumerate(batch)]
            existing = [cat.get("viewpoint_sample", row["id"]) for row in rows[extra:]]
            if all(existing):
                observations.update((row["t"], item) for row, item in zip(rows[extra:], existing))
                continue
            images = sheets(cat.cfg, a, batch)
            require(len(images) == len(rows), "Incomplete viewpoint projection.")
            yield rows, images

    engine.process(groups(), save, request_fn=request)
    check()
    result = [dict(t=t, **observations[t]) for t, _ in samples]
    cat.put("viewpoints", result_key, result)
    return result
