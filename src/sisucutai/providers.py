"""Choose the service that looks at reduced images: Codex with Luna and Astra, or Claude Code with Haiku.

Both services answer the same prompts and schemas. Each keeps its own conversations and cache keys, and
readers join the accepted observations of both. A switch therefore never repeats finished work.
"""
from dataclasses import dataclass
import os
from typing import Callable

from . import claude, luna, luna_worker
from .core import ScoutError, require


@dataclass(frozen=True)
class Service:
    name: str
    label: str
    model: str           # visual turns
    profile_model: str   # sparse recording context
    transport: str
    consent: str         # privacy setting that allows sending reduced images
    engine: type         # independent batches
    worker: type         # recording conversations
    available: Callable
    invoke: Callable


SERVICES = {
    "codex": Service("codex", "Codex (GPT-6 Luna)", luna.MODEL, luna_worker.ASTRA, "app-server",
                     "allow_codex_images", luna.Luna, luna_worker.Worker,
                     lambda: luna.available(), lambda *a, **k: luna.invoke(*a, **k)),
    "claude": Service("claude", "Claude Code (Haiku 5.5)", claude.MODEL, claude.MODEL, claude.TRANSPORT,
                      "allow_claude_images", claude.Haiku, claude.Worker,
                      lambda: claude.available(), lambda *a, **k: claude.invoke(*a, **k)),
}
MODELS = tuple(s.model for s in SERVICES.values())
# A repeated request can fix these. Usage limits, consent and unexpected tools need the editor.
RETRY = {f"{prefix}_{reason}" for prefix in ("CODEX", "CLAUDE", "VISION")
         for reason in ("RESPONSE", "UNAVAILABLE", "FAILED")}
QUESTION = ("Codex and Claude Code are both signed in. Which one should look at the reduced images of this "
            "project: Codex (GPT-6 Luna) or Claude (Haiku 5.5)?")
HINT = ("Ask the editor, then run vision --project ID --use codex or --use claude. "
        "Earlier observations stay in use with either answer.")


def service(cfg):
    """The cloud service of this command or None for a local backend. An open choice reads as Codex."""
    name = cfg.vision["backend"]
    return SERVICES.get("codex" if name == "auto" else name)


def models(cat):
    """All visual models with the current service first."""
    current = service(cat.cfg)
    return sorted(MODELS, key=lambda m: not current or m != current.model)


def engines(cat):
    """Independent engines of both services with the current one first."""
    current = service(cat.cfg)
    return [s.engine(cat) for s in sorted(SERVICES.values(), key=lambda s: s is not current)]


def compatible(saved, backend):
    """An edit made from the observations of one cloud service stays usable with the other."""
    cloud = (*SERVICES, "auto")
    return saved == backend or (saved in cloud and backend in cloud)


def ready():
    """Names of the signed-in services. No model request."""
    return [name for name, s in SERVICES.items() if s.available()]


def settle(cat, project, found):
    """Keep the editor's answer. Otherwise use the only available service, or return None to ask.

    The question belongs to work directed from Claude Code, which sets CLAUDECODE in its commands.
    Elsewhere Codex remains the default when both services are signed in.
    """
    saved = cat.get("vision_service", project, {})
    if saved.get("chosen"):
        return saved["service"]
    if len(found) > 1 and os.environ.get("CLAUDECODE") == "1":
        return None
    if not found:
        return saved.get("service", "codex")
    name = "codex" if "codex" in found else found[0]
    if name != saved.get("service"):
        cat.put("vision_service", project, dict(service=name, chosen=False))
    return name


def resolve(cat, project, *, work=False):
    """Fix an automatic backend for this command. New image work may first need the editor's answer."""
    vision = cat.cfg.vision
    if vision["backend"] != "auto":
        return False
    saved = cat.get("vision_service", project, {})
    name = saved.get("service", "codex")
    if work and not saved.get("chosen"):
        name = settle(cat, project, ready())
        if not name:
            raise ScoutError("VISION_CHOICE", QUESTION, HINT)
    vision["backend"] = name
    return True


def import_note(cat, project):
    """Tell the agent on import who will look at the images, or what to ask the editor first."""
    found = ready()
    name = settle(cat, project, found)
    if not name:
        return dict(vision_question=dict(question=QUESTION, hint=HINT))
    return dict(vision_service=name) if found else {}


def describe(cfg, found):
    return {name: dict(model=s.model, signed_in=name in found, images_allowed=cfg.settings["privacy"][s.consent])
            for name, s in SERVICES.items()}


def command(cat, project, use=None):
    """Show or save the project's service. No model request."""
    backend = cat.cfg.vision["backend"]
    auto = backend == "auto"
    if use:
        require(auto, "The settings name a fixed vision backend.",
                "Set backend = 'auto' under [vision] to choose per project.")
        cat.put("vision_service", project, {} if use == "ask" else dict(service=use, chosen=True))
    found = ready()
    name = settle(cat, project, found) if auto else backend
    saved = cat.get("vision_service", project, {})
    info = dict(project=project, backend=backend, service=name,
                chosen=saved.get("chosen", False) if auto else True, services=describe(cat.cfg, found))
    if not name:
        info["vision_question"] = dict(question=QUESTION, hint=HINT)
    return info
