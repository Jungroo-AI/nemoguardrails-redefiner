"""NeMo Guardrails actions that detect or mask PII with ReDefiNER, running the model in the same process."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

from nemoguardrails.actions import action
from nemoguardrails.actions.rail_outcome import RailOutcome, TransformTarget

from .settings import PII_MODEL, SOURCES, Settings, parse_settings

DETECT_ACTION = "redefiner_local_detect_pii"
MASK_ACTION = "redefiner_local_mask_pii"

_TARGETS = {
    "input": TransformTarget.USER_MESSAGE,
    "output": TransformTarget.BOT_MESSAGE,
    "retrieval": TransformTarget.RELEVANT_CHUNKS,
}

_TAGGERS: dict = {}
_LOAD_LOCK = threading.Lock()


class _SharedTagger:
    """One loaded model per (model, device, span limit, revision) in a process; calls run one at a time."""

    def __init__(self, tagger: Any):
        self.tagger = tagger
        self.lock = threading.Lock()

    def extract(self, text: str, rulebook: str | None, threshold: float | None, none_bias: float | None) -> list:
        with self.lock:
            return self.tagger.extract(text, rulebook, threshold=threshold, none_bias=none_bias)


def shared_tagger(settings: Settings) -> _SharedTagger:
    key = (settings.model, settings.device, settings.max_span_tokens, settings.revision)
    with _LOAD_LOCK:
        if key not in _TAGGERS:
            from redefiner import Tagger

            _TAGGERS[key] = _SharedTagger(
                Tagger.from_pretrained(settings.model, device=settings.device, revision=settings.revision,
                                       max_span_tokens=settings.max_span_tokens)
            )
        return _TAGGERS[key]


def settings_from_config(config: Any) -> Settings:
    custom_data = getattr(config, "custom_data", None) or {}
    base_dir = Path(config.config_path) if getattr(config, "config_path", None) else None
    return parse_settings(custom_data.get("redefiner"), base_dir)


async def _find(source: str, text: Any, config: Any) -> list[dict]:
    if source not in SOURCES:
        raise ValueError(f"ReDefiNER runs on {', '.join(SOURCES)}, not {source!r}")
    if not isinstance(text, str):
        # A missing message is a wiring error (for example a Colang 2 flow without `global`): fail, don't allow.
        raise TypeError(f"ReDefiNER needs the {source} text as a string, got {type(text).__name__}")
    settings = settings_from_config(config)
    if not text.strip():
        return []
    tagger = await asyncio.to_thread(shared_tagger, settings)
    if settings.rulebook is None and getattr(tagger.tagger, "default_rulebook", None) is None:
        raise ValueError(f"{settings.model} has no default rulebook: set custom_data.redefiner.rulebook, or use a "
                         f"model that has one, such as {PII_MODEL!r}")
    spans = await asyncio.to_thread(tagger.extract, text, settings.rulebook, settings.threshold, settings.none_bias)
    wanted = settings.types_for(source)
    return [s for s in spans if s["confidence"] >= settings.min_confidence
            and (not wanted or s["label"].upper() in wanted)]


def mask_text(text: str, spans: list[dict]) -> str:
    """Replace each span with its type in brackets; an overlapping span is merged into the earlier one."""
    merged: list[dict] = []
    for span in sorted(spans, key=lambda s: (s["start"], -s["end"])):
        if merged and span["start"] < merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], span["end"])
            continue
        merged.append({"start": span["start"], "end": span["end"], "label": span["label"]})
    for span in reversed(merged):
        text = text[: span["start"]] + f"[{span['label'].upper()}]" + text[span["end"]:]
    return text


def _evidence(spans: list[dict]) -> dict:
    """Types found and how many spans; never the text."""
    return {"has_pii": bool(spans), "entity_types": sorted({s["label"] for s in spans}), "entity_count": len(spans)}


@action(name=DETECT_ACTION, is_system_action=True)
async def redefiner_local_detect_pii(source: str, text: str, config: Any = None, **kwargs: Any) -> RailOutcome:
    """Block when the text has PII of a type the rulebook defines (and the source's `entities` list keeps)."""
    spans = await _find(source, text, config)
    if spans:
        return RailOutcome.block(reason="PII detected", metadata=_evidence(spans))
    return RailOutcome.allow(metadata=_evidence(spans))


@action(name=MASK_ACTION, is_system_action=True)
async def redefiner_local_mask_pii(source: str, text: str, config: Any = None, **kwargs: Any) -> RailOutcome:
    """Replace each PII span with its type in brackets, e.g. "Call [PERSON] on [PHONE]"."""
    spans = await _find(source, text, config)
    if spans:
        return RailOutcome.transform([(_TARGETS[source], mask_text(text, spans))], metadata=_evidence(spans))
    return RailOutcome.allow(metadata=_evidence(spans))


def register(app: Any) -> None:
    """Register both actions on an LLMRails app. Call it from `init(app)` in the config folder's config.py.

    With `custom_data.redefiner.preload: true` the model loads now instead of on the first message.
    """
    app.register_action(redefiner_local_detect_pii, name=DETECT_ACTION)
    app.register_action(redefiner_local_mask_pii, name=MASK_ACTION)
    settings = settings_from_config(app.config)
    if settings.preload:
        shared_tagger(settings)
