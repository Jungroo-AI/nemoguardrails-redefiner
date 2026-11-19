"""Settings for the ReDefiNER actions, read from `custom_data.redefiner` in a NeMo Guardrails config.yml."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PII_MODEL = "jungroo-ai/redefiner-pii"
SOURCES = ("input", "output", "retrieval")
_TYPE_LINE = re.compile(r"^\[TYPE\]\s+(\S+)", re.MULTILINE)
_KEYS = {"model", "rulebook", "threshold", "none_bias", "min_confidence", "device", "max_span_tokens", "revision",
         "preload", *SOURCES}


@dataclass(frozen=True)
class Settings:
    """What the actions use. Every field has a default, so an empty `custom_data.redefiner` works."""

    model: str = PII_MODEL
    rulebook: str | None = None
    threshold: float | None = None
    none_bias: float | None = None
    min_confidence: float = 0.0
    device: str | None = None
    max_span_tokens: int | None = None
    revision: str | None = None
    preload: bool = False
    entities: dict[str, frozenset[str]] = field(default_factory=dict)

    def types_for(self, source: str) -> frozenset[str]:
        """The types acted on for a source, upper case; empty means every type in the rulebook."""
        return self.entities.get(source, frozenset())


def _number(raw: dict, key: str, low: float | None = None, high: float | None = None) -> float | None:
    value = raw.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"custom_data.redefiner.{key} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"custom_data.redefiner.{key} must be a finite number")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"custom_data.redefiner.{key} must be between {low} and {high}")
    return float(value)


def _rulebook(value: Any, base_dir: Path | None) -> str | None:
    """Rulebook text, or a path to a rulebook file (relative to the config folder when one is known)."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("custom_data.redefiner.rulebook must be rulebook text or a path to a rulebook file")
    if "\n" in value or "[TYPE]" in value:
        return value
    path = Path(value).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    if path.is_file():
        return path.read_text(encoding="utf-8")
    raise ValueError(f"custom_data.redefiner.rulebook {value!r} is neither rulebook text (it has no [TYPE] section) "
                     f"nor an existing file")


def parse_settings(raw: Any, base_dir: Path | None = None) -> Settings:
    """Validate `custom_data.redefiner`; raise ValueError with the field name on anything wrong."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("custom_data.redefiner must be a mapping")
    unknown = sorted(set(raw) - _KEYS)
    if unknown:
        raise ValueError(f"custom_data.redefiner has unknown keys: {', '.join(unknown)}")

    model = raw.get("model", PII_MODEL)
    if not isinstance(model, str) or not model:
        raise ValueError("custom_data.redefiner.model must be a model folder or Hugging Face repo")
    for key in ("device", "revision"):
        if raw.get(key) is not None and not isinstance(raw[key], str):
            raise ValueError(f"custom_data.redefiner.{key} must be text")
    max_span_tokens = raw.get("max_span_tokens")
    if max_span_tokens is not None and (isinstance(max_span_tokens, bool) or not isinstance(max_span_tokens, int)
                                        or max_span_tokens < 1):
        raise ValueError("custom_data.redefiner.max_span_tokens must be a whole number of at least 1")
    preload = raw.get("preload", False)
    if not isinstance(preload, bool):
        raise ValueError("custom_data.redefiner.preload must be true or false")

    entities: dict[str, frozenset[str]] = {}
    for source in SOURCES:
        section = raw.get(source) or {}
        if not isinstance(section, dict) or set(section) - {"entities"}:
            raise ValueError(f"custom_data.redefiner.{source} only takes an 'entities' list")
        names = section.get("entities") or []
        if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
            raise ValueError(f"custom_data.redefiner.{source}.entities must be a list of type names")
        entities[source] = frozenset(n.upper() for n in names)

    rulebook = _rulebook(raw.get("rulebook"), base_dir)
    if rulebook is not None:
        # A misspelled type name would filter out every span and let PII through, so reject it here.
        defined = {name.upper() for name in _TYPE_LINE.findall(rulebook)}
        for source, names in entities.items():
            unknown = sorted(names - defined)
            if unknown:
                raise ValueError(f"custom_data.redefiner.{source}.entities names types the rulebook does not "
                                 f"define: {', '.join(unknown)}")

    return Settings(
        model=model,
        rulebook=rulebook,
        threshold=_number(raw, "threshold", 0.0, 1.0),
        none_bias=_number(raw, "none_bias"),
        min_confidence=_number(raw, "min_confidence", 0.0, 1.0) or 0.0,
        device=raw.get("device"),
        max_span_tokens=max_span_tokens,
        revision=raw.get("revision"),
        preload=preload,
        entities=entities,
    )
