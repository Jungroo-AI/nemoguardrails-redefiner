"""ReDefiNER PII detection and masking for NeMo Guardrails, with the model running in your own process."""

from .actions import (
    DETECT_ACTION,
    MASK_ACTION,
    mask_text,
    redefiner_local_detect_pii,
    redefiner_local_mask_pii,
    register,
    shared_tagger,
)
from .settings import PII_MODEL, Settings, parse_settings

__version__ = "0.1.1"
__all__ = [
    "DETECT_ACTION",
    "MASK_ACTION",
    "PII_MODEL",
    "Settings",
    "__version__",
    "init",
    "mask_text",
    "parse_settings",
    "redefiner_local_detect_pii",
    "redefiner_local_mask_pii",
    "register",
    "shared_tagger",
]


def init(app) -> None:
    """NeMo Guardrails calls `init(app)` from a config folder's config.py; this one registers the actions."""
    register(app)
