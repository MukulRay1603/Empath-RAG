"""Content-free operational log: one JSON line per turn.

It records which route, tier and safety layer fired and how long each step
took, so a deployment can be monitored without storing what students wrote.
Only the keys in ALLOWED_KEYS are ever written; message text, replies,
retrieved passages and raw session ids never reach this log. Session ids
are replaced by a hash with a per-process random salt, so lines from one
conversation can be grouped but cannot be joined to anything outside the
running process.

EMPATHRAG_OPS_LOG=1 (default) writes to stderr through the "empathrag.ops"
logger; 0 turns it off. The separate opt-in transcript log in demo/app.py
(EMPATHRAG_LOG_TURNS) is the only place message text is ever stored.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import time

_SALT = secrets.token_bytes(16)

ALLOWED_KEYS = frozenset({
    "event",
    "session",
    "turn_index",
    "route",
    "tier",
    "safety_reason",
    "escalation_reason",
    "intercept",
    "risk_checkin",
    "semantic_score",
    "stage",
    "provider",
    "used_llm",
    "llm_error",
    "guard_allowed",
    "guard_flags",
    "n_sources",
    "latency_ms",
})

logger = logging.getLogger("empathrag.ops")


def _ensure_handler() -> None:
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False


def enabled() -> bool:
    return os.getenv("EMPATHRAG_OPS_LOG", "1") != "0"


def session_tag(session_id: str) -> str:
    return hashlib.sha256(_SALT + session_id.encode("utf-8")).hexdigest()[:12]


def build_record(**fields) -> dict:
    """Keep only allowed keys; anything else is dropped, not logged."""
    record = {"ts": round(time.time(), 3)}
    record.update({k: v for k, v in fields.items() if k in ALLOWED_KEYS})
    return record


def log_turn(**fields) -> dict | None:
    if not enabled():
        return None
    record = build_record(event="turn", **fields)
    _ensure_handler()
    logger.info(json.dumps(record, separators=(",", ":")))
    return record
