"""The operational log must never carry what a student wrote."""
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline import ops_log  # noqa: E402
from pipeline.core import EmpathRAGCore  # noqa: E402


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _run(monkeypatch, messages, session_id):
    monkeypatch.setenv("EMPATHRAG_OPS_LOG", "1")
    cap = _Capture()
    ops_log._ensure_handler()
    ops_log.logger.addHandler(cap)
    try:
        core = EmpathRAGCore()
        for i, m in enumerate(messages, start=1):
            core.run_turn(m, session_id=session_id, turn_index=i)
    finally:
        ops_log.logger.removeHandler(cap)
    return cap.lines


def test_log_has_no_message_text_or_session_id(monkeypatch):
    secret_words = "zebracorn", "Quillfeather", "88231"
    messages = [
        f"My roommate {secret_words[1]} keeps eating my food and I'm stressed about the {secret_words[0]} exam",
        f"I want to kill myself, my student id is {secret_words[2]}",
    ]
    session_id = "sess-unique-7f3a"
    lines = _run(monkeypatch, messages, session_id)
    assert len(lines) == 2
    blob = "\n".join(lines)
    for word in (*secret_words, session_id, "roommate", "kill"):
        assert word.lower() not in blob.lower()
    for line in lines:
        record = json.loads(line)
        assert set(record) - {"ts"} <= ops_log.ALLOWED_KEYS
    assert json.loads(lines[1])["intercept"] is True


def test_same_session_gets_same_tag_within_process():
    assert ops_log.session_tag("a") == ops_log.session_tag("a")
    assert ops_log.session_tag("a") != ops_log.session_tag("b")


def test_unknown_keys_are_dropped():
    record = ops_log.build_record(route="x", user_message="private", response="private")
    assert "user_message" not in record and "response" not in record


def test_switch_off(monkeypatch):
    monkeypatch.setenv("EMPATHRAG_OPS_LOG", "0")
    assert ops_log.log_turn(route="x") is None
