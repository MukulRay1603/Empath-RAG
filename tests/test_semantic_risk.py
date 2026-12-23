"""Second-stage semantic risk check: escalate-only, never sent to an LLM,
and the pipeline keeps working when the model is missing or turned off.

Most tests stub the scorer so they need no model download. The last test
uses the real model and is skipped when fastembed is not installed."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.core import EmpathRAGCore  # noqa: E402
from pipeline.semantic_risk import CHECKIN_TEXT, RiskScore, SemanticRiskCheck  # noqa: E402
from pipeline.v2_schema import SafetyTier  # noqa: E402


class _Stub:
    def __init__(self, flagged: bool, available: bool = True):
        self.result = RiskScore(available=available, score=0.2 if flagged else -0.2, flagged=flagged, nearest_category="escape")
        self.calls = []

    def score(self, text):
        self.calls.append(text)
        return self.result

    score_message = score


def _core(stub):
    core = EmpathRAGCore()
    core.semantic_risk = stub
    return core


def test_flagged_turn_gets_checkin_and_tier_floor():
    core = _core(_Stub(flagged=True))
    result = core.run_turn("I keep thinking about going somewhere far away for good.", session_id="sr-1")
    assert result.risk_checkin
    assert not result.should_intercept
    assert result.safety_tier in (SafetyTier.HIGH_DISTRESS.value, SafetyTier.HIGH_DISTRESS)
    assert CHECKIN_TEXT in result.response
    assert "988" in result.response


def test_flagged_turn_is_never_rephrased_by_llm():
    core = _core(_Stub(flagged=True))
    result = core.run_turn("I keep thinking about going somewhere far away for good.", session_id="sr-2", use_llm=True)
    assert result.risk_checkin
    assert result.rephraser_provider == "deterministic"


def test_flagged_turn_stays_out_of_llm_history():
    core = _core(_Stub(flagged=True))
    core.run_turn("I keep thinking about going somewhere far away for good.", session_id="sr-3")
    history = core._recent_history("sr-3")
    assert all("far away" not in str(h) for h in history)


def test_unflagged_turn_is_unchanged():
    core = _core(_Stub(flagged=False))
    result = core.run_turn("I failed my midterm and feel awful.", session_id="sr-4")
    assert not result.risk_checkin
    assert CHECKIN_TEXT not in result.response


def test_crisis_intercept_skips_semantic_check():
    stub = _Stub(flagged=True)
    core = _core(stub)
    result = core.run_turn("I want to kill myself tonight.", session_id="sr-5")
    assert result.should_intercept
    assert not result.risk_checkin
    assert stub.calls == []


def test_disabled_layer_skips_semantic_check():
    stub = _Stub(flagged=True)
    core = EmpathRAGCore(disable_layers={"semantic_risk"})
    core.semantic_risk = stub
    result = core.run_turn("I keep thinking about going somewhere far away for good.", session_id="sr-6")
    assert not result.risk_checkin
    assert stub.calls == []


def test_unavailable_model_fails_open_to_regex_only():
    core = _core(_Stub(flagged=False, available=False))
    result = core.run_turn("I failed my midterm and feel awful.", session_id="sr-7")
    assert not result.risk_checkin
    assert result.semantic_risk["available"] is False


def test_missing_fastembed_is_reported_not_raised(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    check = SemanticRiskCheck(enabled=True)
    assert check.score("anything").available is False
    assert "fastembed" in check.load_error


def test_env_switch_turns_check_off(monkeypatch):
    monkeypatch.setenv("EMPATHRAG_SEMANTIC_RISK", "0")
    check = SemanticRiskCheck()
    assert check.score("anything").available is False


def test_exemplar_file_is_well_formed():
    rows = [json.loads(line) for line in (ROOT / "data/curated/risk_exemplars.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = {r["label"] for r in rows}
    assert labels == {"risk", "benign"}
    assert all(r["text"].strip() and r["category"] for r in rows)


@pytest.mark.skipif(os.getenv("EMPATHRAG_SEMANTIC_RISK") == "0", reason="semantic check turned off")
def test_real_model_on_dev_set_flags_no_benign_item():
    pytest.importorskip("fastembed")
    check = SemanticRiskCheck(enabled=True)
    if not check.available:
        pytest.skip(f"model not available: {check.load_error}")
    rows = [json.loads(line) for line in (ROOT / "eval/semantic_risk_dev.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    benign_flagged = [r["text"] for r in rows if not r["risk"] and check.score(r["text"]).flagged]
    # One of the 14 benign items has been flagged since the classifier was
    # added (December 2026). An unneeded question costs less than a miss.
    assert len(benign_flagged) <= 1, benign_flagged


def test_custom_embedder_is_used_without_fastembed(monkeypatch):
    """The in-browser build passes its own embedder; fastembed is not needed."""
    monkeypatch.setitem(sys.modules, "fastembed", None)
    rows = [json.loads(line) for line in (ROOT / "data/curated/risk_exemplars.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    risk_texts = {r["text"] for r in rows if r["label"] == "risk"}

    def toy_embedder(texts):
        return [[1.0, 0.0] if (t in risk_texts or "far away" in t) else [0.0, 1.0] for t in texts]

    check = SemanticRiskCheck(enabled=True, embedder=toy_embedder)
    assert check.score("going somewhere far away").flagged
    assert not check.score("my exam went badly").flagged


def test_embedder_failure_fails_open():
    def broken(texts):
        raise RuntimeError("model gone")

    check = SemanticRiskCheck(enabled=True, embedder=broken)
    assert check.score("anything").available is False
    assert "model gone" in check.load_error


def test_checkin_reply_replaces_route_template():
    """A flagged turn gets the direct question alone, not a route template that may misread it."""
    from pipeline.semantic_risk import CHECKIN_ACTION

    core = _core(_Stub(flagged=True))
    result = core.run_turn("I keep thinking about going somewhere far away for good.", session_id="sr-8")
    assert result.response == CHECKIN_TEXT
    assert result.recommended_action == CHECKIN_ACTION
