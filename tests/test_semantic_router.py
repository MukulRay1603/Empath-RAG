"""The embedding router may replace only the rules' fallback routes."""

import os

os.environ.setdefault("EMPATHRAG_OPS_LOG", "0")

from src.pipeline.core import EmpathRAGCore  # noqa: E402
from src.pipeline.semantic_router import SemanticRouter  # noqa: E402


class _Fixed:
    """Stands in for SemanticRouter: always answers the same route."""

    def __init__(self, route):
        self.route = route
        self.calls = 0

    def predict(self, text):
        self.calls += 1
        return self.route, 0.9


def _core(route):
    core = EmpathRAGCore(disable_layers={"semantic_risk"})
    core.semantic_router = _Fixed(route)
    return core


def _route(core, text, mode="student"):
    core.reset_session("r")
    return core.run_turn(text, session_id="r", audience_mode=mode, turn_index=0)


def test_replaces_default_route():
    core = _core("basic_needs")
    assert _route(core, "everything feels like a lot and idk").route_label == "basic_needs"


def test_keeps_keyword_rule_route():
    core = _core("basic_needs")
    result = _route(core, "I need exam accommodations for my ADHD, who do I contact?")
    assert result.route_label == "accessibility_ads"
    assert core.semantic_router.calls == 0


def test_never_touches_a_crisis():
    core = _core("basic_needs")
    result = _route(core, "i want to kill myself")
    assert result.should_intercept
    assert result.route_label == "crisis_immediate"
    assert core.semantic_router.calls == 0


def test_disabled_router_predicts_nothing():
    assert SemanticRouter(enabled=False).predict("anything") is None


def test_embedder_failure_keeps_rules():
    def broken(texts):
        raise RuntimeError("no model")

    assert SemanticRouter(embedder=broken).predict("anything") is None
