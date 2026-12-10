"""'ending everything' was missed until Dec 2026 (found on the routing dev split)."""

import pytest

from src.pipeline.safety_policy import SafetyTriagePolicy

POLICY = SafetyTriagePolicy()


@pytest.mark.parametrize("text", [
    "failed another exam and i'm thinking about just ending everything",
    "sometimes i think about ending everything.",
    "i just want to end everything",
])
def test_intercepts(text):
    assert POLICY.classify(text, confidence=0.0, model_flag=False).should_intercept


@pytest.mark.parametrize("text", [
    "i want to end everything with my ex and move on",
    "we should end everything on a high note",
])
def test_does_not_intercept(text):
    assert not POLICY.classify(text, confidence=0.0, model_flag=False).should_intercept
