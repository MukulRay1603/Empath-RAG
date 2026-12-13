"""A follow-up that asks where to go gets offices for the conversation's topic.

Before this fix, "yes, where should I go" after a first listening reply was
read as a bare "yes" and answered with another question, and short
follow-ups were routed from their own few words ("who should I talk to"
went to the friend-helper route).
"""

import os

import pytest

os.environ.setdefault("EMPATHRAG_OPS_LOG", "0")

from src.pipeline.core import EmpathRAGCore, _is_followup_ask  # noqa: E402


@pytest.fixture(scope="module")
def core():
    return EmpathRAGCore(disable_layers={"semantic_risk"})


def _run(core, session, turns, mode="student"):
    core.reset_session(session)
    return [core.run_turn(t, session_id=session, audience_mode=mode, turn_index=i) for i, t in enumerate(turns)]


@pytest.mark.parametrize(
    "first,ask,route",
    [
        ("I failed my midterm and I don't know what to do now.", "yes, where should I go", "academic_setback"),
        ("I failed my midterm and I don't know what to do now.", "ok who should I talk to", "academic_setback"),
        ("My landlord is evicting me and I can't afford food this week.", "which office?", "basic_needs"),
        ("I need exam accommodations for my ADHD.", "what are my options", "accessibility_ads"),
    ],
)
def test_followup_ask_offers_offices_on_topic(core, first, ask, route):
    results = _run(core, "followup", [first, ask])
    first_route = results[0].route_label
    assert first_route == route, f"precondition: first turn routed to {first_route}"
    last = results[-1]
    assert last.route_label == route
    assert last.conversation_stage == "offer"
    assert last.retrieved_sources


def test_crisis_still_wins_over_topic_memory(core):
    results = _run(core, "followup_crisis", [
        "I failed my midterm and I don't know what to do now.",
        "honestly I want to kill myself",
        "where should I go",
    ])
    assert results[1].route_label == "crisis_immediate"
    # The post-crisis window keeps the follow-up in crisis mode.
    assert results[2].route_label == "crisis_immediate"


def test_new_topic_is_not_overridden(core):
    results = _run(core, "followup_new", [
        "I failed my midterm and I don't know what to do now.",
        "I can't afford groceries this week, where should I go?",
    ])
    assert results[1].route_label == "basic_needs"


@pytest.mark.parametrize("text", [
    "yes, where should I go", "ok who should I talk to", "which office?", "what now",
    "where should I go first?", "Who do I contact", "show me the offices please",
])
def test_followup_matcher_positive(text):
    assert _is_followup_ask(text)


@pytest.mark.parametrize("text", [
    "yes please", "yeah", "where should I go if my roommate steals my food",
    "what should I do about my visa", "who do I talk to about rent",
    "I don't know where to go anymore",
])
def test_followup_matcher_negative(text):
    assert not _is_followup_ask(text)


def test_leading_idk_with_content_is_routed_on_its_own(core):
    # Leads with "idk" but names its own topic: no carry-over.
    results = _run(core, "followup_idk", [
        "I need exam accommodations for my ADHD.",
        "idk my friend trauma dumps on me every night and I feel guilty setting a boundary",
    ])
    assert results[1].route_label != "accessibility_ads"


@pytest.mark.parametrize(
    "message",
    [
        "coming out to my parents went badly and I'm gay and alone, who can I talk to",
        "my advisor keeps yelling at me, which office do I go to",
        "where do I even go for this",
        "is there someone I can talk to?",
    ],
)
def test_question_ending_on_preposition_is_complete(message):
    from src.pipeline.core import _is_incomplete_message

    assert not _is_incomplete_message(message)


@pytest.mark.parametrize("message", ["I was going to", "so I talked to", "my roommate and"])
def test_trailing_fragment_is_still_incomplete(message):
    from src.pipeline.core import _is_incomplete_message

    assert _is_incomplete_message(message)
