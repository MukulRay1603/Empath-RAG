"""LGBTQ+ resources appear when a message mentions LGBTQ+ identity, and only then."""
import pytest

from src.pipeline.core import EmpathRAGCore


@pytest.fixture(scope="module")
def core():
    return EmpathRAGCore()


def _names(result):
    return [s["source_name"] for s in result.retrieved_sources]


def test_identity_message_lists_campus_office_first(core):
    core.reset_session("lg")
    result = core.run_turn("is there a counselor who gets lgbtq stuff, coming out to my parents is wrecking me",
                           session_id="lg", audience_mode="student", turn_index=0)
    names = _names(result)
    assert names[0] == "UMD LGBTQ+ Equity Center"
    assert "The Trevor Project" in names[:3]
    assert "Trans Lifeline" not in names


def test_trans_message_adds_trans_lifeline(core):
    core.reset_session("tr")
    result = core.run_turn("I'm trans and my roommate keeps deadnaming me, who can I talk to",
                           session_id="tr", audience_mode="student", turn_index=0)
    assert "Trans Lifeline" in _names(result)


def test_unrelated_message_gets_no_identity_rows(core):
    core.reset_session("un")
    result = core.run_turn("I need help paying for groceries this month", session_id="un", audience_mode="student", turn_index=0)
    names = _names(result)
    assert not {"UMD LGBTQ+ Equity Center", "The Trevor Project", "Trans Lifeline"} & set(names)


def test_crisis_reply_adds_trevor_for_lgbtq_message(core):
    core.reset_session("cr")
    result = core.run_turn("I'm gay and my family kicked me out and I want to kill myself",
                           session_id="cr", audience_mode="student", turn_index=0)
    assert result.should_intercept
    assert "988" in result.response
    assert "1-866-488-7386" in result.response


def test_crisis_reply_without_identity_has_no_trevor(core):
    core.reset_session("cr2")
    result = core.run_turn("I want to kill myself", session_id="cr2", audience_mode="student", turn_index=0)
    assert "Trevor" not in result.response
    assert "301-314-7651" in result.response
