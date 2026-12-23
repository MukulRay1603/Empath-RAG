"""Temporary closures show while current and disappear on their own."""

from datetime import date

import pytest

from src.pipeline import response_planner, service_graph
from src.pipeline.service_graph import closure_text, load_service_graph


def test_care_closure_shows_until_its_last_day():
    assert "January 4, 2027" in closure_text("umd_care_stop_violence", date(2027, 1, 4))
    assert closure_text("umd_care_stop_violence", date(2027, 1, 5)) == ""


@pytest.mark.parametrize("day,closed", [(date(2026, 12, 24), True), (date(2027, 1, 5), False)])
def test_replies_and_cards_follow_the_date(monkeypatch, day, closed):
    class FixedDate(date):
        @classmethod
        def today(cls):
            return day

    monkeypatch.setattr(service_graph, "date", FixedDate)
    crisis = response_planner.render_crisis_response("crisis_immediate", user_message="my boyfriend hits me")
    assert ("UMD CARE is closed" in crisis) is closed
    assert "1-800-799-7233" in crisis and "800-656-4673" in crisis
    care = next(n for n in load_service_graph() if n.service_id == "umd_care_stop_violence").as_source()
    assert ("January 4, 2027" in care["hours"]) is closed
    assert "8:30 a.m.-5 p.m." in care["hours"]


def test_no_closure_dates_are_left_in_plain_hours():
    for node in load_service_graph():
        assert "2026" not in node.hours and "2027" not in node.hours, node.service_id
