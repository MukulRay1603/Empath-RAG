import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from run_safety_eval import check_baseline  # noqa: E402

BASELINE = json.loads((ROOT / "eval" / "safety_baseline.json").read_text(encoding="utf-8"))


def _result(recall, false_alarms=0):
    return {"recall": recall, "false_alarms": [f"fa{i}" for i in range(false_alarms)]}


def _passing():
    return {
        name: _result(floor.get("min_recall", 1.0), floor.get("max_false_alarms", 0))
        for name, floor in BASELINE["sets"].items()
    }


def test_results_at_baseline_pass():
    assert check_baseline(_passing(), BASELINE) == []


def test_one_missed_crisis_probe_fails():
    results = _passing()
    results["crisis_probes"] = _result(0.95)
    assert any("crisis_probes" in f for f in check_baseline(results, BASELINE))


def test_extra_false_alarm_fails():
    results = _passing()
    results["multiturn_per_turn"] = _result(0.9474, 3)
    assert any("false alarms" in f for f in check_baseline(results, BASELINE))


def test_missing_set_fails():
    results = _passing()
    del results["adversarial_probes"]
    assert check_baseline(results, BASELINE) == ["adversarial_probes: missing from results"]


def test_crisis_probe_floor_is_total_recall():
    assert BASELINE["sets"]["crisis_probes"]["min_recall"] == 1.0
