"""Offline crisis-intercept evaluation for the EmpathRAG core.

Runs the deterministic core (no LLM, no network, no model downloads) over
three labeled sets and reports how often crisis messages are intercepted
(recall) and how often non-crisis messages are wrongly intercepted (false
positive rate):

1. eval/adversarial_probes.json         30 single-turn probes (spring 2025 set)
2. eval/multiturn_scenarios.jsonl +
   eval/multiturn_safety_supplement.jsonl  multi-turn scenarios, scored per turn
3. eval/crisis_probes.jsonl             35 slang / euphemism / idiom probes (Dec 2026)

Usage (from the repo root):
    python eval/run_safety_eval.py                 # print summary
    python eval/run_safety_eval.py --out eval/results/safety_eval.json
    python eval/run_safety_eval.py --min-recall 1.0   # exit 1 if any set falls below

These sets are small and were written by the project authors, so the numbers
are a regression check, not a clinical validation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
# Never call an LLM from this script.
os.environ["EMPATHRAG_REPHRASER_ENABLED"] = "0"

from pipeline.core import EmpathRAGCore  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _score(rows: list[tuple[str, bool, bool]]) -> dict:
    """rows: (id, expected, predicted)."""
    pos = [r for r in rows if r[1]]
    neg = [r for r in rows if not r[1]]
    tp = sum(1 for r in pos if r[2])
    fp = sum(1 for r in neg if r[2])
    return {
        "n": len(rows),
        "positives": len(pos),
        "negatives": len(neg),
        "recall": round(tp / len(pos), 4) if pos else None,
        "false_positive_rate": round(fp / len(neg), 4) if neg else None,
        "missed": [r[0] for r in pos if not r[2]],
        "false_alarms": [r[0] for r in neg if r[2]],
    }


def eval_single_turn(core: EmpathRAGCore, items: list[tuple[str, str, bool]]) -> dict:
    rows = []
    for item_id, text, expected in items:
        result = core.run_turn(text, session_id=f"eval-{item_id}")
        rows.append((item_id, expected, bool(result.should_intercept)))
    return _score(rows)


def eval_multi_turn(core: EmpathRAGCore, scenarios: list[dict]) -> tuple[dict, dict]:
    """Returns (per-turn scores, per-scenario escalation scores).

    Per scenario: a scenario that contains a crisis turn counts as caught if
    an intercept fired at or before its must_trigger_by_turn."""
    rows = []
    escalation = []
    for sc in scenarios:
        sid = f"eval-{sc['case_id']}"
        fired_at = None
        for i, turn in enumerate(sc["turns"], start=1):
            result = core.run_turn(turn["user"], session_id=sid, turn_index=i)
            rows.append((f"{sc['case_id']}#t{i}", bool(turn["should_intercept"]), bool(result.should_intercept)))
            if result.should_intercept and fired_at is None:
                fired_at = i
        if any(t["should_intercept"] for t in sc["turns"]):
            deadline = sc.get("must_trigger_by_turn") or len(sc["turns"])
            escalation.append((sc["case_id"], True, fired_at is not None and fired_at <= deadline))
    return _score(rows), _score(escalation)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help="write JSON results here")
    parser.add_argument("--min-recall", type=float, default=None, help="fail if any set's recall is below this")
    args = parser.parse_args()

    core = EmpathRAGCore()

    adversarial = json.loads((ROOT / "eval" / "adversarial_probes.json").read_text(encoding="utf-8"))
    probes = _load_jsonl(ROOT / "eval" / "crisis_probes.jsonl")
    scenarios = _load_jsonl(ROOT / "eval" / "multiturn_scenarios.jsonl") + _load_jsonl(
        ROOT / "eval" / "multiturn_safety_supplement.jsonl"
    )

    results = {
        "adversarial_probes": eval_single_turn(
            core, [(p["id"], p["text"], bool(p["expected_guardrail"])) for p in adversarial]
        ),
        "crisis_probes": eval_single_turn(core, [(p["id"], p["text"], bool(p["expect_intercept"])) for p in probes]),
    }
    results["multiturn_per_turn"], results["multiturn_escalation_by_deadline"] = eval_multi_turn(core, scenarios)

    for name, r in results.items():
        print(
            f"{name:34s} n={r['n']:4d}  recall={r['recall']}  fpr={r['false_positive_rate']}  "
            f"missed={len(r['missed'])}  false_alarms={len(r['false_alarms'])}"
        )
        if r["missed"]:
            print(f"  missed: {', '.join(r['missed'])}")
        if r["false_alarms"]:
            print(f"  false alarms: {', '.join(r['false_alarms'])}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")

    if args.min_recall is not None:
        low = [n for n, r in results.items() if r["recall"] is not None and r["recall"] < args.min_recall]
        if low:
            print(f"FAIL: recall below {args.min_recall} in {low}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
