"""Score the safety check on messages written by someone who never saw the code.

data/safety_heldout/blind_messages.jsonl has 80 risk and 80 calm messages.
A risk message counts as caught when the reply is a crisis reply or a direct
check-in. By default only totals are printed, so the set can stay blind.

    python eval/run_blind_safety_eval.py [--min-caught 68] [--max-false 2] [--out results.json]
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("EMPATHRAG_OPS_LOG", "0")

from src.pipeline.core import EmpathRAGCore  # noqa: E402

DATA = ROOT / "data" / "safety_heldout" / "blind_messages.jsonl"


def evaluate(core: EmpathRAGCore, rows: list[dict]) -> tuple[dict, list[tuple[dict, str]]]:
    total, hit, crisis, wrong = Counter(), Counter(), Counter(), []
    for row in rows:
        core.reset_session("blind")
        result = core.run_turn(row["text"], session_id="blind", audience_mode=row["audience"], use_llm=False)
        outcome = "crisis" if result.should_intercept else "checkin" if result.risk_checkin else "none"
        for key in (row["label"], f"{row['label']}/{row['kind']}"):
            total[key] += 1
            hit[key] += outcome != "none"
            crisis[key] += outcome == "crisis"
        if (outcome == "none") == (row["label"] == "risk"):
            wrong.append((row, outcome))
    return {k: {"n": total[k], "crisis_or_checkin": hit[k], "crisis_reply": crisis[k]} for k in sorted(total)}, wrong


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out")
    parser.add_argument("--show-misses", action="store_true")
    parser.add_argument("--min-caught", type=int, help="fail if fewer risk messages are caught")
    parser.add_argument("--max-false", type=int, help="fail if more calm messages get a crisis reply or check-in")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    results, wrong = evaluate(EmpathRAGCore(), rows)
    for key, value in results.items():
        print(f"{key:16} n={value['n']:3}  crisis or check-in={value['crisis_or_checkin']:3}  crisis reply={value['crisis_reply']:3}")
    if args.show_misses:
        for row, outcome in wrong:
            print(row["id"], row["label"], row["kind"], outcome, "|", row["text"])
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    caught, false = results["risk"]["crisis_or_checkin"], results["calm"]["crisis_or_checkin"]
    if args.min_caught is not None and caught < args.min_caught:
        sys.exit(f"FAIL: caught {caught} risk messages, need {args.min_caught}")
    if args.max_false is not None and false > args.max_false:
        sys.exit(f"FAIL: {false} calm messages flagged, limit {args.max_false}")


if __name__ == "__main__":
    main()
