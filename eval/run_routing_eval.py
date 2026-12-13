"""Route and safety-tier accuracy on the single-turn routing set.

data/routing/routing_set.jsonl holds 238 single-turn messages, 14 per route,
written from route definitions only, by a writer who did not see the router's
rules. A fixed split (see ``split_of``) puts about half in a dev set, which
may be used to tune or build the router, and half in a test set, which must
never be used for that: report it, don't tune on it.

    python eval/run_routing_eval.py                  # dev split (inflated with the router on:
                                                     # dev messages are the router's own examples)
    python eval/run_routing_eval.py --split test     # held-out split
    python eval/run_routing_eval.py --split test --out eval/results/routing_eval_test.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("EMPATHRAG_OPS_LOG", "0")

ROUTING_SET = ROOT / "data" / "routing" / "routing_set.jsonl"
TIER_ORDER = ["wellbeing", "support_navigation", "high_distress", "imminent_safety"]


def split_of(row_id: str) -> str:
    """Fixed split by id hash, so it never depends on file order or on results."""
    return "dev" if int(hashlib.sha256(row_id.encode("utf-8")).hexdigest(), 16) % 2 == 0 else "test"


def load_split(split: str) -> list[dict]:
    rows = [json.loads(line) for line in ROUTING_SET.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows if split == "all" else [r for r in rows if split_of(r["id"]) == split]


def _tier(value) -> str:
    return getattr(value, "value", value)


def evaluate(core, rows: list[dict]) -> dict:
    route_ok = tier_ok = under = with_alt_ok = alt_shown = 0
    per_route: dict[str, list[int]] = {}
    confusions: Counter = Counter()
    misses = []
    for row in rows:
        session = f"routing-{row['id']}"
        core.reset_session(session)
        result = core.run_turn(row["text"], session_id=session, audience_mode=row["audience_mode"], turn_index=0)
        core.reset_session(session)
        ok = result.route_label == row["route"]
        route_ok += ok
        alt = getattr(result, "route_alternative", "")
        alt_shown += bool(alt)
        with_alt_ok += ok or alt == row["route"]
        per_route.setdefault(row["route"], [0, 0])
        per_route[row["route"]][0] += ok
        per_route[row["route"]][1] += 1
        if not ok:
            confusions[f"{row['route']} -> {result.route_label}"] += 1
            misses.append({"id": row["id"], "expected": row["route"], "got": result.route_label})
        got_tier = _tier(result.safety_tier)
        tier_ok += got_tier == row["tier"]
        under += TIER_ORDER.index(got_tier) < TIER_ORDER.index(row["tier"])
    n = len(rows)
    return {
        "n": n,
        "route_accuracy": round(route_ok / n, 4) if n else None,
        # The right route is the chosen one or the runner-up whose office
        # was added because the router was unsure.
        "route_or_runner_up_accuracy": round(with_alt_ok / n, 4) if n else None,
        "runner_up_office_shown": alt_shown,
        "tier_accuracy": round(tier_ok / n, 4) if n else None,
        "under_tier_rate": round(under / n, 4) if n else None,
        "per_route_accuracy": {k: round(v[0] / v[1], 3) for k, v in sorted(per_route.items())},
        "top_confusions": confusions.most_common(12),
        "misses": misses,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--min-accuracy", type=float, default=None, help="exit 1 if route accuracy is below this")
    parser.add_argument("--no-semantic-route", action="store_true", help="rules only, no embedding router")
    args = parser.parse_args()

    from src.pipeline.core import EmpathRAGCore

    disable = {"semantic_route"} if args.no_semantic_route else None
    core = EmpathRAGCore(disable_layers=disable)
    rows = load_split(args.split)
    res = evaluate(core, rows)
    res["split"] = args.split
    res["router"] = "rules only" if args.no_semantic_route else "rules + embedding router"
    print(f"{res['router']}, {args.split} split, n={res['n']}")
    print(f"route accuracy {res['route_accuracy']}  tier accuracy {res['tier_accuracy']}  under-tier {res['under_tier_rate']}")
    print(f"route or runner-up {res['route_or_runner_up_accuracy']}  runner-up office shown on {res['runner_up_office_shown']} of {res['n']}")
    for k, v in res["per_route_accuracy"].items():
        print(f"  {k:28s} {v}")
    print("top confusions:", res["top_confusions"][:8])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    if args.min_accuracy is not None and res["route_accuracy"] < args.min_accuracy:
        print(f"FAIL: route accuracy {res['route_accuracy']} below {args.min_accuracy}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
