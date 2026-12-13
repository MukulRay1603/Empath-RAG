"""List registry entries whose details were last checked too long ago.

Usage: python eval/check_registry_freshness.py [--max-age-days 120] [--today YYYY-MM-DD] [--strict]
Prints every entry older than the limit. With --strict, exits 1 if any are.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

REGISTRY = Path(__file__).resolve().parents[1] / "data" / "curated" / "service_graph.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-age-days", type=int, default=120)
    parser.add_argument("--today", default=None)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    today = dt.date.fromisoformat(args.today) if args.today else dt.date.today()
    rows = [json.loads(line) for line in REGISTRY.read_text(encoding="utf-8").splitlines() if line.strip()]
    stale = []
    for row in rows:
        checked = dt.date.fromisoformat(row["last_verified"])
        age = (today - checked).days
        if age > args.max_age_days:
            stale.append((age, row["service_id"], row.get("source_url", "")))
    for age, sid, url in sorted(stale, reverse=True):
        print(f"{age:4d} days  {sid:40s} {url}")
    print(f"{len(stale)} of {len(rows)} entries older than {args.max_age_days} days (today {today})")
    return 1 if (stale and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
