"""Write data/curated/route_exemplars.jsonl from the routing set's dev split.

The embedding router (src/pipeline/semantic_router.py) uses these as its
examples. Only the dev split goes in, so the test split stays held out.

    python eval/build_route_exemplars.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_routing_eval import load_split  # noqa: E402

OUT = ROOT / "data" / "curated" / "route_exemplars.jsonl"


def main() -> int:
    rows = load_split("dev")
    lines = [json.dumps({"id": r["id"], "text": r["text"], "route": r["route"]}, ensure_ascii=False) for r in rows]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} dev-split exemplars to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
