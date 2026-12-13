"""Second-stage router: nearest examples by sentence embedding.

The keyword rules in v2_schema.classify_route are precise when a keyword
matches, but when none does they fall back to general_student_support, and
in friend mode they send almost everything to peer_helper. This router
handles exactly those two fallbacks: it compares the message with labelled
example messages and picks the route whose 3 closest examples are closest
on average. It never changes a crisis route or a route a keyword rule chose.

Examples: data/curated/route_exemplars.jsonl, built from the dev split of
data/routing/routing_set.jsonl by eval/build_route_exemplars.py. The test
split is never used here. Same model and embedder as semantic_risk.py, so it
adds no download; in the browser the vectors come from transformers.js.
If the model cannot load, the rules' route stands.
"""

from __future__ import annotations

import json
import os
import threading
from collections import defaultdict
from pathlib import Path

from .semantic_risk import Embedder, _dot, _fastembed_embedder, _top_k_mean

EXEMPLARS_PATH = Path(__file__).resolve().parents[2] / "data" / "curated" / "route_exemplars.jsonl"
TOP_K = 3
# Rule outcomes this router may replace: "no keyword matched" and the
# friend-mode default.
FALLBACK_REASONS = frozenset({"default_support_navigation", "peer_helper_language"})


class SemanticRouter:
    def __init__(self, enabled: bool | None = None, embedder: Embedder | None = None, k: int = TOP_K) -> None:
        if enabled is None:
            enabled = os.getenv("EMPATHRAG_SEMANTIC_ROUTER", "1") != "0"
        self.enabled = enabled
        self.k = k
        self._embedder = embedder
        self._lock = threading.Lock()
        self._loaded = False
        self._ready = False
        self._by_route: dict[str, list[list[float]]] = {}
        self.load_error = ""

    def _load(self) -> bool:
        with self._lock:
            if self._loaded:
                return self._ready
            self._loaded = True
            if not self.enabled:
                return False
            try:
                if self._embedder is None:
                    import fastembed  # noqa: F401
                embedder = self._embedder or _fastembed_embedder()
                rows = [json.loads(line) for line in EXEMPLARS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
                vectors = embedder([r["text"] for r in rows])
            except Exception as exc:  # missing model or file: the rules' route stands
                self.load_error = f"{type(exc).__name__}: {exc}"
                return False
            by_route: dict[str, list[list[float]]] = defaultdict(list)
            for row, vec in zip(rows, vectors):
                by_route[row["route"]].append(vec)
            self._embedder = embedder
            self._by_route = dict(by_route)
            self._ready = True
            return True

    @property
    def available(self) -> bool:
        return self._load()

    def rank(self, text: str) -> list[tuple[str, float]] | None:
        """Every route with its score, closest first, or None if unavailable."""
        if not text or not text.strip() or not self._load():
            return None
        try:
            vec = self._embedder([text])[0]
        except Exception as exc:  # embedding failed for this message: keep the rules' route
            self.load_error = f"{type(exc).__name__}: {exc}"
            return None
        scores = {
            route: _top_k_mean([_dot(e, vec) for e in examples], min(self.k, len(examples)))
            for route, examples in self._by_route.items()
        }
        return sorted(((r, round(v, 4)) for r, v in scores.items()), key=lambda item: item[1], reverse=True)

    def predict(self, text: str) -> tuple[str, float] | None:
        """Return (route, score) for the closest route, or None if unavailable."""
        ranked = self.rank(text)
        return ranked[0] if ranked else None
