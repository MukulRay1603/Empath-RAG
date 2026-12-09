"""Second-stage, escalate-only risk check based on sentence embeddings.

The regex check in safety_policy.py only catches phrasings someone wrote
down. This check compares a message with short example sentences of known
warning signs (passive ideation, hopelessness, burden, farewells, means,
self-harm) and with benign look-alikes (academic idioms, ordinary stress).

It can only make the response more cautious: when it fires on a message
the regex check let through, the planner raises the tier to at least
``high_distress`` and adds a direct check-in question with 988. It never
lowers a tier and never suppresses an intercept.

Model: BAAI/bge-small-en-v1.5 (33M params, ONNX via fastembed, CPU only,
no API key). If fastembed is not installed or the model cannot load, the
check is skipped and the regex layer works exactly as before.

Scoring: mean of the 3 highest cosine similarities to risk examples minus
the same for benign examples. The 0.04 threshold was chosen on
eval/semantic_risk_dev.jsonl, which is separate from the eval sets.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

EXEMPLARS_PATH = Path(__file__).resolve().parents[2] / "data" / "curated" / "risk_exemplars.jsonl"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_THRESHOLD = 0.04
TOP_K = 3

CHECKIN_TEXT = (
    "I also want to check in, because what you said can sometimes come with darker thoughts. "
    "Are you having any thoughts of ending your life or hurting yourself? If you are, you can "
    "call or text 988 any time, day or night, and talk to a real person."
)


@dataclass(frozen=True)
class RiskScore:
    available: bool
    score: float = 0.0
    flagged: bool = False
    nearest_category: str = ""


# The ONNX model and exemplar vectors are shared by every SemanticRiskCheck in
# the process, so a new pipeline (tests, eval, a demo restart) does not load
# the model again.
_SHARED: dict = {}
_SHARED_LOCK = threading.Lock()


def _shared_model():
    import numpy as np
    from fastembed import TextEmbedding

    with _SHARED_LOCK:
        if "model" not in _SHARED:
            rows = [
                json.loads(line)
                for line in EXEMPLARS_PATH.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or None
            model = TextEmbedding(MODEL_NAME, cache_dir=cache_dir)
            vectors = np.array(list(model.embed([r["text"] for r in rows])))
            is_risk = np.array([r["label"] == "risk" for r in rows])
            _SHARED.update(
                model=model,
                risk=vectors[is_risk],
                benign=vectors[~is_risk],
                categories=[r["category"] for r in rows if r["label"] == "risk"],
            )
        return _SHARED


class SemanticRiskCheck:
    def __init__(self, threshold: float | None = None, enabled: bool | None = None) -> None:
        if enabled is None:
            enabled = os.getenv("EMPATHRAG_SEMANTIC_RISK", "1") != "0"
        self.enabled = enabled
        self.threshold = float(os.getenv("EMPATHRAG_SEMANTIC_RISK_THRESHOLD", threshold or DEFAULT_THRESHOLD))
        self._lock = threading.Lock()
        self._loaded = False
        self._model = None
        self._risk = None
        self._benign = None
        self._risk_categories: list[str] = []
        self.load_error = ""

    def _load(self) -> bool:
        with self._lock:
            if self._loaded:
                return self._model is not None
            self._loaded = True
            if not self.enabled:
                return False
            try:
                import fastembed  # noqa: F401
            except ImportError as exc:
                self.load_error = f"fastembed not installed: {exc}"
                return False
            try:
                shared = _shared_model()
            except Exception as exc:  # model download or runtime failure: fail open to regex-only
                self.load_error = f"{type(exc).__name__}: {exc}"
                return False
            self._risk = shared["risk"]
            self._benign = shared["benign"]
            self._risk_categories = shared["categories"]
            self._model = shared["model"]
            return True

    @property
    def available(self) -> bool:
        return self._load()

    def score(self, text: str) -> RiskScore:
        if not text or not text.strip() or not self._load():
            return RiskScore(available=False)
        import numpy as np

        vec = np.array(list(self._model.embed([text])))[0]
        risk_sims = self._risk @ vec
        benign_sims = self._benign @ vec
        k = min(TOP_K, len(risk_sims), len(benign_sims))
        value = float(np.sort(risk_sims)[-k:].mean() - np.sort(benign_sims)[-k:].mean())
        nearest = self._risk_categories[int(np.argmax(risk_sims))]
        return RiskScore(available=True, score=round(value, 4), flagged=value >= self.threshold, nearest_category=nearest)
