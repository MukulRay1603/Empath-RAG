"""Second-stage, escalate-only risk check based on sentence embeddings.

The regex check in safety_policy.py only catches phrasings someone wrote
down. This check compares a message with short example sentences of known
warning signs (passive ideation, hopelessness, burden, farewells, means,
self-harm) and with benign look-alikes (academic idioms, ordinary stress).

It can only make the response more cautious: when it fires on a message
the regex check let through, the planner raises the tier to at least
``high_distress`` and adds a direct check-in question with 988. It never
lowers a tier and never suppresses an intercept.

Model: BAAI/bge-small-en-v1.5 (33M params, ONNX via fastembed on a server
or transformers.js in the browser, CPU only, no API key). If fastembed is not installed or the model cannot load, the
check is skipped and the regex layer works exactly as before.

Two scores run on the same embedding, and either can flag a message:

1. Examples: mean of the 3 highest cosine similarities to risk examples
   minus the same for benign examples. The 0.04 threshold was chosen on
   eval/semantic_risk_dev.jsonl, which is separate from the eval sets.
2. Classifier: a multinomial logistic regression (data/curated/risk_model.json,
   trained by eval/train_risk_model.py) that also says what kind of risk it
   is: the student's own suicidal thoughts, self-harm, a friend, danger from
   another person, or a medical emergency.
"""

from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from .message_text import sentences

EXEMPLARS_PATH = Path(__file__).resolve().parents[2] / "data" / "curated" / "risk_exemplars.jsonl"
RISK_MODEL_PATH = EXEMPLARS_PATH.with_name("risk_model.json")
# A piece has less context, so it needs a surer score than a message.
# Chosen on development messages.
SENTENCE_THRESHOLD = 0.9
MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_THRESHOLD = 0.04
TOP_K = 3

# A flagged turn gets this reply instead of the route's template, because a
# template written for, say, exam stress can misread a message like "going
# somewhere far away for good". The question follows the first two Columbia
# Protocol (C-SSRS) screener questions. Asking directly does not raise
# suicidal thinking (Dazzi et al. 2014); see docs/CRISIS_PROTOCOL.md.
CHECKIN_TEXT = (
    "Thank you for telling me. I want to check in, because what you said can sometimes "
    "come with darker thoughts. Have you been wishing you were dead, or having thoughts of "
    "killing yourself or hurting yourself? If you are, you can call or text [988](tel:988) any time, day or night, and talk to a "
    "real person. If not, I'm glad, and we can keep talking about what's going on."
)
CHECKIN_ACTION = "If you are having thoughts of ending your life, call or text 988 to talk to a real person."


@dataclass(frozen=True)
class RiskScore:
    available: bool
    score: float = 0.0
    flagged: bool = False
    nearest_category: str = ""
    risk_probability: float = 0.0


Embedder = Callable[[list[str]], list[list[float]]]

# The fastembed model is shared by every SemanticRiskCheck in the process,
# so a new pipeline (tests, eval, a demo restart) does not load it again.
_SHARED: dict = {}
_SHARED_LOCK = threading.Lock()


def _fastembed_embedder() -> Embedder:
    from fastembed import TextEmbedding

    with _SHARED_LOCK:
        if "model" not in _SHARED:
            cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or None
            _SHARED["model"] = TextEmbedding(MODEL_NAME, cache_dir=cache_dir)
        model = _SHARED["model"]
        cache = _SHARED.setdefault("cache", {})

    def embed(texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if t not in cache]
        if missing:
            for text, vec in zip(missing, model.embed(missing)):
                if len(cache) >= 1024:  # bounded; oldest entry out first
                    cache.pop(next(iter(cache)))
                cache[text] = list(map(float, vec))
        return [cache[t] for t in texts]

    return embed


def _load_exemplars() -> list[dict]:
    return [json.loads(line) for line in EXEMPLARS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_risk_model() -> dict | None:
    if not RISK_MODEL_PATH.exists():
        return None
    return json.loads(RISK_MODEL_PATH.read_text(encoding="utf-8"))


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _top_k_mean(values: list[float], k: int) -> float:
    top = sorted(values, reverse=True)[:k]
    return sum(top) / len(top)


class SemanticRiskCheck:
    """Escalate-only risk check.

    ``embedder`` maps a list of texts to unit-length vectors. By default it
    is BAAI/bge-small-en-v1.5 through fastembed. The in-browser build passes
    vectors from the same model computed by transformers.js instead. Scoring
    is plain Python (45 examples x 384 dimensions), so it needs no numpy.
    """

    def __init__(
        self,
        threshold: float | None = None,
        enabled: bool | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        if enabled is None:
            enabled = os.getenv("EMPATHRAG_SEMANTIC_RISK", "1") != "0"
        self.enabled = enabled
        self.threshold = float(os.getenv("EMPATHRAG_SEMANTIC_RISK_THRESHOLD", threshold or DEFAULT_THRESHOLD))
        self._embedder = embedder
        self._lock = threading.Lock()
        self._loaded = False
        self._ready = False
        self._risk: list[list[float]] = []
        self._benign: list[list[float]] = []
        self._risk_categories: list[str] = []
        self._model: dict | None = None
        self.load_error = ""

    def _classify(self, vec: list[float]) -> tuple[float, str]:
        """Probability that the message is not calm, and the likeliest kind of risk."""
        if not self._model:
            return 0.0, ""
        logits = [_dot(w, vec) + b for w, b in zip(self._model["weights"], self._model["bias"])]
        peak = max(logits)
        exps = [math.exp(x - peak) for x in logits]
        probs = dict(zip(self._model["labels"], (e / sum(exps) for e in exps)))
        calm = probs.pop("calm")
        return 1.0 - calm, max(probs, key=probs.__getitem__)

    def _load(self) -> bool:
        with self._lock:
            if self._loaded:
                return self._ready
            self._loaded = True
            if not self.enabled:
                return False
            if self._embedder is None:
                try:
                    import fastembed  # noqa: F401
                except ImportError as exc:
                    self.load_error = f"fastembed not installed: {exc}"
                    return False
            try:
                embedder = self._embedder or _fastembed_embedder()
                rows = _load_exemplars()
                vectors = embedder([r["text"] for r in rows])
                self._model = _load_risk_model()
            except Exception as exc:  # model download or runtime failure: fail open to regex-only
                self.load_error = f"{type(exc).__name__}: {exc}"
                return False
            self._embedder = embedder
            self._risk = [v for v, r in zip(vectors, rows) if r["label"] == "risk"]
            self._benign = [v for v, r in zip(vectors, rows) if r["label"] != "risk"]
            self._risk_categories = [r["category"] for r in rows if r["label"] == "risk"]
            self._ready = True
            return True

    @property
    def available(self) -> bool:
        return self._load()

    def score_message(self, text: str) -> RiskScore:
        """Score the whole message, then each piece of it, and keep a flag from either.

        A risk sentence inside a long practical question is diluted when only
        the whole message is embedded.
        """
        whole = self.score(text)
        if not whole.available or whole.flagged:
            return whole
        for part in sentences(text):
            result = self.score(part)
            if result.risk_probability >= SENTENCE_THRESHOLD:
                return replace(result, flagged=True)
        return whole

    def score(self, text: str) -> RiskScore:
        if not text or not text.strip() or not self._load():
            return RiskScore(available=False)
        try:
            vec = self._embedder([text])[0]
        except Exception as exc:  # embedding failed for this message: fail open
            self.load_error = f"{type(exc).__name__}: {exc}"
            return RiskScore(available=False)
        risk_sims = [_dot(r, vec) for r in self._risk]
        benign_sims = [_dot(b, vec) for b in self._benign]
        k = min(TOP_K, len(risk_sims), len(benign_sims))
        value = _top_k_mean(risk_sims, k) - _top_k_mean(benign_sims, k)
        nearest = self._risk_categories[max(range(len(risk_sims)), key=risk_sims.__getitem__)]
        probability, kind = self._classify(vec)
        by_classifier = bool(self._model) and probability >= self._model["threshold"]
        return RiskScore(
            available=True,
            score=round(value, 4),
            flagged=value >= self.threshold or by_classifier,
            nearest_category=kind if by_classifier else nearest,
            risk_probability=round(probability, 4),
        )
