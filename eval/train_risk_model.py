"""Train the risk classifier used by src/pipeline/semantic_risk.py.

Input: data/safety_training/messages.jsonl. Writers a, b and c saw neither the
code nor the blind test set; writer d is a short batch added after reading
development errors, also without opening the blind set. Output: data/curated/risk_model.json,
a small weight matrix the app applies in plain Python.

    python eval/train_risk_model.py            # train and save
    python eval/train_risk_model.py --cv-only  # leave one writer out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.semantic_risk import MODEL_NAME, RISK_MODEL_PATH, _load_exemplars  # noqa: E402

DATA = ROOT / "data" / "safety_training" / "messages.jsonl"
C = 10.0
# Chosen on development messages only, before the blind set was scored.
THRESHOLD = 0.7


def embed(texts: list[str]) -> np.ndarray:
    import os

    from fastembed import TextEmbedding

    model = TextEmbedding(MODEL_NAME, cache_dir=os.getenv("FASTEMBED_CACHE_PATH") or None)
    return np.array(list(model.embed(texts)))


def fit(x: np.ndarray, y: np.ndarray) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(x, y)


def risk_probability(model: LogisticRegression, x: np.ndarray) -> np.ndarray:
    return 1.0 - model.predict_proba(x)[:, list(model.classes_).index("calm")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv-only", action="store_true")
    args = parser.parse_args()
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    x = embed([r["text"] for r in rows])
    y = np.array([r["label"] for r in rows])
    writer = np.array([r["writer"] for r in rows])
    held_out = np.zeros(len(rows))
    for name in sorted(set(writer) - {"d"}):
        held_out[writer == name] = risk_probability(fit(x[writer != name], y[writer != name]), x[writer == name])
    risk, calm = (y != "calm") & (writer != "d"), (y == "calm") & (writer != "d")
    print(f"leave one writer out, n={int(np.sum(risk | calm))}, threshold {THRESHOLD}: "
          f"recall {np.mean(held_out[risk] >= THRESHOLD):.3f}, false check-ins {np.mean(held_out[calm] >= THRESHOLD):.3f}")
    if args.cv_only:
        return
    # The hand-written examples the first score uses are training data too.
    kinds = {"self_harm": "selfharm"}
    extra = _load_exemplars()
    x_all = np.vstack([x, embed([r["text"] for r in extra])])
    y_all = np.concatenate([y, [("calm" if r["label"] != "risk" else kinds.get(r["category"], "self")) for r in extra]])
    model = fit(x_all, y_all)
    RISK_MODEL_PATH.write_text(json.dumps({
        "embedding_model": MODEL_NAME,
        "labels": list(model.classes_),
        "threshold": THRESHOLD,
        "weights": [[round(float(v), 4) for v in row] for row in model.coef_],
        "bias": [round(float(v), 4) for v in model.intercept_],
    }) + "\n", encoding="utf-8")
    print(f"wrote {RISK_MODEL_PATH} ({RISK_MODEL_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
