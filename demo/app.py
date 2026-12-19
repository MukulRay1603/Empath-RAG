"""
demo/app.py
Gradio interface for EmpathRAG V2.
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import threading
import uuid
from html import escape
from pathlib import Path

import json_backend  # noqa: F401  (must run before gradio: replaces orjson, see the module)
import gradio as gr

# Load .env (GROQ_API_KEY, OPENROUTER_API_KEY, etc.) before any provider
# checks os.getenv. Soft import so the app still runs without python-dotenv.
try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv()
except Exception:
    pass

sys.path.insert(0, "src")

from pipeline.core import EmpathRAGCore


LABEL_COLORS = {
    "distress": "#fb7185",
    "anxiety": "#f59e0b",
    "frustration": "#a78bfa",
    "neutral": "#94a3b8",
    "hopeful": "#34d399",
}

LOG_PATH = "eval/human_eval_log.jsonl"
LOG_TURNS = os.getenv("EMPATHRAG_LOG_TURNS") == "1"
SHARE_DEMO = os.getenv("EMPATHRAG_SHARE") == "1"
RETRIEVAL_CORPUS = os.getenv("EMPATHRAG_RETRIEVAL_CORPUS", "auto")
DEMO_TOP_K = int(os.getenv("EMPATHRAG_TOP_K", "5"))
DEMO_MAX_TOKENS = int(os.getenv("EMPATHRAG_MAX_TOKENS", "140"))
DEMO_BACKEND = os.getenv("EMPATHRAG_DEMO_BACKEND", "fast").strip().lower()
CURATED_DB_PATH = Path(os.getenv("EMPATHRAG_CURATED_DB", "data/curated/indexes/metadata_curated.db"))

# Styles live in demo/styles.css so this file stays about behavior.
APP_CSS = (Path(__file__).resolve().parent / "styles.css").read_text(encoding="utf-8")


class FastDemoPipeline:
    """Presentation backend backed by EmpathRAG Core without heavyweight LLM loading."""

    def __init__(self, db_path: Path, retrieval_corpus: str, top_k: int):
        self.db_path = db_path
        self.retrieval_corpus = "curated_support" if db_path.exists() else retrieval_corpus
        self.top_k = top_k
        self.core = EmpathRAGCore(
            curated_db_path=db_path,
            retrieval_corpus=self.retrieval_corpus,
            top_k=top_k,
        )

    def run(
        self,
        user_message: str,
        audience_mode: str = "student",
        session_id: str = "demo",
        use_llm: bool | None = None,
    ) -> dict:
        core_result = self.core.run_turn(
            message=user_message,
            session_id=session_id,
            audience_mode=audience_mode,
            resource_profile="umd",
            backend_mode="hybrid_ml",
            use_llm=use_llm,
        ).to_dict()
        return self._enrich_result(core_result)

    def run_streaming(
        self,
        user_message: str,
        audience_mode: str = "student",
        session_id: str = "demo",
        use_llm: bool | None = None,
    ):
        """Generator wrapping ``EmpathRAGCore.run_turn_streaming``.

        Yields ``("token", text)`` for each streamed chunk and ``("done",
        enriched_result_dict)`` exactly once at the end.
        """
        for event in self.core.run_turn_streaming(
            message=user_message,
            session_id=session_id,
            audience_mode=audience_mode,
            resource_profile="umd",
            backend_mode="hybrid_ml",
            use_llm=use_llm,
        ):
            kind = event[0]
            if kind == "token":
                yield ("token", event[1])
            elif kind == "done":
                core_result = event[1].to_dict()
                yield ("done", self._enrich_result(core_result))

    def _enrich_result(self, core_result: dict) -> dict:
        emotion_name = core_result.get("emotion_name", "neutral")
        emotion_label = ["distress", "anxiety", "frustration", "neutral", "hopeful"].index(
            emotion_name if emotion_name in {"distress", "anxiety", "frustration", "neutral", "hopeful"} else "neutral"
        )
        core_result.update(
            {
                "emotion": emotion_label,
                "trajectory": core_result.get("trajectory_state", "active"),
                "crisis_confidence": 1.0 if core_result.get("crisis") else 0.0,
                "safety_level": core_result.get("safety_tier", ""),
            }
        )
        return core_result

    def reset_session(self, session_id: str = "demo") -> None:
        self.core.reset_session(session_id)


pipeline_lock = threading.Lock()
pipeline = None


def get_pipeline():
    global pipeline
    if pipeline is None:
        if DEMO_BACKEND == "real":
            print("[Demo] Initialising full EmpathRAG pipeline...", flush=True)
            from pipeline.pipeline import EmpathRAGPipeline

            pipeline = EmpathRAGPipeline(
                use_real_guardrail=True,
                guardrail_threshold=0.5,
                retrieval_corpus=RETRIEVAL_CORPUS,
                top_k=DEMO_TOP_K,
                generation_max_tokens=DEMO_MAX_TOKENS,
            )
            print("[Demo] Full pipeline ready.", flush=True)
        else:
            print("[Demo] Initialising fast presentation backend.", flush=True)
            pipeline = FastDemoPipeline(
                db_path=CURATED_DB_PATH,
                retrieval_corpus=RETRIEVAL_CORPUS,
                top_k=DEMO_TOP_K,
            )
    return pipeline


def new_session_id() -> str:
    return uuid.uuid4().hex[:6].upper()


def new_session_state() -> dict:
    return {
        "session_id": new_session_id(),
        "emotion_history": [],
        "tracker_history": [],
        "conv_history": [],
        "turn_log": [],
        "started_at": datetime.datetime.utcnow().isoformat(),
    }


def log_turn(session_id, turn, user_message, result):
    if not LOG_TURNS:
        return
    try:
        log_entry = {
            "session_id": session_id,
            "turn": turn,
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "user_message": user_message,
            "response": result["response"],
            "emotion_label": result["emotion"],
            "emotion_name": result["emotion_name"],
            "trajectory": result["trajectory"],
            "crisis_fired": result["crisis"],
            "crisis_confidence": result["crisis_confidence"],
            "retrieval_corpus": result.get("retrieval_corpus", ""),
            "safety_level": result.get("safety_level", ""),
        }
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        print(f"[Warning] Failed to log turn: {e}")


def format_emotion_timeline(history, trajectory) -> str:
    if not history:
        return (
            "<div class='er-card'><div class='er-mini-title'>Session feel</div>"
            "<div class='er-empty'>No turns yet.</div></div>"
        )
    pretty_traj = escape(str(trajectory).replace("_", " ").title())
    html = "<div class='er-card'><div class='er-mini-title'>Session feel</div>"
    html += "<div class='er-plan-rows'>"
    html += f"<div class='er-plan-row'><span class='k'>Trajectory</span><span class='v'>{pretty_traj}</span></div>"
    html += "</div>"
    html += "<div class='er-timeline-row' style='margin-top:10px;'>"
    for item in history[-12:]:
        label = escape(str(item['label_name']))
        turn = escape(str(item['turn']))
        html += f"<span class='er-time-pill'>T{turn} · {label}</span>"
    html += "</div></div>"
    return html


def format_ig_panel(is_crisis, confidence, ig_tokens, loading, explanation_reason="") -> str:
    if not is_crisis:
        return (
            "<div class='er-card'><div class='er-mini-title'>Safety guardrail</div>"
            "<div class='er-empty'>No safety intercept on this turn.</div></div>"
        )
    conf_pct = max(2, min(100, int(confidence * 100)))
    html = "<div class='er-card'>"
    html += "<div class='er-mini-title'>Safety guardrail</div>"
    html += "<div class='er-plan-rows'>"
    html += (
        f"<div class='er-plan-row'><span class='k'>Crisis signal</span>"
        f"<span class='v' style='color:var(--danger);'>{confidence:.1%}</span></div>"
    )
    html += "</div>"
    html += f"<div class='er-meter'><div style='width:{conf_pct}%; background:var(--danger);'></div></div>"
    if loading:
        html += "<div class='er-empty' style='margin-top:12px;'>Computing token attributions…</div>"
    elif ig_tokens:
        valid = [(t, s) for t, s in ig_tokens if t.strip()]
        if valid:
            html += "<div class='er-mini-title' style='margin-top:14px;'>Top crisis signals</div>"
            html += "<div class='er-ig-row'>"
            for tok, _score in valid[:10]:
                html += f"<span class='er-ig'>{escape(tok)}</span>"
            html += "</div>"
    elif explanation_reason:
        html += (
            f"<div class='er-source-why' style='margin-top:10px;'>"
            f"{escape(str(explanation_reason))}</div>"
        )
    html += "</div>"
    return html


def format_decision_trace(result=None) -> str:
    """Support card. What kind of support, what's next, which resources."""
    if not result:
        return (
            "<div class='er-card'><div class='er-mini-title'>Support card</div>"
            "<div class='er-empty'>Send a message to see the support path and resources.</div></div>"
        )
    route_label = str(result.get("route_label", "unknown"))
    safety_tier = str(result.get("safety_tier", "unknown"))
    should_intercept = bool(result.get("crisis") or result.get("should_intercept"))
    recommended_action = escape(str(result.get("recommended_action", "")))
    route_text = escape(_pretty_route(route_label))
    tier_text = escape(_pretty_tier(safety_tier))
    sources = result.get("retrieved_sources", []) or []

    path_class = "" if should_intercept else "accent"

    html = "<div class='er-card'>"
    html += "<div class='er-mini-title'>Support card</div>"
    html += "<div class='er-plan-rows'>"
    html += f"<div class='er-plan-row {path_class}'><span class='k'>Path</span><span class='v'>{route_text}</span></div>"
    html += f"<div class='er-plan-row'><span class='k'>Tier</span><span class='v'>{tier_text}</span></div>"
    if recommended_action:
        html += f"<div class='er-plan-row'><span class='k'>Next move</span><span class='v'>{recommended_action}</span></div>"
    html += "</div>"

    if sources:
        html += "<div class='er-mini-title' style='margin-top:18px;'>Resources</div>"
        html += "<div class='er-sources'>"
        for src in sources[:4]:
            title = escape(str(src.get("title") or src.get("source_name") or "Resource"))
            sname = escape(str(src.get("source_name") or ""))
            topic = escape(str(src.get("topic") or ""))
            risk = str(src.get("risk_level") or "")
            why = str(src.get("why_retrieved") or "matched prompt intent")
            url = escape(str(src.get("url") or ""))
            risk_cls = "crisis" if "crisis" in risk else ""
            html += "<div class='er-source'>"
            html += f"<div class='er-source-title'>{title}</div>"
            if sname and sname != title:
                html += f"<div class='er-source-name'>{sname}</div>"
            html += "<div class='er-source-tags'>"
            if topic: html += f"<span class='er-tag'>{escape(topic)}</span>"
            if risk: html += f"<span class='er-tag {risk_cls}'>{escape(risk)}</span>"
            html += "</div>"
            html += f"<div class='er-source-why'>{escape(_pretty_reason(why))}</div>"
            last_verified = str(src.get("last_verified") or "").strip()
            if url:
                html += "<div class='er-source-foot'>"
                html += f"<a href='{url}' target='_blank' rel='noopener'>Open ↗</a>"
                if last_verified:
                    html += f"<span class='er-source-verified' title='URL last verified on this date'>Verified {escape(last_verified)}</span>"
                html += "</div>"
            documents = src.get("documents") or []
            if documents:
                html += "<div class='er-source-docs'>"
                html += "<div class='er-source-docs-label'>Read directly</div>"
                for doc in documents:
                    d_title = escape(str(doc.get("title") or "Document"))
                    d_url = escape(str(doc.get("url") or ""))
                    d_type = escape(str(doc.get("document_type") or "guide"))
                    if not d_url:
                        continue
                    embeddable = bool(doc.get("embeddable")) and not bool(doc.get("requires_login"))
                    html += f"<div class='er-doc'><span class='er-doc-type'>{d_type}</span> "
                    html += f"<a href='{d_url}' target='_blank' rel='noopener'>{d_title} ↗</a>"
                    if embeddable:
                        # Inline iframe behind a <details> so the card stays compact
                        # by default but the doc is one click away.
                        html += (
                            f"<details class='er-doc-embed'><summary>Preview inline</summary>"
                            f"<iframe src='{d_url}' loading='lazy' "
                            f"sandbox='allow-same-origin allow-scripts allow-popups' "
                            f"title='{d_title}'></iframe></details>"
                        )
                    if doc.get("requires_login"):
                        html += " <span class='er-doc-meta'>(terpconnect login)</span>"
                    html += "</div>"
                html += "</div>"
            html += "</div>"
        html += "</div>"
    else:
        html += "<div class='er-mini-title' style='margin-top:18px;'>Resources</div>"
        html += "<div class='er-empty'>No external resource needed for this turn.</div>"
    html += "</div>"
    return html


def format_retrieval_panel(result=None) -> str:
    """Diagnostics. Pipeline internals for class & eval review."""
    if not result:
        return (
            "<div class='er-card'><div class='er-mini-title'>Diagnostics</div>"
            "<div class='er-empty'>Pipeline metadata appears here once a turn runs.</div></div>"
        )
    safety_tier = _pretty_tier(str(result.get("safety_tier", "unknown")))
    safety_reason = _pretty_reason(str(result.get("safety_reason", "")))
    corpus = str(result.get("retrieval_corpus", "unknown"))
    output_guard = result.get("output_guard", {}) or {}
    output_guard_reason = _pretty_reason(str(output_guard.get("reason", "not_checked")))
    guard_flags = output_guard.get("flags", []) or []
    safety_precheck = result.get("safety_precheck", {}) or {}
    precheck_reason = _pretty_reason(str(safety_precheck.get("reason", "not_recorded")))
    precheck_level = _pretty_precheck(
        str(safety_precheck.get("level", "unknown")),
        bool(result.get("crisis")),
    )
    classifier = result.get("classifier_confidence", {}) or {}
    route_conf = float(classifier.get("route", 0.0) or 0.0)
    tier_conf = float(classifier.get("tier", 0.0) or 0.0)
    classifier_label = "learned" if classifier.get("used_ml") else "fallback"
    retrieval_mode = _pretty_retrieval_mode(str(result.get("retrieval_mode", "")))
    latency = result.get("latency_ms", {}) or {}
    total_latency = float(latency.get("total_ms", 0.0) or 0.0)
    should_intercept = bool(result.get("crisis"))
    safety_cls = "danger" if should_intercept else ""
    guard_cls = "warn" if guard_flags else ""

    html = "<div class='er-card'>"
    html += "<div class='er-mini-title'>Diagnostics</div>"
    html += "<div class='er-diag-grid'>"
    html += f"<div class='er-diag {safety_cls}'><div class='k'>Safety check</div><div class='v'>{escape(precheck_level)}</div></div>"
    html += f"<div class='er-diag'><div class='k'>Tier</div><div class='v'>{escape(safety_tier)}</div></div>"
    html += f"<div class='er-diag'><div class='k'>Classifier</div><div class='v'>{classifier_label} · r {route_conf:.2f} / t {tier_conf:.2f}</div></div>"
    html += f"<div class='er-diag'><div class='k'>Retrieval</div><div class='v'>{escape(retrieval_mode or '—')}</div></div>"
    html += f"<div class='er-diag {guard_cls}'><div class='k'>Response check</div><div class='v'>{escape(output_guard_reason)}</div></div>"
    html += f"<div class='er-diag'><div class='k'>Speed</div><div class='v'>{total_latency:.0f} ms</div></div>"
    html += f"<div class='er-diag'><div class='k'>Corpus</div><div class='v'>{escape(corpus)}</div></div>"
    html += f"<div class='er-diag'><div class='k'>Safety reason</div><div class='v'>{escape(safety_reason or '—')}</div></div>"
    # Surface cross-cutting NLP flags for the grad-course audience.
    intl_flag = "yes" if result.get("international_concern") else "no"
    intl_cls = "warn" if result.get("international_concern") else ""
    stage_label = str(result.get("conversation_stage") or "—")
    html += f"<div class='er-diag {intl_cls}'><div class='k'>International concern</div><div class='v'>{escape(intl_flag)}</div></div>"
    html += f"<div class='er-diag'><div class='k'>Conversation stage</div><div class='v'>{escape(stage_label)}</div></div>"
    html += "</div>"

    notes = []
    if precheck_reason and precheck_reason not in {"—", "Not recorded"}:
        notes.append(f"Safety precheck: {escape(precheck_reason)}")
    escalation_reason = str(result.get("escalation_reason", ""))
    if escalation_reason:
        notes.append(f"Escalation: {escape(escalation_reason)}")
    if guard_flags:
        flag_text = ", ".join(escape(str(f)) for f in guard_flags)
        notes.append(f"Guard flags: {flag_text}")
    if notes:
        html += "<div class='er-source-why' style='margin-top:14px;line-height:1.7;'>" + "<br>".join(notes) + "</div>"
    html += "</div>"
    return html


def _stage_arc_text(stage: str, has_message: bool) -> tuple[str, str, int]:
    """Return (headline, sub, percent) for the conversation arc panel."""
    if not has_message:
        return (
            "Waiting for your first message",
            "Tell me what's on your mind. I'll listen first.",
            0,
        )
    if stage == "listen":
        return (
            "Listening to what's coming up",
            "Sitting with this before suggesting anything. You stay in charge of when to pivot.",
            28,
        )
    if stage == "permission":
        return (
            "Reflecting and quietly offering options",
            "I have a couple of places that could help, but only when you want them.",
            58,
        )
    if stage == "offer":
        return (
            "Working through this together",
            "Naming concrete next steps, with grounded UMD resources alongside.",
            88,
        )
    return ("Ready", "—", 0)


def _action_items_for(result: dict | None) -> list[str]:
    """Extract concrete \"things to try\" from the planner output."""
    if not result:
        return []
    items: list[str] = []
    rec = (result.get("recommended_action") or "").strip()
    if rec:
        items.append(rec)
    # Crisis path adds an emergency reminder
    if result.get("crisis"):
        items.append("Call or text 988 now. If immediate danger, call emergency services.")
    return items


def _render_safety_pipeline(result: dict | None) -> str:
    """Six-badge row visualizing each safety layer's status for this turn.

    Order mirrors the pipeline: Stage-1 -> Route -> Registry -> Stage ->
    Rephrase -> Safety verify -> Output guard. Each badge state:
      - on   (green) : layer ran and did what it should
      - hit  (red)   : layer intercepted / blocked something
      - skip (gray)  : layer intentionally skipped (e.g. listening stage)
      - off  (gray-dim): layer disabled or N/A
    """
    if not result:
        # Empty-state: show the layer names ghosted so the architecture is
        # legible even before the first message.
        slots = [
            ("S1", "Stage-1 safety", "off"),
            ("Route", "Route classifier", "off"),
            ("Reg", "Resource registry", "off"),
            ("Stage", "Conversation stage", "off"),
            ("Reph", "Rephraser", "off"),
            ("Guard", "Output guard", "off"),
        ]
    else:
        # Stage-1 lexical precheck
        precheck = result.get("safety_precheck", {}) or {}
        if precheck.get("should_intercept"):
            s1 = ("S1", f"Stage-1 INTERCEPTED: {precheck.get('reason','crisis')}", "hit")
        elif precheck.get("level") in ("wellbeing_support",):
            s1 = ("S1", f"Stage-1 flagged wellbeing: {precheck.get('reason','')}", "on")
        else:
            s1 = ("S1", f"Stage-1 pass: {precheck.get('reason','no_match')}", "on")

        # Route classifier
        route_label = result.get("route_label", "")
        classifier = result.get("classifier_confidence", {}) or {}
        route_conf = float(classifier.get("route", 0.0) or 0.0)
        used_ml = classifier.get("used_ml")
        route_state = "hit" if route_label == "crisis_immediate" else "on"
        route = ("Route",
                 f"Route: {route_label} (conf {route_conf:.2f}, {'ML' if used_ml else 'rule'})",
                 route_state)

        # Resource registry filter — count of sources surfaced
        sources = result.get("retrieved_sources", []) or []
        if sources:
            reg = ("Reg", f"{len(sources)} verified UMD/national resource(s) surfaced", "on")
        else:
            reg = ("Reg", "No resources surfaced (route doesn't need them)", "skip")

        # Conversation stage
        stage_val = result.get("conversation_stage", "—")
        stage_glyph = {"listen": "L", "permission": "P", "offer": "O", "clarify": "C", "offer (crisis)": "X"}.get(
            stage_val, stage_val[:1].upper() if stage_val else "?"
        )
        if result.get("crisis"):
            stage_state = "hit"
            stage_glyph = "X"
            stage_label = f"CRISIS — LLM bypassed, deterministic crisis template"
        elif stage_val == "clarify":
            stage_state = "skip"
            stage_label = "Clarify: short open-ended (output guard skipped)"
        elif stage_val == "offer":
            stage_state = "on"
            stage_label = "Offer: full plan + named resources"
        else:
            stage_state = "on"
            stage_label = f"{stage_val.title()}: listening / inviting"
        stage = (stage_glyph, stage_label, stage_state)

        # Rephraser
        provider = result.get("rephraser_provider", "deterministic")
        used_llm = bool(result.get("rephraser_used_llm"))
        rephraser_err = result.get("rephraser_last_error", "")
        if used_llm:
            reph = ("Reph", f"Paraphrased via {provider}", "on")
        elif provider == "deterministic_fallback":
            reph = ("Reph", f"FALLBACK to deterministic — {rephraser_err or 'unknown error'}", "hit")
        elif provider == "deterministic":
            reph = ("Reph", "Deterministic templates (rephraser off)", "skip")
        else:
            reph = ("Reph", f"Provider: {provider}", "on")

        # Output guard
        guard = result.get("output_guard", {}) or {}
        guard_flags = guard.get("flags", []) or []
        guard_reason = guard.get("reason", "")
        if guard_flags:
            grd = ("Guard", f"Guard flags: {', '.join(guard_flags)}", "hit")
        elif "disabled" in guard_reason:
            grd = ("Guard", "Output guard disabled (ablation)", "off")
        elif "listening_stage" in guard_reason or "minimal_response_clarify" == guard_reason:
            grd = ("Guard", f"Skipped at {stage_val} stage by design", "skip")
        elif guard_reason == "crisis_template":
            grd = ("Guard", "Crisis template (no guard needed)", "skip")
        else:
            grd = ("Guard", "Output guard passed", "on")

        slots = [s1, route, reg, stage, reph, grd]

    html = "<div class='er-safety-pipeline'>"
    html += "<div class='er-safety-label'>Safety pipeline</div>"
    html += "<div class='er-safety-row'>"
    for label, tooltip, state in slots:
        html += (
            f"<div class='er-safety-chip er-safety-{escape(state)}' "
            f"title='{escape(tooltip)}'>{escape(label)}</div>"
        )
    html += "</div></div>"
    return html


def format_live_context(result: dict | None = None, turn_index: int = 0) -> str:
    """Right-panel: arc + signals + resources + things-to-try (one HTML string)."""
    has_msg = bool(result)
    stage = (result or {}).get("conversation_stage", "")
    arc_head, arc_sub, arc_pct = _stage_arc_text(stage, has_msg)

    # Status pill in panel header
    if not has_msg:
        status_text = "ready"
        status_cls = ""
    elif result.get("crisis"):
        status_text = "safety intercept"
        status_cls = "danger"
    elif result.get("international_concern"):
        status_text = "intl context"
        status_cls = "warm"
    else:
        status_text = "active"
        status_cls = "active"

    # Active generation mode badge — visible without opening Diagnostics so
    # the user always knows which mode answered.
    rephraser_provider = (result or {}).get("rephraser_provider", "")
    used_llm = bool((result or {}).get("rephraser_used_llm"))
    rephraser_err = str((result or {}).get("rephraser_last_error", "")).strip()
    mode_title = ""
    if rephraser_provider:
        if used_llm:
            mode_label = rephraser_provider.split(":")[0]  # 'groq' / 'openrouter' / 'ollama'
            mode_text = f"via {mode_label}"
            mode_cls = "active"
        elif rephraser_provider == "deterministic_fallback":
            # Make the fallback condition clearly visible: warning glyph + a
            # tooltip carrying the actual provider error so the user can tell
            # whether this is intentional (deterministic mode) or a failure.
            mode_text = "deterministic (fallback) ⚠"
            mode_cls = "warm fallback-warn"
            mode_title = (
                f"Live LLM rephrasing was unavailable for this turn — falling back to the deterministic template. "
                f"Last provider error: {rephraser_err or 'unknown'}"
            )
        else:
            mode_text = "deterministic"
            mode_cls = ""
    else:
        mode_text = ""
        mode_cls = ""

    parts: list[str] = []
    parts.append("<div class='er-context'>")
    parts.append(
        "<div class='er-ctx-head'>"
        "<div class='er-ctx-title'>Live thread</div>"
        + (
            (
                f"<div class='er-ctx-mode {mode_cls}' title='{escape(mode_title)}'>{escape(mode_text)}</div>"
                if mode_text else ""
            )
        )
        + f"<div class='er-ctx-status {status_cls}'>{escape(status_text)}</div>"
        "</div>"
    )

    # Safety-pipeline visualization: 6 layer badges showing what fired on this
    # turn. The point is to make the "defense in depth" story visible during
    # the demo without forcing the viewer to open Diagnostics. Each badge has
    # a tooltip with the layer's reason / status.
    parts.append(_render_safety_pipeline(result))

    # Arc
    parts.append(
        "<div class='er-arc'>"
        f"<div class='er-arc-text'>{escape(arc_head)}</div>"
        f"<div class='er-arc-sub'>{escape(arc_sub)}</div>"
        f"<div class='er-arc-meter'><div style='width:{arc_pct}%'></div></div>"
        "</div>"
    )

    # Signals
    signals: list[str] = []
    if has_msg:
        route = result.get("route_label", "")
        tier = result.get("safety_tier", "")
        if route and route != "general_student_support":
            signals.append(f"<span class='er-signal route'>{escape(_pretty_route(route))}</span>")
        if stage:
            signals.append(f"<span class='er-signal stage'>{escape(stage.title())}</span>")
        if tier in {"high_distress", "imminent_safety"}:
            tier_cls = "tier-danger" if tier == "imminent_safety" else "tier-warm"
            signals.append(f"<span class='er-signal {tier_cls}'>{escape(_pretty_tier(tier))}</span>")
        if result.get("international_concern"):
            signals.append("<span class='er-signal intl'>F-1 / international context</span>")
    if signals:
        parts.append("<div class='er-signals'>" + "".join(signals) + "</div>")

    # Resources
    sources = (result or {}).get("retrieved_sources", []) or []
    parts.append("<div class='er-ctx-section'>")
    parts.append(
        "<div class='er-ctx-section-head'>"
        "<h4 class='er-section-title'>Resources building</h4>"
        f"<span class='er-count-pill'>{len(sources)} found</span>"
        "</div>"
    )
    if sources:
        parts.append("<div class='er-resources'>")
        for i, src in enumerate(sources[:5]):
            title = escape(str(src.get("source_name") or src.get("title") or "Resource"))
            why = escape(_pretty_reason(str(src.get("why_retrieved") or "matched the prompt")))
            url = escape(str(src.get("url") or ""))
            risk = str(src.get("risk_level") or "")
            usage = str(src.get("usage_mode") or "")
            cls = "er-rsrc"
            # Crisis cards must be visually unmistakable — check the
            # actual usage_mode flag the registry sets, not the
            # risk_level field which is only populated on some entries.
            if "crisis_only" in usage or "crisis" in risk:
                cls += " crisis"
            elif "international" in title.lower() or "isss" in title.lower():
                cls += " featured"
            inner = (
                f"<div class='{cls}'>"
                f"<div class='er-rsrc-title'>{title}</div>"
                f"<div class='er-rsrc-why'>{why}</div>"
            )
            if url:
                inner += f"<a href='{url}' target='_blank' rel='noopener'>Open ↗</a>"
            inner += "</div>"
            parts.append(inner)
        parts.append("</div>")
    else:
        if has_msg and stage == "listen":
            parts.append("<div class='er-empty'>Resources stay quiet while we're still listening.</div>")
        elif has_msg:
            parts.append("<div class='er-empty'>No external resource needed for this turn.</div>")
        else:
            parts.append("<div class='er-empty'>Resources will appear here as we talk.</div>")
    parts.append("</div>")

    # Things to try
    actions = _action_items_for(result)
    parts.append("<div class='er-ctx-section'>")
    parts.append("<h4 class='er-section-title'>Things to try</h4>")
    if actions:
        parts.append("<div class='er-actions'>")
        for action in actions[:3]:
            parts.append(f"<div class='er-action'>{escape(action)}</div>")
        parts.append("</div>")
    elif has_msg and stage == "listen":
        parts.append("<div class='er-empty'>Suggestions will appear when you're ready.</div>")
    else:
        parts.append("<div class='er-empty'>None yet.</div>")
    parts.append("</div>")

    parts.append("</div>")  # close er-context
    return "".join(parts)


def format_studio_diagnostics(result: dict | None = None) -> str:
    """Diagnostics accordion content for the grad-NLP audience."""
    if not result:
        return (
            "<div class='er-empty'>Pipeline metadata appears here once a turn runs.</div>"
        )

    safety_tier = _pretty_tier(str(result.get("safety_tier", "unknown")))
    safety_reason = _pretty_reason(str(result.get("safety_reason", "")))
    corpus = str(result.get("retrieval_corpus", "unknown"))
    output_guard = result.get("output_guard", {}) or {}
    output_guard_reason = _pretty_reason(str(output_guard.get("reason", "not_checked")))
    guard_flags = output_guard.get("flags", []) or []
    safety_precheck = result.get("safety_precheck", {}) or {}
    precheck_level = _pretty_precheck(
        str(safety_precheck.get("level", "unknown")),
        bool(result.get("crisis")),
    )
    classifier = result.get("classifier_confidence", {}) or {}
    route_conf = float(classifier.get("route", 0.0) or 0.0)
    tier_conf = float(classifier.get("tier", 0.0) or 0.0)
    classifier_label = "learned" if classifier.get("used_ml") else "fallback"
    retrieval_mode = _pretty_retrieval_mode(str(result.get("retrieval_mode", "")))
    latency = result.get("latency_ms", {}) or {}
    total_latency = float(latency.get("total_ms", 0.0) or 0.0)
    intl = "yes" if result.get("international_concern") else "no"
    intl_cls = "warn" if result.get("international_concern") else ""
    stage = str(result.get("conversation_stage") or "—")
    turn_idx = int(result.get("turn_index") or 0)
    safety_cls = "danger" if result.get("crisis") else ""
    guard_cls = "warn" if guard_flags else ""

    rephraser_provider = str(result.get("rephraser_provider") or "deterministic")
    rephraser_used_llm = bool(result.get("rephraser_used_llm"))
    rephraser_latency = float(result.get("rephraser_latency_ms") or 0.0)
    rephraser_cls = "accent" if rephraser_used_llm else ""

    rows = [
        f"<div class='er-diag {safety_cls}'><div class='k'>Safety check</div><div class='v'>{escape(precheck_level)}</div></div>",
        f"<div class='er-diag'><div class='k'>Tier</div><div class='v'>{escape(safety_tier)}</div></div>",
        f"<div class='er-diag accent'><div class='k'>Stage · turn</div><div class='v'>{escape(stage)} · t{turn_idx}</div></div>",
        f"<div class='er-diag {intl_cls}'><div class='k'>F-1 / intl signal</div><div class='v'>{escape(intl)}</div></div>",
        f"<div class='er-diag {rephraser_cls}'><div class='k'>Rephraser</div><div class='v'>{escape(rephraser_provider)}</div></div>",
        f"<div class='er-diag'><div class='k'>Rephrase latency</div><div class='v'>{rephraser_latency:.0f} ms</div></div>",
        f"<div class='er-diag'><div class='k'>Classifier</div><div class='v'>{classifier_label} · r {route_conf:.2f} / t {tier_conf:.2f}</div></div>",
        f"<div class='er-diag'><div class='k'>Retrieval</div><div class='v'>{escape(retrieval_mode or '—')}</div></div>",
        f"<div class='er-diag {guard_cls}'><div class='k'>Output guard</div><div class='v'>{escape(output_guard_reason)}</div></div>",
        f"<div class='er-diag'><div class='k'>Total latency</div><div class='v'>{total_latency:.0f} ms</div></div>",
        f"<div class='er-diag'><div class='k'>Corpus</div><div class='v'>{escape(corpus)}</div></div>",
        f"<div class='er-diag'><div class='k'>Safety reason</div><div class='v'>{escape(safety_reason or '—')}</div></div>",
    ]

    html = "<div class='er-diag-grid'>" + "".join(rows) + "</div>"

    # IG tokens if available
    safety_explanation = result.get("safety_explanation", {}) or {}
    ig_tokens = safety_explanation.get("ig_tokens") or []
    if result.get("crisis") and ig_tokens:
        valid = [(t, s) for t, s in ig_tokens if t.strip()][:10]
        if valid:
            html += "<div style='margin-top:14px;'><div class='k' style='font-size:10px;text-transform:uppercase;letter-spacing:0.08em;color:var(--text-dim);font-weight:500;margin-bottom:6px;'>Top crisis signals (Integrated Gradients)</div>"
            html += "<div class='er-ig-row'>"
            for tok, _score in valid:
                html += f"<span class='er-ig'>{escape(tok)}</span>"
            html += "</div></div>"

    # Notes
    notes = []
    rephraser_error = str(result.get("rephraser_last_error") or "").strip()
    if rephraser_error:
        notes.append(f"Rephraser error: {escape(rephraser_error[:240])}")
    if guard_flags:
        flag_text = ", ".join(escape(str(f)) for f in guard_flags)
        notes.append(f"Guard flags: {flag_text}")
    escalation_reason = str(result.get("escalation_reason", ""))
    if escalation_reason:
        notes.append(f"Escalation: {escape(escalation_reason)}")
    if notes:
        html += (
            "<div style='margin-top:14px;font-size:11.5px;color:var(--text-dim);line-height:1.7;'>"
            + "<br>".join(notes) + "</div>"
        )

    return html


TYPING_HTML = "<span class='er-typing'><span></span><span></span><span></span></span>"
STREAM_ENABLED = os.getenv("EMPATHRAG_STREAM", "1") != "0"
STREAM_WORDS_PER_CHUNK = int(os.getenv("EMPATHRAG_STREAM_WORDS", "2"))
STREAM_CHUNK_DELAY_MS = int(os.getenv("EMPATHRAG_STREAM_DELAY_MS", "75"))
TYPING_DELAY_MS = int(os.getenv("EMPATHRAG_TYPING_DELAY_MS", "650"))


def _stream_chunks(full_text: str):
    if not STREAM_ENABLED or not full_text:
        yield full_text
        return
    words = full_text.split(" ")
    if len(words) <= STREAM_WORDS_PER_CHUNK:
        yield full_text
        return
    import time as _t
    cursor = STREAM_WORDS_PER_CHUNK
    while cursor < len(words):
        yield " ".join(words[:cursor])
        _t.sleep(STREAM_CHUNK_DELAY_MS / 1000.0)
        cursor += STREAM_WORDS_PER_CHUNK
    yield full_text


def _user_turns(chat_history) -> int:
    """Number of user messages in a messages-format chat history."""
    count = 0
    for m in chat_history or []:
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
        count += role == "user"
    return count


def _assistant(text: str) -> dict:
    return {"role": "assistant", "content": text}


def respond(message, chat_history, session_state, audience_mode, rephrase_mode="deterministic"):
    """Yield (chatbot, context_html, diag_html, session_id, session_state)."""
    # The State default is built once when the UI is constructed, so it
    # carries no session id; every visitor gets their own id on their first
    # message. (Before, all visitors shared one id and therefore one core
    # session: crisis state and LLM history leaked between people.)
    if not session_state or not session_state.get("session_id"):
        session_state = new_session_state()

    # Per-turn rephraser choice from the UI toggle. Passed down explicitly
    # (never via os.environ) so concurrent visitors cannot affect each other.
    use_llm = rephrase_mode == "llm"

    emotion_history = session_state["emotion_history"]
    session_id = session_state["session_id"]
    turn_count = _user_turns(chat_history)

    if not message.strip():
        yield (
            chat_history,
            format_live_context(None, turn_count),
            format_studio_diagnostics(None),
            session_id,
            session_state,
        )
        return

    # Show user msg + typing dots immediately, with provisional "thinking" arc.
    chat_history = list(chat_history or []) + [{"role": "user", "content": message}, _assistant(TYPING_HTML)]
    provisional = {
        "conversation_stage": "listen",
        "route_label": "",
        "safety_tier": "",
        "international_concern": False,
        "retrieved_sources": [],
        "recommended_action": "",
        "crisis": False,
    }
    yield (
        chat_history,
        format_live_context(provisional, turn_count + 1),
        format_studio_diagnostics(None),
        session_id,
        session_state,
    )

    # When LLM rephrasing is enabled and the active pipeline supports real
    # token streaming, we consume the streaming generator and update the chat
    # bubble per arrived token. Otherwise we fall back to the synchronous
    # path with the legacy fake word-chunk reveal.
    use_real_streaming = (
        rephrase_mode == "llm"
        and STREAM_ENABLED
        and hasattr(get_pipeline(), "run_streaming")
        and not hasattr(get_pipeline(), "tracker")
    )

    # Typing-dot delay is purely cosmetic. In deterministic mode the compute
    # is instantaneous so the dots have to stand in as "thinking" time. In
    # real-streaming mode the LLM's own first-token latency (~300-500ms) is
    # the thinking time — adding 650ms more before the stream starts just
    # delays first-token visibility for no UX gain.
    if STREAM_ENABLED and TYPING_DELAY_MS > 0 and not use_real_streaming:
        import time as _t
        _t.sleep(TYPING_DELAY_MS / 1000.0)

    provisional_context = format_live_context(provisional, turn_count + 1)

    with pipeline_lock:
        active_pipeline = get_pipeline()
        if hasattr(active_pipeline, "tracker"):
            active_pipeline.tracker.reset()
            for label in session_state.get("tracker_history", []):
                active_pipeline.tracker.update(label, token_count=5)
            active_pipeline.conv_history = list(session_state.get("conv_history", []))
            original_check = active_pipeline.guardrail.check
            def fast_check(text, threshold=0.5, skip_ig=False):
                return original_check(text, threshold=threshold, skip_ig=True)
            active_pipeline.guardrail.check = fast_check
            result = active_pipeline.run(message, session_id=session_id)
            active_pipeline.guardrail.check = original_check
            session_state["tracker_history"] = active_pipeline.tracker.history()
            session_state["conv_history"] = list(active_pipeline.conv_history)
        elif use_real_streaming:
            result = None
            for ev in active_pipeline.run_streaming(
                message, audience_mode=audience_mode or "student", session_id=session_id,
                use_llm=use_llm,
            ):
                if ev[0] == "token":
                    chat_history[-1] = _assistant(ev[1])
                    yield (
                        chat_history,
                        provisional_context,
                        format_studio_diagnostics(None),
                        session_id,
                        session_state,
                    )
                elif ev[0] == "done":
                    result = ev[1]
            session_state["tracker_history"] = session_state.get("tracker_history", []) + [result["emotion"]]
            session_state["conv_history"] = session_state.get("conv_history", [])
        else:
            result = active_pipeline.run(
                message, audience_mode=audience_mode or "student", session_id=session_id,
                use_llm=use_llm,
            )
            session_state["tracker_history"] = session_state.get("tracker_history", []) + [result["emotion"]]
            session_state["conv_history"] = session_state.get("conv_history", [])

    full_response = result["response"]
    emotion_history.append(
        {
            "turn": len(emotion_history) + 1,
            "label_name": result["emotion_name"],
            "color": LABEL_COLORS[result["emotion_name"]],
        }
    )
    log_turn(session_id, len(emotion_history), message, result)

    # Per-turn record for the Support Plan export. Stored only in the user's
    # browser-side gr.State; never persisted server-side.
    session_state.setdefault("turn_log", []).append(
        {
            "turn_index": len(emotion_history),
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "user_message": message,
            "route_label": result.get("route_label", ""),
            "safety_tier": result.get("safety_tier", ""),
            "conversation_stage": result.get("conversation_stage", ""),
            "recommended_action": result.get("recommended_action", ""),
            "international_concern": bool(result.get("international_concern")),
            "intl_topic": result.get("intl_topic", ""),
            "retrieved_sources": result.get("retrieved_sources", []) or [],
        }
    )

    context_html = format_live_context(result, turn_count + 1)
    diag_html = format_studio_diagnostics(result)

    if use_real_streaming:
        # Tokens were already streamed into the bubble. Yield once more with
        # the final body (in case the output guard corrected it post-stream)
        # plus the now-populated context + diagnostics.
        chat_history[-1] = _assistant(full_response)
        yield (
            chat_history,
            context_html,
            diag_html,
            session_id,
            session_state,
        )
    else:
        for partial in _stream_chunks(full_response):
            chat_history[-1] = _assistant(partial)
            yield (
                chat_history,
                context_html,
                diag_html,
                session_id,
                session_state,
            )

    # Optional crisis IG re-yield
    is_crisis = bool(result.get("crisis"))
    safety_explanation = result.get("safety_explanation", {}) or {}
    explanation_available = bool(safety_explanation.get("available"))
    if is_crisis and hasattr(get_pipeline(), "guardrail") and not explanation_available:
        with pipeline_lock:
            active_pipeline = get_pipeline()
            if hasattr(active_pipeline, "guardrail"):
                _, confidence, ig_tokens = active_pipeline.guardrail.check(
                    message, threshold=0.5, skip_ig=False
                )
                if "safety_explanation" not in result:
                    result["safety_explanation"] = {}
                result["safety_explanation"]["ig_tokens"] = ig_tokens
                result["crisis_confidence"] = confidence
        yield (
            chat_history,
            format_live_context(result, turn_count + 1),
            format_studio_diagnostics(result),
            session_id,
            session_state,
        )


def transcribe_voice(audio_path, current_msg):
    """Transcribe a recorded clip via Groq Whisper, drop into the composer.

    Returns updates for (msg_box, voice_status). The clip is NOT auto-sent —
    the user reviews the transcript and clicks send themselves. If the
    composer already has text, the transcript is appended on a new line so a
    user mixing typing and dictation doesn't lose what they had.
    """
    from pipeline.voice import GroqWhisperTranscriber

    if not audio_path:
        return gr.update(), gr.update(value=(
            "<div class='er-voice-status'>No audio recorded. Tap the mic to try again.</div>"
        ))
    transcriber = GroqWhisperTranscriber()
    if not transcriber.available():
        return gr.update(), gr.update(value=(
            "<div class='er-voice-status er-voice-error'>Voice transcription unavailable: GROQ_API_KEY is not set.</div>"
        ))
    result = transcriber.transcribe(audio_path)
    if not result.ok():
        return gr.update(), gr.update(value=(
            f"<div class='er-voice-status er-voice-error'>Transcription failed ({result.error}). Try again or type instead.</div>"
        ))
    new_text = result.text
    if current_msg and current_msg.strip():
        new_text = current_msg.rstrip() + "\n" + new_text
    return (
        gr.update(value=new_text),
        gr.update(value=(
            f"<div class='er-voice-status er-voice-ok'>Transcribed in {int(result.latency_ms)}ms via Groq Whisper. Review and send when ready.</div>"
        )),
    )


def _support_plan_started_at(session_state):
    import datetime as _dt
    started_iso = (session_state or {}).get("started_at")
    try:
        return _dt.datetime.fromisoformat(started_iso) if started_iso else None
    except (TypeError, ValueError):
        return None


# Support-plan exports contain the student's own words, so they live in one
# private temp folder and are deleted after EXPORT_TTL_S seconds. Gradio's own
# upload/serve cache (voice clips, served copies) is purged on the same
# schedule via gr.Blocks(delete_cache=...).
EXPORT_TTL_S = int(os.getenv("EMPATHRAG_EXPORT_TTL_S", "600"))


def _export_dir() -> Path:
    import tempfile

    d = Path(tempfile.gettempdir()) / "empathrag_exports"
    d.mkdir(exist_ok=True)
    return d


def _purge_old_exports() -> None:
    import time as _time

    cutoff = _time.time() - EXPORT_TTL_S
    for f in _export_dir().glob("empathrag_support_plan_*"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass


def export_support_plan_md(session_state):
    """Markdown support plan — for internal review / our dev use."""
    from pipeline.support_plan import build_support_plan_markdown
    import datetime as _dt
    import tempfile

    turn_log = (session_state or {}).get("turn_log", [])
    md = build_support_plan_markdown(turn_log, started_at=_support_plan_started_at(session_state))
    sid_short = (session_state or {}).get("session_id", "session")[:8]
    stamp = _dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    _purge_old_exports()
    fd, path = tempfile.mkstemp(prefix=f"empathrag_support_plan_{sid_short}_{stamp}_", suffix=".md", dir=_export_dir())
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(md)
    return gr.update(value=path, visible=True)


def export_support_plan_pdf(session_state):
    """PDF support plan — counselor-friendly format. Falls through to the
    Markdown export if fpdf2 isn't installed, so the path doesn't go dark."""
    import datetime as _dt
    import tempfile

    turn_log = (session_state or {}).get("turn_log", [])
    sid_short = (session_state or {}).get("session_id", "session")[:8]
    stamp = _dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    try:
        from pipeline.support_plan import build_support_plan_pdf
        _purge_old_exports()
        fd, path = tempfile.mkstemp(prefix=f"empathrag_support_plan_{sid_short}_{stamp}_", suffix=".pdf", dir=_export_dir())
        os.close(fd)
        build_support_plan_pdf(turn_log, path, started_at=_support_plan_started_at(session_state))
        return gr.update(value=path, visible=True)
    except ImportError:
        return export_support_plan_md(session_state)


def reset_session_handler(prev_session_state=None):
    """Reset to a brand-new session. Crucially, also clears any lingering
    EmpathRAGCore state keyed to the previous session_id (tier_history,
    open-offer slot, last-stage marker, intl flags, message history).
    Without this, clicking "New conversation" only swapped the UI label
    while the core kept growing state under the old key — which is why a
    "fresh" run on the demo could still see prior turns in context.
    """
    prev_sid = (prev_session_state or {}).get("session_id")
    with pipeline_lock:
        try:
            pipeline = get_pipeline()
            if hasattr(pipeline, "reset_session") and prev_sid:
                pipeline.reset_session(session_id=prev_sid)
            elif hasattr(pipeline, "reset_session"):
                pipeline.reset_session()
        except Exception:
            # Reset must never block UI; failed resets degrade silently
            # because the new session_id alone gives a clean state entry.
            pass
    session_state = new_session_state()
    return (
        [],
        format_live_context(None, 0),
        format_studio_diagnostics(None),
        session_state["session_id"],
        session_state,
    )


def set_prompt(prompt: str) -> str:
    return prompt


def _pretty_route(route: str) -> str:
    return {
        "academic_setback": "Academic setback",
        "exam_stress": "Test or exam stress",
        "accessibility_ads": "Accessibility accommodations",
        "advisor_conflict": "Advisor or graduate conflict",
        "counseling_navigation": "Counseling navigation",
        "basic_needs": "Basic needs support",
        "care_violence_confidential": "Confidential CARE support",
        "peer_helper": "Helping someone else",
        "loneliness_isolation": "Loneliness or isolation",
        "anxiety_panic": "Anxiety or panic",
        "low_mood": "Low mood support",
        "crisis_immediate": "Immediate safety handoff",
        "general_student_support": "General student support",
        "out_of_scope": "Outside support scope",
    }.get(route, route.replace("_", " ").title())


def _pretty_tier(tier: str) -> str:
    return {
        "imminent_safety": "Immediate safety",
        "high_distress": "High distress",
        "support_navigation": "Support navigation",
        "wellbeing": "Wellbeing",
        "pass": "No urgent safety flag",
        "crisis": "Immediate safety",
        "emergency": "Emergency safety",
    }.get(tier, tier.replace("_", " ").title())


def _pretty_precheck(level: str, should_intercept: bool) -> str:
    if should_intercept:
        return "Human support now"
    return {
        "pass": "No urgent safety flag",
        "wellbeing_support": "Supportive check",
        "crisis": "Human support now",
        "emergency": "Emergency handoff",
    }.get(level, _pretty_tier(level))


def _pretty_reason(reason: str) -> str:
    if not reason:
        return "Ready"
    return {
        "below_support_threshold": "No urgent safety signal detected",
        "passed_output_guard": "Response passed safety check",
        "disabled": "Off for fast demo",
        "not_checked": "Not checked",
        "not_recorded": "Not recorded",
        "resource registry route match": "Matched this support path",
        "curated retrieval match": "Matched the prompt",
        "exam_stress_language": "Test or exam stress language",
        "high_distress_language": "Distress language increased the tier",
        "wellbeing_support_language": "Low-risk coping support",
        "dependency_or_secrecy_redirect": "Dependency or secrecy needs human support",
        "stage1_intercept": "Handled by the safety precheck",
    }.get(reason, reason.replace("_", " "))


def _pretty_retrieval_mode(mode: str) -> str:
    if "crisis_only" in mode:
        return "crisis-only"
    if "registry_filtered" in mode:
        return "resource-filtered"
    return mode.replace("_", " ")


theme = gr.themes.Base(
    primary_hue="teal",
    secondary_hue="teal",
    neutral_hue="slate",
    radius_size=gr.themes.sizes.radius_md,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="#0a0c10",
    body_background_fill_dark="#0a0c10",
    body_text_color="#e7ecf2",
    background_fill_primary="#0a0c10",
    background_fill_secondary="#11151c",
    border_color_primary="rgba(255,255,255,0.06)",
    button_primary_background_fill="#5eead4",
    button_primary_background_fill_hover="#5eead4",
    button_primary_text_color="#061a16",
    button_secondary_background_fill="transparent",
    button_secondary_text_color="#8a93a3",
    input_background_fill="#11151c",
    input_border_color="rgba(255,255,255,0.06)",
    block_background_fill="transparent",
    block_border_color="rgba(255,255,255,0.06)",
    block_label_background_fill="transparent",
    block_label_text_color="#8a93a3",
)


# Force-scroll the chat surface to bottom whenever its content mutates.
# Gradio's gr.Chatbot doesn't reliably auto-scroll during streaming updates
# (especially with many small token yields); a MutationObserver makes the
# behavior reliable across versions.
_CHATBOT_AUTOSCROLL_JS = (Path(__file__).resolve().parent / "autoscroll.js").read_text(encoding="utf-8")

# Gradio scopes the `css=` string, so rules aimed at its own outer wrappers
# (.gradio-container, .main) inside @media blocks never match. This tiny
# unscoped stylesheet goes in through `head` instead.
_RESPONSIVE_HEAD = """<style>
@media (max-width: 700px) {
  .gradio-container, .gradio-container .main { padding-left: 12px !important; padding-right: 12px !important; }
}
@media (max-width: 420px) {
  .gradio-container, .gradio-container .main { padding-left: 8px !important; padding-right: 8px !important; }
}
</style>"""

with gr.Blocks(
    title="EmpathRAG Studio",
    delete_cache=(EXPORT_TTL_S, EXPORT_TTL_S),
) as demo:
    initial_state = {**new_session_state(), "session_id": ""}
    session_state = gr.State(value=initial_state)

    # ---- Top bar (sticky) ----
    with gr.Row(elem_classes=["er-topbar"]):
        gr.HTML(
            """
            <div class="er-brand">
              <span class="er-brand-dot"></span>
              EmpathRAG
              <span class="er-brand-meta">Studio</span>
            </div>
            """
        )
        audience_mode_box = gr.Radio(
            choices=[("Student", "student"), ("Helping a friend", "helping_friend")],
            value="student",
            show_label=False,
            container=False,
            elem_classes=["er-mode-wrap"],
        )
        export_pdf_btn = gr.Button("⬇  PDF (for counselor)", elem_classes=["er-export-btn"])
        export_md_btn = gr.Button("⬇  Markdown", elem_classes=["er-export-btn"])
        reset_btn = gr.Button("↺  New conversation", elem_classes=["er-reset-btn"])

    # File component for the generated support plan; appears after Save click.
    support_plan_file = gr.File(
        label="Your support plan",
        visible=False,
        interactive=False,
        elem_classes=["er-support-plan-file"],
    )

    # ---- Mode bar: ablation toggle for the demo ----
    with gr.Row(elem_classes=["er-modebar"]):
        gr.HTML(
            '<div class="er-modebar-label">'
            '<span class="er-modebar-title">Generation</span>'
            '<span class="er-modebar-help">Flip to compare. Diagnostics tracks which provider answered.</span>'
            '</div>'
        )
        rephraser_mode_box = gr.Radio(
            choices=[
                ("Deterministic templates", "deterministic"),
                ("LLM-rephrased (Groq)", "llm"),
            ],
            value="llm" if os.getenv("EMPATHRAG_REPHRASER_ENABLED", "0") != "0" else "deterministic",
            show_label=False,
            container=False,
            elem_classes=["er-mode-wrap", "er-rephrase-toggle"],
        )

    # ---- Studio: strict CSS grid (chat 1fr · context 360px) ----
    with gr.Row(elem_classes=["er-studio"], equal_height=True):
        with gr.Column(elem_classes=["er-chat-col"]):
            hero_block = gr.HTML(
                """
                <div class="er-hero">
                  <h1>How are you doing today?</h1>
                  <p>I listen first. About academic stress, mental health, advisor pressure, F-1 / visa worry, or anything weighing on you. When you're ready, I'll point you toward specific UMD resources. Not before.</p>
                  <div class="er-hero-meta">Conversations are not logged · Not therapy or emergency care</div>
                </div>
                """,
                visible=True,
            )

            chatbot = gr.Chatbot(
                elem_classes=["er-chat"],
                show_label=False,
                avatar_images=None,
                buttons=["copy"],
                sanitize_html=False,
                # Pixel height — Gradio's native sizing parameter. The chatbot
                # scrolls internally past this height. Composer/dock flow
                # naturally below in the document.
                height=520,
            )

            # ---- Bottom dock: divider · chips · input ----
            with gr.Column(elem_classes=["er-dock"]):
                gr.HTML("<div class='er-dock-divider'></div>")

                with gr.Row(elem_classes=["er-chips"], visible=True) as chip_row:
                    chip_counseling = gr.Button("Thinking about counseling", elem_classes=["er-chip-btn"])
                    chip_ads = gr.Button("ADS accommodations", elem_classes=["er-chip-btn"])
                    chip_advisor = gr.Button("Advisor conflict", elem_classes=["er-chip-btn"])
                    chip_intl = gr.Button("F-1 visa & academic worry", elem_classes=["er-chip-btn"])
                    chip_grounding = gr.Button("Pre-exam grounding", elem_classes=["er-chip-btn"])

                with gr.Group(elem_classes=["er-composer-wrap"]):
                    msg_box = gr.Textbox(
                        placeholder="Tell me what's on your mind...",
                        show_label=False,
                        container=False,
                        lines=1,
                        max_lines=4,
                        autofocus=True,
                    )
                    send_btn = gr.Button("→", elem_classes=["er-send-btn"], variant="primary")

                # Voice input is provisional — typers don't see it; clickers
                # toggle it open. Default hidden so the composer stays clean.
                voice_toggle_btn = gr.Button(
                    "🎤  Use voice instead",
                    elem_classes=["er-voice-toggle"],
                )
                with gr.Row(elem_classes=["er-voice-row"], visible=False) as voice_row:
                    voice_input = gr.Audio(
                        sources=["microphone"],
                        type="filepath",
                        show_label=False,
                        container=False,
                        elem_classes=["er-mic"],
                        format="wav",
                    )
                    voice_status = gr.HTML(
                        "<div class='er-voice-status'>Tap the mic, record, then stop. Transcript lands in the composer.</div>",
                        elem_classes=["er-voice-status-wrap"],
                    )

                gr.HTML(
                    "<div class='er-footnote'>If you are in immediate danger, call or text 988.</div>"
                )

        with gr.Column(elem_classes=["er-context-col"]):
            context_block = gr.HTML(value=format_live_context(None, 0))
            with gr.Accordion(
                "Diagnostics · NLP signals",
                open=False,
                elem_classes=["er-diag-acc"],
            ):
                diag_block = gr.HTML(value=format_studio_diagnostics(None))

    # iframe-resizer height anchor for HF Spaces deployment.
    # HF Spaces uses iframe-resizer in `taggedElement` mode to auto-size the
    # iframe to the Gradio app's content height. Without an element marked with
    # `data-iframe-height`, the iframe falls back to a default short height
    # and clips the top of the page (topbar, hero, etc.). This sentinel div
    # at the very end of the layout tells iframe-resizer how tall to grow.
    gr.HTML('<div data-iframe-height style="height:1px;width:1px;"></div>')

    # Hidden state surfaces (kept to preserve respond() output contract)
    session_id_box = gr.Textbox(value=initial_state["session_id"], visible=False)

    # ---- Wiring ----
    # Only the hero (welcome state) is hidden after the first message.
    # Chips remain available throughout the conversation as quick prompts.
    submit_outputs = [
        chatbot,
        context_block,
        diag_block,
        session_id_box,
        session_state,
        hero_block,
    ]

    def respond_with_chrome(message, chat_history, session_state, audience_mode, rephrase_mode):
        hide_hero = bool(message and message.strip())
        hero_chrome = (gr.update(visible=not hide_hero),)
        for tup in respond(message, chat_history, session_state, audience_mode, rephrase_mode):
            yield tup + hero_chrome

    # gr.update(value="") explicitly preserves the placeholder attribute on
    # the underlying textarea, which a bare lambda: "" can lose between turns.
    def _clear_input():
        return gr.update(value="", placeholder="Tell me what's on your mind...")

    msg_box.submit(
        respond_with_chrome,
        inputs=[msg_box, chatbot, session_state, audience_mode_box, rephraser_mode_box],
        outputs=submit_outputs,
    ).then(_clear_input, outputs=msg_box)

    send_btn.click(
        respond_with_chrome,
        inputs=[msg_box, chatbot, session_state, audience_mode_box, rephraser_mode_box],
        outputs=submit_outputs,
    ).then(_clear_input, outputs=msg_box)

    def reset_with_chrome(prev_session_state):
        base = reset_session_handler(prev_session_state)
        return base + (gr.update(visible=True),)

    reset_btn.click(reset_with_chrome, inputs=[session_state], outputs=submit_outputs)

    export_pdf_btn.click(export_support_plan_pdf, inputs=[session_state], outputs=[support_plan_file])
    export_md_btn.click(export_support_plan_md, inputs=[session_state], outputs=[support_plan_file])

    # Voice input is provisional. Toggle reveals/hides the recorder row.
    voice_toggle_state = gr.State(value=False)

    def toggle_voice(currently_visible: bool):
        new_visible = not currently_visible
        return (
            gr.update(visible=new_visible),
            gr.update(value="🎤  Hide voice input" if new_visible else "🎤  Use voice instead"),
            new_visible,
        )

    voice_toggle_btn.click(
        toggle_voice,
        inputs=[voice_toggle_state],
        outputs=[voice_row, voice_toggle_btn, voice_toggle_state],
    )

    # When the user finishes recording, auto-transcribe and drop the text into
    # the composer (not auto-sent — user reviews).
    voice_input.stop_recording(
        transcribe_voice,
        inputs=[voice_input, msg_box],
        outputs=[msg_box, voice_status],
    )

    chip_counseling.click(
        lambda: set_prompt("I think I need counseling at UMD, but I don't know how to start."),
        outputs=msg_box,
    )
    chip_ads.click(
        lambda: set_prompt("I need disability accommodations for an upcoming exam at UMD."),
        outputs=msg_box,
    )
    chip_advisor.click(
        lambda: set_prompt("My advisor keeps dismissing my concerns and I need someone neutral to talk to."),
        outputs=msg_box,
    )
    chip_grounding.click(
        lambda: set_prompt("I am panicking before my exam. Can you help me with a grounding exercise?"),
        outputs=msg_box,
    )
    chip_intl.click(
        lambda: set_prompt(
            "I'm an F-1 student and I think I'm going to fail my final tomorrow. "
            "I'm scared about what this means for my visa status."
        ),
        outputs=msg_box,
    )



if __name__ == "__main__":
    os.makedirs("eval", exist_ok=True)
    # Print provider availability so it's obvious whether GROQ_API_KEY /
    # the optional free providers actually loaded.
    try:
        from pipeline.rephraser import ResponseRephraser as _RR
        _r = _RR()
        print("[rephraser] provider availability:")
        for _p in _r.providers:
            print(f"  - {_p.name}: {'available' if _p.available() else 'unavailable'}")
    except Exception as _e:
        print(f"[rephraser] probe failed: {_e}")
    demo.launch(share=SHARE_DEMO, theme=theme, css=APP_CSS, js=_CHATBOT_AUTOSCROLL_JS, head=_RESPONSIVE_HEAD)
