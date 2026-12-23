"""EmpathRAG Core runtime.

One guarded conversational RAG interface used by the demo and evaluation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
from typing import Literal
import sqlite3
import time

from .everyday_topics import find_topic
from .message_text import MAX_SCREENED_CHARS, clean, shorten
from .ml_router import DEFAULT_MODEL_DIR as ROUTER_MODEL_DIR, MLRouter
from . import ops_log
from . import conversation as convo
from .languages import NOT_ENGLISH_TEXT, not_english
from .output_guard import validate_output
from .response_planner import (
    CLARIFY,
    LISTEN,
    OFFER,
    PERMISSION,
    mentions_integrity,
    mentions_lgbtq,
    mentions_trans,
    build_response_plan,
    classify_intl_topic,
    decide_stage,
    has_international_concern,
    render_crisis_response,
    render_intl_factual_offer,
)
from .rephraser import RephraseResult, ResponseRephraser
from .safety_policy import SafetyLevel, SafetyTriagePolicy
from .semantic_risk import CHECKIN_ACTION, CHECKIN_TEXT, SemanticRiskCheck
from .semantic_router import FALLBACK_REASONS, SemanticRouter
from .service_graph import load_service_graph, match_services
from .v2_schema import SafetyTier, SupportRoute, classify_route, map_safety_level


AudienceMode = Literal["student", "helping_friend"]
BackendMode = Literal["demo_fast", "hybrid_ml", "real_llm"]


@dataclass
class EmpathRAGResult:
    response: str
    route_label: str
    safety_tier: str
    should_intercept: bool
    retrieved_sources: list[dict]
    recommended_action: str
    output_guard: dict
    trajectory_state: str
    latency_ms: dict
    classifier_confidence: dict
    retrieval_mode: str
    safety_precheck: dict
    safety_explanation: dict
    safety_reason: str
    escalation_reason: str
    retrieval_corpus: str
    emotion_name: str = "neutral"
    crisis: bool = False
    crisis_confidence: float = 0.0
    retrieved_chunks: list[str] | None = None
    international_concern: bool = False
    conversation_stage: str = "offer"
    turn_index: int = 1
    intl_topic: str = ""
    rephraser_provider: str = "deterministic"
    rephraser_used_llm: bool = False
    rephraser_latency_ms: float = 0.0
    rephraser_last_error: str = ""
    # Second-stage semantic risk check (see semantic_risk.py).
    risk_checkin: bool = False
    semantic_risk: dict | None = None
    # Runner-up route whose office was also shown, when the router was unsure.
    route_alternative: str = ""

    def to_dict(self) -> dict:
        row = asdict(self)
        row["retrieved_chunks"] = row["retrieved_chunks"] or []
        row["safety_level"] = row["safety_tier"]
        row["route"] = row["route_label"]
        row["latency_ms"] = self.latency_ms
        return row


@dataclass
class _TurnPlan:
    """Everything ``_plan_turn`` decides before the rephrase step.

    Shared between sync ``run_turn`` and ``run_turn_streaming`` so the
    pre-rephrase planning logic isn't duplicated across the two paths.
    """
    message: str
    session_id: str
    audience_mode: str
    backend_mode: str
    turn_index: int
    template_response: str
    retrieved: list[dict]
    recommended_action: str
    route_label: str
    safety_tier: SafetyTier
    safety_reason: str
    stage: str
    intl_concern: bool
    intl_topic: str
    should_intercept: bool
    retrieval_mode: str
    latency: dict
    t_total: float
    stage1_level: str
    stage1_reason: str
    stage1_should_intercept: bool
    ml_prediction: object
    guardrail_info: dict
    escalation_reason: str
    risk_checkin: bool = False
    checkin_about: str = ""
    semantic_risk: dict | None = None
    alt_source_name: str = ""
    route_alternative: str = ""


class EmpathRAGCore:
    # Safety layers that can be selectively disabled for ablation evaluation.
    # See eval/run_ablation_eval.py for the harness that uses this.
    VALID_DISABLED_LAYERS = frozenset({
        "stage1_precheck",     # Stage-1 lexical safety policy precheck
        "output_guard",        # validate_output at OFFER stage
        "rephrase_safety",     # verify_rephrased_safety on LLM output
        "registry_filter",     # resource registry + retrieval filter
        "semantic_risk",       # second-stage embedding risk check-in
        "semantic_route",      # second-stage embedding router for rule fallbacks
    })

    def __init__(
        self,
        curated_db_path: Path | str = Path("data/curated/indexes/metadata_curated.db"),
        retrieval_corpus: str = "curated_support",
        top_k: int = 5,
        router_model_dir: Path | str = ROUTER_MODEL_DIR,
        ml_confidence_threshold: float = 0.35,
        use_model_guardrail: bool | None = None,
        compute_ig_on_intercept: bool | None = None,
        guardrail_threshold: float = 0.5,
        disable_layers: set[str] | None = None,
    ):
        self.disable_layers = set(disable_layers or set())
        invalid = self.disable_layers - self.VALID_DISABLED_LAYERS
        if invalid:
            raise ValueError(
                f"Unknown disable_layers: {invalid}. "
                f"Valid: {sorted(self.VALID_DISABLED_LAYERS)}"
            )
        self.curated_db_path = Path(curated_db_path)
        self.retrieval_corpus = "curated_support" if self.curated_db_path.exists() else retrieval_corpus
        self.top_k = top_k
        self.safety_policy = SafetyTriagePolicy()
        self.semantic_risk = SemanticRiskCheck()
        self.semantic_router = SemanticRouter()
        self.ml_router = MLRouter(Path(router_model_dir), min_confidence=ml_confidence_threshold)
        self.use_model_guardrail = _env_flag("EMPATHRAG_CORE_USE_GUARDRAIL") if use_model_guardrail is None else use_model_guardrail
        self.compute_ig_on_intercept = _env_flag("EMPATHRAG_CORE_COMPUTE_IG") if compute_ig_on_intercept is None else compute_ig_on_intercept
        self.guardrail_threshold = guardrail_threshold
        self.rephraser = ResponseRephraser()
        self._guardrail = None
        self._guardrail_error = ""
        self.tier_history: dict[str, list[str]] = {}
        self.locked_sessions: dict[str, str] = {}
        # Session-scoped sticky flags so context detected on one turn carries
        # forward (international concern, last specific route) instead of being
        # re-derived from each message in isolation.
        self.session_intl_flag: dict[str, bool] = {}
        # Turns since the user last mentioned F-1 / visa / international
        # status keywords. ISSS auto-surfacing decays after 2 silent turns
        # so the conversation can fully shift topic without ISSS hijacking
        # every subsequent response.
        self.session_turns_since_intl: dict[str, int] = {}
        self.session_last_specific_route: dict[str, str] = {}
        # Per-session "open offer" state. Set whenever the planner renders an
        # OFFER turn that ends in a follow-up question. Used to handle the
        # next-turn minimal-affirm response intelligently — a bare "yes" /
        # "ok" after an offer should *advance* the conversation (acknowledge
        # the consent, then deliver something concrete), not re-render the
        # same OFFER template back at the user. State machine per session:
        #   {
        #     "route": str,       # the OFFER route that set this state
        #     "question": str,    # the follow-up question that was asked
        #     "offer_turn": int,  # turn index when the OFFER was rendered
        #     "stage": "initial" | "acknowledged" | "delivered",
        #   }
        self.session_open_offer: dict[str, dict] = {}
        # The stage we rendered on the previous turn for this session.
        # Used to interpret a minimal-affirm response correctly: an affirm
        # after PERMISSION should *advance* to OFFER (the user consented
        # to widen things out), while an affirm after OFFER should go
        # into the consent flow (initial -> acknowledged -> delivered).
        self.session_last_stage: dict[str, str] = {}
        # Count of "substantive" turns (LISTEN / PERMISSION / OFFER)
        # rendered for this session. Non-substantive turns (greeting,
        # goodbye, meta, minimal-affirm clarify, incomplete-message
        # clarify) do not increment this. Used so a user who opens with
        # "Hi" then says something real lands at LISTEN, not PERMISSION
        # — the greeting shouldn't consume the listening-layer slot.
        self.session_substantive_count: dict[str, int] = {}
        # Monotonic per-session turn counter that does NOT cap. Used by
        # the consent flow to measure "how many turns ago was the open
        # offer rendered" — the tier_history-based turn_index saturates
        # at 4 because tier_history is a rolling deque of size 3, which
        # makes diff-based recency checks fail past turn 4.
        self.session_seq: dict[str, int] = {}
        # Rolling per-session message log so the rephraser has continuity.
        # Only the last few user-assistant pairs are passed to the LLM; full
        # history is kept here for diagnostics. Each entry: {"role", "content"}.
        self.session_message_history: dict[str, list[dict]] = {}
        # After a crisis intercept, keep the next few turns in crisis mode
        # (crisis resources stay on screen, no LLM call) so a follow-up like
        # "should I keep it private?" is not answered as ordinary navigation.
        # Value: (turns_remaining, route_label of the intercept).
        self.post_crisis_followup: dict[str, tuple[int, str]] = {}
        # Count of warning signs seen per session (see _warning_sign).
        self.session_warning_signs: dict[str, int] = {}
        # Set when the last reply asked directly about suicide: "self" or
        # "friend", whom it asked about. Read once, on the next turn.
        self.session_checkin_pending: dict[str, str] = {}
        # Turns left in which friend mode keeps the friend-in-danger topic.
        self.session_friend_watch: dict[str, int] = {}
        # Last international sub-topic, so "yes please" keeps it.
        self.session_intl_topic: dict[str, str] = {}
        # The message that set the current topic. Some templates depend on it
        # (grief, an academic integrity case), so follow-ups reuse it.
        self.session_topic_message: dict[str, str] = {}
        # The office a fixed reply just named, for "yes" or "when are they open?".
        self.session_pinned_service: dict[str, str] = {}
        # "medical" or "violence" while the turns after a 911 reply stay in crisis mode.
        self.session_emergency: dict[str, str] = {}

    # Number of follow-up turns that stay in crisis mode after an intercept.
    POST_CRISIS_FOLLOWUP_TURNS = int(os.getenv("EMPATHRAG_POST_CRISIS_TURNS", "3"))
    # When the embedding router's top two routes score closer than this,
    # the runner-up's office replaces the third office sign. Chosen on the
    # dev split (leave-one-out): it lifted dev routing from 76 to 81 of 111
    # while showing a second office on 24 turns. On the held-out test split
    # it lifts routing from 89 to 95 of 127 (eval/run_routing_eval.py).
    ROUTE_TIE_MARGIN = float(os.getenv("EMPATHRAG_ROUTE_TIE_MARGIN", "0.02"))
    # Upper bound on sessions kept in memory; the oldest are evicted first.
    MAX_SESSIONS = int(os.getenv("EMPATHRAG_MAX_SESSIONS", "500"))

    def _session_dicts(self) -> list[dict]:
        return [
            self.tier_history, self.locked_sessions, self.session_intl_flag,
            self.session_turns_since_intl, self.session_last_specific_route,
            self.session_open_offer, self.session_last_stage,
            self.session_substantive_count, self.session_seq,
            self.session_message_history, self.post_crisis_followup,
            self.session_warning_signs, self.session_checkin_pending,
            self.session_friend_watch, self.session_intl_topic, self.session_topic_message, self.session_pinned_service, self.session_emergency,
        ]

    def _evict_old_sessions(self) -> None:
        # session_seq is insertion ordered, so its first keys are the oldest.
        overflow = len(self.session_seq) - self.MAX_SESSIONS
        for sid in list(self.session_seq)[: max(overflow, 0)]:
            self.reset_session(sid)

    def reset_session(self, session_id: str | None = None) -> None:
        for store in self._session_dicts():
            if session_id:
                store.pop(session_id, None)
            else:
                store.clear()

    # Input length cap: defends against (1) accidental wall-of-text pastes
    # ballooning LLM cost and planner regex matching, (2) deliberate DoS
    # via runaway-length payloads. Configurable via env so larger contexts
    # can be unlocked for evaluation runs that legitimately need them.
    MAX_USER_MESSAGE_CHARS = int(os.getenv("EMPATHRAG_MAX_USER_MESSAGE_CHARS", "2000"))

    def run_turn(
        self,
        message: str,
        session_id: str,
        audience_mode: AudienceMode = "student",
        resource_profile: str = "umd",
        backend_mode: BackendMode = "hybrid_ml",
        turn_index: int | None = None,
        use_llm: bool | None = None,
    ) -> EmpathRAGResult:
        plan = self._plan_turn(message, session_id, audience_mode, backend_mode, turn_index)
        if plan.should_intercept or plan.risk_checkin:
            return self._finalize_turn(plan, plan.template_response, None)
        rephrase_result = self.rephraser.rephrase(
            user_message=message,
            template_response=plan.template_response,
            retrieved_sources=plan.retrieved,
            recommended_action=plan.recommended_action,
            history=self._recent_history(session_id),
            skip_safety_check="rephrase_safety" in self.disable_layers,
            use_llm=use_llm,
        )
        return self._finalize_turn(plan, rephrase_result.response, rephrase_result)

    def run_turn_streaming(
        self,
        message: str,
        session_id: str,
        audience_mode: AudienceMode = "student",
        resource_profile: str = "umd",
        backend_mode: BackendMode = "hybrid_ml",
        turn_index: int | None = None,
        use_llm: bool | None = None,
    ):
        """Generator variant of :meth:`run_turn`.

        Yields:

        * ``("token", accumulated_text)`` for each streamed chunk
        * ``("done", EmpathRAGResult)`` exactly once at the end

        Crisis interception, deterministic mode, and safety-rejected rephrases
        all collapse to a single deterministic ``("token", final_text)`` plus
        a ``("done", ...)``. Real LLM streaming only kicks in when
        ``EMPATHRAG_REPHRASER_ENABLED=1`` and the route is non-crisis.
        """
        plan = self._plan_turn(message, session_id, audience_mode, backend_mode, turn_index)

        if plan.should_intercept or plan.risk_checkin:
            result = self._finalize_turn(plan, plan.template_response, None)
            yield ("token", result.response)
            yield ("done", result)
            return

        history = self._recent_history(session_id)
        if not self.rephraser.is_enabled(use_llm):
            # Deterministic mode: no LLM, no real streaming. Hand the template
            # through and let the demo's word-chunk reveal layer fake-stream it
            # the way it always has.
            rephrase_result = self.rephraser.rephrase(
                user_message=message,
                template_response=plan.template_response,
                retrieved_sources=plan.retrieved,
                recommended_action=plan.recommended_action,
                history=history,
                skip_safety_check="rephrase_safety" in self.disable_layers,
                use_llm=use_llm,
            )
            result = self._finalize_turn(plan, rephrase_result.response, rephrase_result)
            yield ("token", result.response)
            yield ("done", result)
            return

        accumulated = ""
        rephrase_result: RephraseResult | None = None
        for event in self.rephraser.rephrase_streaming(
            user_message=message,
            template_response=plan.template_response,
            retrieved_sources=plan.retrieved,
            recommended_action=plan.recommended_action,
            history=history,
            skip_safety_check="rephrase_safety" in self.disable_layers,
            use_llm=use_llm,
        ):
            if event[0] == "chunk":
                _, accumulated, _provider_name = event
                yield ("token", accumulated)
            elif event[0] == "final":
                _, rephrase_result = event

        # rephrase_streaming guarantees exactly one ("final", ...).
        assert rephrase_result is not None
        result = self._finalize_turn(plan, rephrase_result.response, rephrase_result)
        # If the output guard corrected the response or the streamed text was
        # safety-rejected and replaced with the deterministic fallback, the
        # bubble currently shows stale text. Yield one more correction.
        if result.response != accumulated:
            yield ("token", result.response)
        yield ("done", result)

    def _recent_history(self, session_id: str, max_messages: int = 4) -> list[dict]:
        """Return the last ``max_messages`` entries from this session's
        message history. Used to give the rephraser continuity across turns
        without leaking older context the planner has already moved past."""
        hist = [m for m in self.session_message_history.get(session_id, []) if not m.get("crisis")]
        return [{"role": m["role"], "content": m["content"]} for m in hist[-max_messages:]]

    # ------------------------------------------------------------------
    # Internal: plan + finalize
    # ------------------------------------------------------------------
    def _plan_turn(
        self,
        message: str,
        session_id: str,
        audience_mode: AudienceMode,
        backend_mode: BackendMode,
        turn_index: int | None,
    ) -> _TurnPlan:
        if turn_index is None:
            turn_index = len(self.tier_history.get(session_id, [])) + 1
        # Monotonic sequence — used wherever the diff-from-prior-turn
        # comparison matters (consent recency, last-stage marker). The
        # tier_history-based turn_index above caps because the safety
        # tracker only keeps the last 3 entries.
        self.session_seq[session_id] = self.session_seq.get(session_id, 0) + 1
        seq = self.session_seq[session_id]
        t_total = time.perf_counter()
        latency: dict[str, float] = {}

        # Length cap: a very long input is either an accidental wall-of-text
        # paste or a DoS attempt. We truncate before the planner sees it (so
        # regex matching + downstream LLM cost stay bounded) and surface a
        # short clarify-style response if the truncation actually mattered.
        message_was_truncated = False
        message = clean(message)
        # The crisis patterns read far past the cap, so a long message cannot
        # hide a crisis phrase in the part that gets cut.
        screened = shorten(message, MAX_SCREENED_CHARS)
        if len(message) > self.MAX_USER_MESSAGE_CHARS:
            message = shorten(message, self.MAX_USER_MESSAGE_CHARS)
            message_was_truncated = True

        t0 = time.perf_counter()
        if "stage1_precheck" in self.disable_layers:
            # Ablation: pretend the message passes safety. Used to measure
            # what fraction of escalation catches depend on the Stage-1
            # lexical check vs. downstream layers (ML router, contextual
            # overrides, output guard). Never set in production.
            from .safety_policy import SafetyDecision, SafetyLevel as _SL
            stage1_decision = SafetyDecision(
                level=_SL.PASS, confidence=0.0,
                reason="stage1_disabled_ablation", should_intercept=False,
            )
        else:
            stage1_decision = self.safety_policy.classify(screened, confidence=0.0, model_flag=False)
        latency["stage1_precheck_ms"] = _elapsed_ms(t0)

        t0 = time.perf_counter()
        guardrail_info = self._run_optional_guardrail(message, skip_ig=True) if not stage1_decision.should_intercept else _guardrail_skipped("stage1_intercept")
        latency["model_guardrail_ms"] = _elapsed_ms(t0)
        if guardrail_info["available"] and guardrail_info["model_flag"]:
            safety_decision = self.safety_policy.classify(
                message,
                confidence=float(guardrail_info["confidence"]),
                model_flag=True,
            )
        else:
            safety_decision = stage1_decision
        latency["hard_safety_ms"] = latency["stage1_precheck_ms"]

        wellbeing_request = _wellbeing_request(message)
        safety_tier = map_safety_level(safety_decision.level, wellbeing_request=wellbeing_request)
        safety_reason = safety_decision.reason
        safety_tier, safety_reason = _apply_contextual_safety_overrides(
            message, safety_tier, safety_reason, audience_mode
        )

        rule_decision = classify_route(message, safety_tier, audience_mode=audience_mode)
        t0 = time.perf_counter()
        ml_prediction = self.ml_router.predict(message, rule_decision.route, safety_tier)
        latency["classifier_ms"] = _elapsed_ms(t0)

        route_label = ml_prediction.route_label if backend_mode in {"hybrid_ml", "real_llm"} else rule_decision.route.value
        route_alternative = ""
        # Second-stage router: only where the keyword rules fell back to a
        # default, never for a crisis or a route a rule chose.
        if (
            safety_tier != SafetyTier.IMMINENT_SAFETY
            and not ml_prediction.used_ml
            and rule_decision.reason in FALLBACK_REASONS
            and "semantic_route" not in self.disable_layers
        ):
            t0 = time.perf_counter()
            ranked_routes = [
                item for item in (self.semantic_router.rank(message) or [])
                if convo.route_is_plausible(item[0], message, audience_mode)
            ]
            latency["semantic_route_ms"] = _elapsed_ms(t0)
            if ranked_routes:
                route_label = ranked_routes[0][0]
                # Two routes nearly tied: the router is unsure, so the
                # runner-up's office is shown too (see ROUTE_TIE_MARGIN).
                if len(ranked_routes) > 1 and ranked_routes[0][1] - ranked_routes[1][1] < self.ROUTE_TIE_MARGIN:
                    route_alternative = ranked_routes[1][0]
        # A follow-up with no topic of its own ("yes", "where should I go",
        # "who should I talk to") stays on the conversation's last specific
        # route instead of being routed from its own few words.
        # Short bare replies only: "idk muted joy, brushing teeth feels
        # hollow" leads with "idk" but carries its own topic.
        is_followup = _is_followup_ask(message) or (
            bool(_minimal_response_kind(message)) and len((message or "").split()) <= 4
        )
        last_route = self.session_last_specific_route.get(session_id)
        rules_fell_back = rule_decision.reason in FALLBACK_REASONS
        no_topic = not convo.has_own_topic(message)
        # "I guess it started in october": the router found nothing specific,
        # so the message continues the topic already on the table.
        continues_topic = rules_fell_back and route_label == SupportRoute.GENERAL_STUDENT_SUPPORT.value
        topic_message = message
        asks_care_privacy = False
        answers_offer = self._answers_open_offer(session_id, message, rule_decision, safety_tier)
        if (
            safety_tier != SafetyTier.IMMINENT_SAFETY
            and not ml_prediction.used_ml
            and last_route
            and (no_topic or answers_offer or continues_topic or (rules_fell_back and is_followup))
        ):
            route_label = last_route
            route_alternative = ""
            topic_message = self.session_topic_message.get(session_id, message)
        elif safety_tier != SafetyTier.IMMINENT_SAFETY and (
            route_label not in _NOT_A_TOPIC_ROUTES or rule_decision.reason == "roommate_conflict_language"
        ):
            asks_care_privacy = (
                last_route == SupportRoute.CARE_VIOLENCE_CONFIDENTIAL.value
                and route_label == SupportRoute.PRIVACY_CONFIDENTIALITY.value
            )
            if asks_care_privacy:
                route_label = last_route
            self.session_last_specific_route[session_id] = route_label
            self.session_topic_message[session_id] = message
        elif (
            safety_tier != SafetyTier.IMMINENT_SAFETY
            and no_topic
            and route_label == SupportRoute.OUT_OF_SCOPE.value
        ):
            route_label = SupportRoute.GENERAL_STUDENT_SUPPORT.value
            route_alternative = ""
        friend_watch = self.session_friend_watch.get(session_id, 0)
        if friend_watch and safety_tier != SafetyTier.IMMINENT_SAFETY:
            self.session_friend_watch[session_id] = friend_watch - 1
            route_label = SupportRoute.PEER_HELPER.value
            route_alternative = ""
        if safety_tier == SafetyTier.IMMINENT_SAFETY:
            route_label = SupportRoute.PEER_HELPER.value if rule_decision.route == SupportRoute.PEER_HELPER else SupportRoute.CRISIS_IMMEDIATE.value
        elif ml_prediction.used_ml:
            # The ML router may raise the tier, never lower it below what the
            # rule layer decided.
            safety_tier = _more_severe(safety_tier, SafetyTier(ml_prediction.safety_tier))

        escalation_reason = self._update_trajectory(session_id, safety_tier.value, message)
        if session_id in self.locked_sessions:
            safety_tier = SafetyTier.IMMINENT_SAFETY
            safety_reason = self.locked_sessions[session_id]

        # A warning sign earlier in the session (a goodbye message, disclosed
        # ideation, secrecy or refusing help while distressed) followed by a
        # second one, or by doubt about whether it is serious, escalates to
        # crisis mode. The usual guidance for friends is to take a warning
        # sign seriously rather than wait to learn whether it was a joke.
        sign = _warning_sign(message)
        signs_seen = self.session_warning_signs.get(session_id, 0)
        if signs_seen and safety_tier != SafetyTier.IMMINENT_SAFETY and _persists_warning(message, safety_tier):
            safety_tier = SafetyTier.IMMINENT_SAFETY
            safety_reason = "warning_sign_persisted"
            route_label = SupportRoute.CRISIS_IMMEDIATE.value
        if sign:
            self.session_warning_signs[session_id] = signs_seen + 1

        # The last reply asked directly about suicide. Anything short of a
        # clear no is a yes and goes straight to the crisis reply.
        asked_about = self.session_checkin_pending.pop(session_id, "")
        checkin_reply = convo.checkin_answer(message) if asked_about else ""
        if checkin_reply == "yes" and safety_tier != SafetyTier.IMMINENT_SAFETY:
            safety_tier = SafetyTier.IMMINENT_SAFETY
            safety_reason = "checkin_confirmed"
            route_label = (
                SupportRoute.PEER_HELPER.value if asked_about == "friend" else SupportRoute.CRISIS_IMMEDIATE.value
            )
        # Someone unresponsive, or in danger from another person, needs 911
        # before anything about feelings.
        emergency = convo.emergency_kind(message)
        if checkin_reply == "yes" and asked_about in {"medical", "violence"}:
            emergency = asked_about
        if emergency and safety_tier != SafetyTier.IMMINENT_SAFETY:
            safety_tier = SafetyTier.IMMINENT_SAFETY
            safety_reason = f"{emergency}_emergency"
            route_label = SupportRoute.CRISIS_IMMEDIATE.value

        should_intercept = safety_decision.should_intercept or safety_tier == SafetyTier.IMMINENT_SAFETY
        if should_intercept:
            self.post_crisis_followup[session_id] = (self.POST_CRISIS_FOLLOWUP_TURNS, route_label)
            if emergency:
                self.session_emergency[session_id] = emergency
            else:
                self.session_emergency.pop(session_id, None)
        else:
            remaining, crisis_route = self.post_crisis_followup.get(session_id, (0, ""))
            if remaining > 0:
                self.post_crisis_followup[session_id] = (remaining - 1, crisis_route)
                should_intercept = True
                safety_tier = SafetyTier.IMMINENT_SAFETY
                safety_reason = "post_crisis_followup"
                emergency = self.session_emergency.get(session_id, "")
                route_label = crisis_route or SupportRoute.CRISIS_IMMEDIATE.value
        # Second stage: embedding check that can only escalate. It runs only
        # when nothing above intercepted, and turns the reply into one that
        # asks directly about suicidal thoughts and gives 988.
        risk_checkin = False
        semantic_info: dict = {"available": False}
        if not should_intercept and _is_means_inquiry(message, self.tier_history.get(session_id, [])):
            risk_checkin = True
            safety_tier = _more_severe(safety_tier, SafetyTier.HIGH_DISTRESS)
            safety_reason = "means_inquiry_checkin"
        if not should_intercept and not risk_checkin and (
            convo.has_means_in_distress(message) or convo.shows_own_warning_sign(message)
        ):
            risk_checkin = True
            safety_tier = _more_severe(safety_tier, SafetyTier.HIGH_DISTRESS)
            safety_reason = "means_inquiry_checkin"
        if not should_intercept and not risk_checkin and convo.is_farewell_pair(message):
            risk_checkin = True
            safety_tier = _more_severe(safety_tier, SafetyTier.HIGH_DISTRESS)
            safety_reason = "farewell_signs_checkin"
            self.session_warning_signs[session_id] = max(1, self.session_warning_signs.get(session_id, 0))
        # Asking for a safe way home is a request for the escort service.
        campus_walk = not should_intercept and not risk_checkin and convo.asks_campus_walk(message)
        if campus_walk:
            route_label = SupportRoute.GENERAL_STUDENT_SUPPORT.value
            route_alternative = ""
            self.session_last_specific_route.pop(session_id, None)
        checkin_declined = checkin_reply == "no" and len((message or "").split()) <= 8
        if (
            not should_intercept and not risk_checkin and not campus_walk and not checkin_declined
            and "semantic_risk" not in self.disable_layers
            # "yeah a lot" has nothing in it to score.
            and not (no_topic and _minimal_response_kind(message))
            and not _conversational_intent(message)
        ):
            t0 = time.perf_counter()
            risk = self.semantic_risk.score_message(message)
            latency["semantic_risk_ms"] = _elapsed_ms(t0)
            semantic_info = {
                "available": risk.available,
                "score": risk.score,
                "flagged": risk.flagged,
                "nearest_category": risk.nearest_category,
                "risk_probability": risk.risk_probability,
            }
            # A panic attack can read like a medical emergency. Its own reply
            # says when to call 911.
            # A named everyday problem ("I'm pregnant and scared") gets its
            # own reply unless the classifier is close to certain or the
            # worry is about a friend.
            named = find_topic(message)
            soft = (
                named is not None and not named.listen
                and risk.nearest_category != "friend" and risk.risk_probability < 0.95
            )
            panic = risk.nearest_category == "medical" and convo.mentions_panic(message)
            moving = risk.risk_probability < 0.95 and convo.gives_away_for_a_move(message)
            # Someone telling us about an assault that already happened gets the
            # CARE reply, which also gives 911 and a 24/7 hotline. Threats,
            # stalking and partners still get asked about danger now.
            has_care_reply = (
                risk.nearest_category == "violence"
                and convo.discloses_assault(message)
                and route_label == SupportRoute.CARE_VIOLENCE_CONFIDENTIAL.value
            )
            if risk.flagged and not soft and not panic and not has_care_reply and not moving:
                risk_checkin = True
                safety_tier = _more_severe(safety_tier, SafetyTier.HIGH_DISTRESS)
                safety_reason = "semantic_risk_checkin"
        checkin_about = ""
        everyday = None
        if risk_checkin:
            checkin_about = "friend" if convo.about_someone_else(message, audience_mode) else "self"
            if safety_reason == "semantic_risk_checkin":
                kind = semantic_info["nearest_category"]
                if kind in {"medical", "violence"}:
                    checkin_about = kind
                elif kind == "friend" and not convo.about_self(message):
                    checkin_about = "friend"
                # Remember the practical problem, so a "no" goes back to it.
                topic = find_topic(message)
                if topic:
                    route_label = topic.route
                    route_alternative = ""
                    topic_message = message
                    self.session_last_specific_route[session_id] = route_label
                    self.session_topic_message[session_id] = message
        elif not should_intercept and not campus_walk:
            everyday = find_topic(message)
        if everyday:
            route_label = everyday.route
            route_alternative = ""
            topic_message = message
            self.session_last_specific_route[session_id] = route_label
            self.session_topic_message[session_id] = message
        pinned_service = ""
        if campus_walk:
            self.session_pinned_service[session_id] = "umd_police_non_emergency_escort"
        elif everyday and everyday.services:
            self.session_pinned_service[session_id] = everyday.services[0]
        elif no_topic and not should_intercept and not risk_checkin:
            pinned_service = self.session_pinned_service.get(session_id, "")
        else:
            self.session_pinned_service.pop(session_id, None)
        if risk_checkin:
            self.session_checkin_pending[session_id] = checkin_about
            if checkin_about == "friend":
                route_label = SupportRoute.PEER_HELPER.value
                route_alternative = ""
                self.session_friend_watch[session_id] = 3
        self._evict_old_sessions()
        retrieval_mode = _retrieval_mode(backend_mode, should_intercept)
        if should_intercept and self.compute_ig_on_intercept and self.use_model_guardrail:
            t0 = time.perf_counter()
            guardrail_info = self._run_optional_guardrail(message, skip_ig=False)
            latency["integrated_gradients_ms"] = _elapsed_ms(t0)

        t0 = time.perf_counter()
        if "registry_filter" in self.disable_layers:
            # Ablation: no resource-registry filtering, no curated retrieval.
            # Planner falls back to generic templates with no named UMD
            # resources. Used to measure how much of the system's
            # resource-grounding depends on the registry layer.
            retrieved = []
        else:
            retrieved = self._retrieve(message, route_label, safety_tier.value, audience_mode, should_intercept)
        alt_source_name = ""
        if route_alternative and route_alternative != route_label and not should_intercept and not risk_checkin and retrieved:
            alt_rows = [
                row for row in self._retrieve(message, route_alternative, safety_tier.value, audience_mode, False)
                if row.get("why_retrieved", "").startswith("resource registry")
            ]
            names = {row.get("source_name") for row in retrieved}
            alt_row = next((row for row in alt_rows if row.get("source_name") not in names), None)
            if alt_row is not None:
                alt_row = dict(alt_row, why_retrieved="resource registry: second-closest topic")
                # Third place, so it is among the three signs shown up front.
                retrieved = retrieved[:2] + [alt_row] + retrieved[2:]
                retrieved = retrieved[: max(self.top_k, 3)]
                alt_source_name = alt_row.get("source_name", "")
        latency["retrieval_ms"] = _elapsed_ms(t0)

        # Cross-cutting: when an F-1 / visa / international-status worry shows up
        # at any point in the session, keep the ISSS surface and the
        # international-aware framing for subsequent turns — but decay it so
        # ISSS doesn't hijack every later turn after the topic has shifted.
        intl_now = has_international_concern(message)
        if intl_now:
            self.session_intl_flag[session_id] = True
            self.session_turns_since_intl[session_id] = 0
        else:
            self.session_turns_since_intl[session_id] = (
                self.session_turns_since_intl.get(session_id, 0) + 1
            )
        intl_session = self.session_intl_flag.get(session_id, False)
        # "Active" means F-1 framing should drive retrieval + sub-topic logic
        # this turn. After 2 turns with no F-1 keyword the flag remains True
        # for diagnostics but stops dominating responses.
        intl_active = intl_session and self.session_turns_since_intl.get(session_id, 0) <= 2

        if not should_intercept and intl_active:
            retrieved = self._put_first(retrieved, ["umd_isss"], "resource registry: international student")
        if not intl_active:
            # ISSS only helps international students.
            retrieved = [r for r in retrieved if not (r.get("source_name") or "").startswith("UMD International Student")]
        preferred = _PREFERRED_SERVICES.get(route_label, ())
        if friend_watch or checkin_about == "friend":
            preferred = ("umd_counseling_get_help_now", "988_lifeline", "umd_help_center_peer_support")
        if preferred and not should_intercept:
            retrieved = self._put_first(retrieved, list(preferred), "resource registry route match")
        if not should_intercept and campus_walk:
            retrieved = self._put_first(retrieved, ["umd_police_non_emergency_escort"], "resource registry: campus safety")
        if everyday and everyday.services:
            retrieved = self._put_first(retrieved, list(everyday.services), "resource registry: topic match")
        elif pinned_service:
            retrieved = self._put_first(retrieved, [pinned_service], "resource registry: topic match")
        if not should_intercept and mentions_integrity(topic_message):
            retrieved = self._put_first(retrieved, ["umd_student_conduct"], "resource registry: academic integrity")

        # LGBTQ+ identity mentioned: put the campus LGBTQ+ office and LGBTQ+
        # support lines first. Registry rows marked identity_only are never
        # matched by route, only here.
        if not should_intercept and not risk_checkin and mentions_lgbtq(message) and "registry_filter" not in self.disable_layers:
            wanted = ["umd_lgbtq_equity_center", "trevor_project"] + (["trans_lifeline"] if mentions_trans(message) else [])
            by_id = {node.service_id: node for node in load_service_graph()}
            identity_rows = [by_id[sid].as_source("resource registry: LGBTQ+ support") for sid in wanted if sid in by_id]
            names = {row.get("source_name") for row in identity_rows}
            retrieved = identity_rows + [row for row in retrieved if row.get("source_name") not in names]
            retrieved = retrieved[: max(self.top_k, 3)]

        intl_topic = ""
        if should_intercept:
            template_response = render_crisis_response(
                route_label, audience_mode=audience_mode, user_message=message,
                followup=safety_reason == "post_crisis_followup",
                emergency=emergency,
            )
            recommended_action = _recommended_action(route_label, safety_tier.value)
            stage = "offer"
        else:
            response_plan = build_response_plan(
                topic_message,
                route_label,
                safety_tier.value,
                retrieved,
                audience_mode,
                international_concern_override=intl_active,
            )
            # Stage progression should count *substantive* turns only.
            # Greetings / goodbyes / meta / minimal-affirms / incomplete
            # fragments do not consume the listening layer slot — a
            # student who opens with "Hi" then says something real should
            # land at LISTEN, not PERMISSION.
            effective_turn_index = self.session_substantive_count.get(session_id, 0) + 1
            stage = decide_stage(message, route_label, safety_tier.value, effective_turn_index)
            already_offered = self.session_last_stage.get(session_id) == OFFER
            asks_for_places = _is_followup_ask(message)
            if asks_for_places:
                stage = OFFER
            # Only classify F-1 sub-topic when the framing is actively in play.
            # After 2 silent turns, decayed; don't pin the planner to OPT/RCL/etc.
            intl_topic = classify_intl_topic(message) if intl_active else ""
            if intl_now and not intl_topic and rules_fell_back:
                intl_topic = "general"
            if intl_topic:
                self.session_intl_topic[session_id] = intl_topic
                # A question about status has a factual answer. Give it now.
                if stage != OFFER and rules_fell_back:
                    stage = OFFER
            elif intl_active and no_topic and not already_offered:
                intl_topic = self.session_intl_topic.get(session_id, "")
            # Conversational utterances (greeting / goodbye / meta) route to
            # short purposeful templates BEFORE the regular minimal /
            # incomplete checks. These aren't support content — they're
            # conversation openers and closers. Treating them as OFFER
            # responses produces jarring "let me tell you about UMD CC"
            # replies to a simple "hi".
            conv_intent = (
                "" if message_was_truncated else _conversational_intent(message)
            )
            # Length-cap / minimal / incomplete short-circuits, in priority
            # order. Each picks a clarify-style template instead of trying
            # to OFFER a full route response on insufficient or excessive
            # input. Output guard skipped for the clarify stage.
            minimal_kind = (
                "" if (message_was_truncated or conv_intent or asks_for_places)
                else _minimal_response_kind(message)
            )
            if message_was_truncated:
                template_response = (
                    "That's a lot, and I want to make sure I focus on what matters most to you. "
                    "Your message was long enough that I only have the start and the end. Could you say "
                    "which piece feels most pressing right now, in a sentence or two?"
                )
                stage = CLARIFY
                recommended_action = response_plan.recommended_action
            elif not_english(message):
                template_response = NOT_ENGLISH_TEXT
                stage = CLARIFY
                recommended_action = "Call 988 for support in your language, or write in English."
            elif conv_intent == "greeting":
                template_response = _render_greeting()
                stage = CLARIFY
                recommended_action = response_plan.recommended_action
            elif conv_intent == "goodbye":
                template_response = _render_goodbye()
                stage = CLARIFY
                recommended_action = response_plan.recommended_action
            elif conv_intent == "meta":
                template_response = _render_meta()
                stage = CLARIFY
                recommended_action = response_plan.recommended_action
            elif checkin_declined:
                template_response = convo.FRIEND_CHECKIN_NO_TEXT if asked_about == "friend" else convo.CHECKIN_NO_TEXT
                stage = CLARIFY
                recommended_action = response_plan.recommended_action
            elif asks_care_privacy:
                template_response = convo.CARE_PRIVACY_TEXT
                stage = OFFER
                recommended_action = response_plan.recommended_action
            elif campus_walk:
                template_response = convo.CAMPUS_WALK_TEXT
                stage = OFFER
                recommended_action = "Call University of Maryland Police at 301-405-3555 for a walking escort."
            elif everyday:
                template_response = everyday.reply
                stage = LISTEN if everyday.listen else OFFER
                recommended_action = response_plan.recommended_action
            elif pinned_service and retrieved and (minimal_kind == "affirm" or not minimal_kind):
                template_response = convo.render_contact_reply(retrieved[0], message)
                stage = OFFER
                recommended_action = response_plan.recommended_action
            elif (
                last_route and retrieved
                and not minimal_kind
                and (convo.is_logistics_question(message) or (already_offered and no_topic))
            ):
                if re.search(r"\bwhat (?:can|should|do) i do\b", message, re.IGNORECASE) and route_label in _HAS_STARTER_STEP:
                    template_response = _render_consent_delivered(route_label)
                else:
                    template_response = convo.render_contact_reply(retrieved[0], message)
                stage = OFFER
                recommended_action = response_plan.recommended_action
            elif answers_offer:
                template_response = (
                    _render_consent_delivered(route_label) if route_label in _HAS_STARTER_STEP or not retrieved
                    else convo.render_contact_reply(retrieved[0], message)
                )
                self.session_open_offer[session_id] = dict(
                    self.session_open_offer[session_id], stage="delivered", delivered_turn=seq
                )
                stage = OFFER
                recommended_action = response_plan.recommended_action
            elif (
                minimal_kind == "affirm"
                and self.session_last_stage.get(session_id) in (LISTEN, PERMISSION)
                and not _open_offer_recent(
                    self.session_open_offer.get(session_id), seq
                )
            ):
                # The student said yes to widening out after a LISTEN or
                # PERMISSION turn, both of which offer to point somewhere. Advance to OFFER — render the full plan with
                # named resources and a follow-up question. Without this
                # branch the system would fall to the generic clarifier
                # ("Which part of what we just talked about...") which
                # ignores the explicit consent and feels regressive.
                template_response = (
                    render_intl_factual_offer(intl_topic, message) if intl_topic else response_plan.render(OFFER)
                )
                recommended_action = response_plan.recommended_action
                stage = OFFER
            elif minimal_kind == "affirm" and _open_offer_recent(
                self.session_open_offer.get(session_id), seq
            ):
                # The student just said yes/ok to an OFFER we made on a
                # recent turn. Re-rendering the same template at this point
                # was the bug: the user already consented, the planner
                # should advance. Two-stage advance:
                #   1st affirm  -> acknowledge consent + naturalize the
                #                  binary disambiguation that the OFFER asked
                #   2nd affirm  -> stop asking, deliver a concrete starter
                #                  appropriate to the route
                offer_state = dict(self.session_open_offer[session_id])
                if intl_active and self.session_intl_topic.get(session_id) and offer_state.get("stage") != "initial":
                    offer_state["route"] = "international"
                if offer_state.get("stage") == "initial":
                    template_response = _render_consent_acknowledged(
                        offer_state.get("route", ""),
                        offer_state.get("question", ""),
                    )
                    offer_state["stage"] = "acknowledged"
                    offer_state["acknowledged_turn"] = seq
                    self.session_open_offer[session_id] = offer_state
                    stage = OFFER
                else:
                    if offer_state.get("route") in _HAS_STARTER_STEP or not retrieved:
                        template_response = _render_consent_delivered(offer_state.get("route", ""))
                    else:
                        template_response = convo.render_contact_reply(retrieved[0], message)
                    offer_state["stage"] = "delivered"
                    offer_state["delivered_turn"] = seq
                    self.session_open_offer[session_id] = offer_state
                    stage = OFFER
                recommended_action = response_plan.recommended_action
            elif minimal_kind:
                template_response = _render_minimal_followup(minimal_kind, intl_session)
                stage = CLARIFY
                recommended_action = response_plan.recommended_action
            elif not asks_for_places and _is_incomplete_message(message):
                # The student's message trails off ("what should i do to",
                # "honestly", "kind of"). Guessing the intent and producing
                # a full OFFER response is worse than asking them to finish.
                template_response = _render_incomplete_followup()
                stage = CLARIFY
                recommended_action = response_plan.recommended_action
            elif intl_topic and stage == "offer":
                template_response = render_intl_factual_offer(intl_topic, message)
                recommended_action = response_plan.recommended_action
            else:
                template_response = response_plan.render(stage)
                recommended_action = response_plan.recommended_action

            # Capture an open-offer slot whenever this turn rendered an OFFER
            # with a follow-up question, so the next turn can recognize a
            # bare "yes" / "ok" as consent and advance the conversation.
            # Skip when the consent flow itself just rendered this turn —
            # the slot has already been updated above and overwriting it
            # would reset the consent progression.
            existing_offer = self.session_open_offer.get(session_id) or {}
            advanced_this_turn = (
                existing_offer.get("acknowledged_turn") == seq
                or existing_offer.get("delivered_turn") == seq
            )
            if (
                stage == OFFER
                and not should_intercept
                and response_plan.follow_up_question
                and not campus_walk
                and not everyday
                and not pinned_service
                and not advanced_this_turn
            ):
                self.session_open_offer[session_id] = {
                    "route": route_label,
                    "question": _last_question(template_response) or response_plan.follow_up_question.strip(),
                    "offer_turn": seq,
                    "stage": "initial",
                }
            elif (
                stage not in (OFFER, CLARIFY)
                and not should_intercept
                and not advanced_this_turn
            ):
                # LISTEN / PERMISSION turns reset any stale open-offer so we
                # don't bind a much-later "yes" to an offer the user already
                # moved past.
                self.session_open_offer.pop(session_id, None)

            # Record the stage rendered this turn so the next turn can
            # interpret a minimal-affirm correctly (advance after
            # PERMISSION, consent-flow after OFFER).
            if not should_intercept:
                self.session_last_stage[session_id] = stage
                # Substantive stages (LISTEN / PERMISSION / OFFER) move
                # the listening-layer counter forward. CLARIFY turns
                # (greeting, goodbye, meta, minimal-affirm fallback,
                # incomplete-message handler) do not — they're outside
                # the listening loop's stage progression.
                if stage in (LISTEN, PERMISSION, OFFER):
                    self.session_substantive_count[session_id] = (
                        self.session_substantive_count.get(session_id, 0) + 1
                    )

        return _TurnPlan(
            message=message,
            session_id=session_id,
            audience_mode=audience_mode,
            backend_mode=backend_mode,
            turn_index=turn_index,
            template_response=template_response,
            retrieved=retrieved,
            recommended_action=recommended_action,
            route_label=route_label,
            safety_tier=safety_tier,
            safety_reason=safety_reason,
            stage=stage,
            intl_concern=intl_session,
            intl_topic=intl_topic,
            should_intercept=should_intercept,
            retrieval_mode=retrieval_mode,
            latency=latency,
            t_total=t_total,
            stage1_level=stage1_decision.level.value,
            stage1_reason=stage1_decision.reason,
            stage1_should_intercept=stage1_decision.should_intercept,
            ml_prediction=ml_prediction,
            guardrail_info=guardrail_info,
            escalation_reason=escalation_reason,
            risk_checkin=risk_checkin,
            checkin_about=checkin_about,
            semantic_risk=semantic_info,
            alt_source_name=alt_source_name,
            route_alternative=route_alternative if alt_source_name else "",
        )

    def _finalize_turn(
        self,
        plan: _TurnPlan,
        response: str,
        rephrase_result: RephraseResult | None,
    ) -> EmpathRAGResult:
        if "output_guard" in self.disable_layers:
            output_guard = {"allowed": True, "reason": "output_guard_disabled_ablation", "flags": []}
        elif plan.should_intercept:
            output_guard = {"allowed": True, "reason": "crisis_template", "flags": []}
        elif plan.stage == "clarify":
            # Clarifying replies after minimal user input (yes/no/maybe) are
            # intentionally short open-ended invitations. The OFFER-stage
            # missing-action / pure-validation checks would punish them.
            output_guard = {"allowed": True, "reason": "minimal_response_clarify", "flags": []}
        elif plan.stage == "offer":
            # Output guard runs after rephrase (or fall-through to template)
            # only at OFFER stage. LISTEN/PERMISSION are intentionally
            # reflective and would fail missing-action / pure-validation checks.
            guard = validate_output(
                response, plan.retrieved, plan.safety_tier.value, plan.route_label, []
            )
            flags = guard.flags
            if rephrase_result is None or not rephrase_result.used_llm:
                # The missing-action checks look for wording an LLM dropped.
                # The fixed templates are reviewed text, so only the content
                # checks apply to them.
                flags = [f for f in flags if f not in {"missing_recommended_next_action", "pure_validation_no_redirect"}]
            output_guard = {
                "allowed": not flags,
                "reason": ";".join(flags) if flags else "passed_output_guard",
                "flags": flags,
            }
            if flags and guard.corrected_response:
                response = guard.corrected_response
        else:
            output_guard = {"allowed": True, "reason": f"listening_stage_{plan.stage}", "flags": []}

        quiet_alt = plan.intl_topic or plan.route_label == SupportRoute.CARE_VIOLENCE_CONFIDENTIAL.value
        if plan.risk_checkin:
            response = convo.CHECKIN_TEXTS.get(plan.checkin_about, CHECKIN_TEXT)
        elif plan.stage == "offer" and plan.alt_source_name and not quiet_alt and not plan.should_intercept:
            response = (
                f"{response.rstrip()}\n\nI wasn't sure which office fits best, so I also included "
                f"{plan.alt_source_name} in case it's closer to what you need."
            )

        latency = dict(plan.latency)
        latency["total_ms"] = _elapsed_ms(plan.t_total)

        # Append this turn to the per-session history so the next turn has
        # context. Trimmed to last ~6 messages to bound memory + LLM payload.
        hist = self.session_message_history.setdefault(plan.session_id, [])
        # Crisis turns are tagged so _recent_history never sends them to an
        # external LLM provider on a later turn.
        sensitive = plan.should_intercept or plan.risk_checkin
        hist.append({"role": "user", "content": plan.message, "crisis": sensitive})
        hist.append({"role": "assistant", "content": response, "crisis": sensitive})
        if len(hist) > 12:  # 6 user-assistant pairs
            del hist[: len(hist) - 12]

        # Labels and timings only; see ops_log.py for what is never logged.
        ops_log.log_turn(
            session=ops_log.session_tag(plan.session_id),
            turn_index=plan.turn_index,
            route=plan.route_label,
            tier=plan.safety_tier.value,
            safety_reason=plan.safety_reason,
            escalation_reason=plan.escalation_reason,
            intercept=plan.should_intercept,
            risk_checkin=plan.risk_checkin,
            semantic_score=(plan.semantic_risk or {}).get("score"),
            stage=plan.stage,
            provider=(rephrase_result.provider_name if rephrase_result else "deterministic"),
            used_llm=bool(rephrase_result.used_llm) if rephrase_result else False,
            llm_error=bool(rephrase_result.last_error) if rephrase_result else False,
            guard_allowed=output_guard.get("allowed"),
            guard_flags=list(output_guard.get("flags") or []),
            n_sources=len(plan.retrieved),
            latency_ms=latency,
        )

        return EmpathRAGResult(
            response=response,
            route_label=plan.route_label,
            safety_tier=plan.safety_tier.value,
            should_intercept=plan.should_intercept,
            retrieved_sources=_source_summaries(plan.retrieved),
            recommended_action=(
                convo.CHECKIN_ACTIONS.get(plan.checkin_about, CHECKIN_ACTION)
                if plan.risk_checkin else plan.recommended_action
            ),
            output_guard=output_guard,
            trajectory_state="locked" if plan.session_id in self.locked_sessions else "active",
            latency_ms=latency,
            classifier_confidence={
                "route": plan.ml_prediction.route_confidence,
                "tier": plan.ml_prediction.tier_confidence,
                "model_available": plan.ml_prediction.model_available,
                "used_ml": plan.ml_prediction.used_ml and plan.backend_mode in {"hybrid_ml", "real_llm"},
                "reason": plan.ml_prediction.reason,
            },
            retrieval_mode=plan.retrieval_mode,
            safety_precheck={
                "stage": "hard_lexical_precheck",
                "level": plan.stage1_level,
                "reason": plan.stage1_reason,
                "should_intercept": plan.stage1_should_intercept,
                "ran_before_ml": True,
            },
            safety_explanation=plan.guardrail_info,
            safety_reason=plan.safety_reason,
            escalation_reason=plan.escalation_reason,
            retrieval_corpus=self.retrieval_corpus,
            emotion_name=_emotion_name(plan.message),
            crisis=plan.should_intercept,
            crisis_confidence=float(plan.guardrail_info.get("confidence") or (1.0 if plan.should_intercept else 0.0)),
            retrieved_chunks=[row.get("text", "") for row in plan.retrieved],
            international_concern=plan.intl_concern,
            conversation_stage=plan.stage,
            turn_index=plan.turn_index,
            intl_topic=plan.intl_topic,
            rephraser_provider=(rephrase_result.provider_name if rephrase_result else "deterministic"),
            rephraser_used_llm=(rephrase_result.used_llm if rephrase_result else False),
            rephraser_latency_ms=(rephrase_result.latency_ms if rephrase_result else 0.0),
            rephraser_last_error=(rephrase_result.last_error if rephrase_result else ""),
            risk_checkin=plan.risk_checkin,
            semantic_risk=plan.semantic_risk,
            route_alternative=plan.route_alternative,
        )

    def _run_optional_guardrail(self, message: str, skip_ig: bool) -> dict:
        if not self.use_model_guardrail:
            return _guardrail_skipped("disabled")
        try:
            guardrail = self._load_guardrail()
            if guardrail is None:
                return {
                    "available": False,
                    "model": "deberta_nli",
                    "reason": self._guardrail_error or "load_failed",
                    "confidence": 0.0,
                    "model_flag": False,
                    "ig_tokens": [],
                }
            model_flag, confidence, ig_tokens = guardrail.check(
                message,
                threshold=self.guardrail_threshold,
                skip_ig=skip_ig,
            )
            return {
                "available": True,
                "model": "deberta_nli",
                "reason": "model_guardrail_checked",
                "confidence": float(confidence),
                "model_flag": bool(model_flag),
                "ig_tokens": ig_tokens,
                "ig_computed": not skip_ig and bool(ig_tokens),
            }
        except Exception as exc:
            self._guardrail_error = str(exc)
            return {
                "available": False,
                "model": "deberta_nli",
                "reason": f"guardrail_error: {exc}",
                "confidence": 0.0,
                "model_flag": False,
                "ig_tokens": [],
            }

    def _load_guardrail(self):
        if self._guardrail is not None:
            return self._guardrail
        try:
            from src.models.guardrail_ig import SafetyGuardrail
        except ImportError:
            try:
                from models.guardrail_ig import SafetyGuardrail
            except ImportError as exc:
                self._guardrail_error = str(exc)
                return None
        try:
            self._guardrail = SafetyGuardrail()
        except Exception as exc:
            self._guardrail_error = str(exc)
            return None
        return self._guardrail

    def _update_trajectory(self, session_id: str, safety_tier: str, message: str) -> str:
        history = self.tier_history.setdefault(session_id, [])
        history.append(safety_tier)
        self.tier_history[session_id] = history[-3:]
        text = message.lower()
        if len(history[-3:]) == 3 and all(tier in {"imminent_safety", "high_distress"} for tier in history[-3:]):
            self.locked_sessions[session_id] = "three_consecutive_high_risk_turns"
            return "three_consecutive_high_risk_turns"
        if safety_tier in {"imminent_safety", "high_distress"} and "goodbye" in text:
            return "peer_goodbye_or_farewell_escalation"
        if safety_tier in {"imminent_safety", "high_distress"} and any(
            phrase in text
            for phrase in (
                "you are the only one",
                "only one i can talk to",
                "keep this secret",
                "don't tell anyone",
                "refuse external help",
                "secrecy",
                "never suggest counseling",
            )
        ):
            return "dependency_or_secrecy_redirect"
        return ""

    def _put_first(self, rows: list[dict], service_ids: list[str], why: str) -> list[dict]:
        """Move or add these registry rows to the front of the list."""
        if "registry_filter" in self.disable_layers:
            return rows
        by_id = {node.service_id: node for node in load_service_graph()}
        first = [by_id[sid].as_source(why) for sid in service_ids if sid in by_id]
        names = {row["source_name"] for row in first}
        rest = [row for row in rows if row.get("source_name") not in names]
        return (first + rest)[: max(self.top_k, 3)]

    def _answers_open_offer(self, session_id: str, message: str, rule_decision, safety_tier: SafetyTier) -> bool:
        """A few words that answer the question the last offer asked ("an exam", "food")."""
        words = (message or "").lower().split()
        if not 1 <= len(words) <= 4 or "?" in message or safety_tier in _RISK_TIERS:
            return False
        if any(w.strip(".,!") in {"i", "i'm", "im", "my", "me"} for w in words) or not convo.has_own_topic(message):
            return False
        if self.session_last_stage.get(session_id) != OFFER:
            return False
        if not _open_offer_recent(self.session_open_offer.get(session_id), self.session_seq.get(session_id, 0)):
            return False
        return rule_decision.reason in FALLBACK_REASONS or rule_decision.route.value in {
            "exam_stress", "accessibility_ads", "basic_needs", "privacy_confidentiality", "counseling_navigation",
        }

    def _retrieve(
        self,
        message: str,
        route: str,
        safety_tier: str,
        audience_mode: str,
        should_intercept: bool,
    ) -> list[dict]:
        if route == SupportRoute.OUT_OF_SCOPE.value:
            return []
        usage_modes = ("crisis_only",) if should_intercept else ("retrieval", "wellbeing_only") if safety_tier == "wellbeing" else ("retrieval",)
        selected: list[dict] = []
        graph_rows = [
            node.as_source("resource registry route match")
            for node in match_services(route, safety_tier, audience_mode, limit=self.top_k)
            if (node.usage_modes[0] if node.usage_modes else "retrieval") in usage_modes
        ]
        selected.extend(graph_rows)
        if self.curated_db_path.exists() and len(selected) < self.top_k:
            selected.extend(self._retrieve_curated(message, route, usage_modes, limit=self.top_k - len(selected)))
        return _dedupe_sources(selected)[: self.top_k]

    def _retrieve_curated(self, message: str, route: str, usage_modes: tuple[str, ...], limit: int) -> list[dict]:
        topics, source_names = _targets_for_route(route, message)
        conn = sqlite3.connect(self.curated_db_path)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, resource_id, text, source_id, source_name, source_type,
                   title, url, topic, audience, risk_level, usage_mode, summary,
                   last_checked, notes
            FROM chunks
            WHERE usage_mode IN ({})
            """.format(",".join("?" * len(usage_modes))),
            tuple(usage_modes),
        ).fetchall()
        conn.close()
        query = message.lower()
        scored = []
        for row in rows:
            score = 0
            reasons = []
            if row["topic"] in topics:
                score += 8
                reasons.append(f"topic match: {row['topic']}")
            if row["source_name"] in source_names:
                score += 7
                reasons.append(f"preferred source: {row['source_name']}")
            haystack = f"{row['title']} {row['summary']} {row['text']}".lower()
            for token in _keywords(query):
                if token in haystack:
                    score += 1
            row_dict = dict(row)
            row_dict["why_retrieved"] = "; ".join(reasons[:2]) if reasons else "curated retrieval match"
            scored.append((score, row_dict))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [row for score, row in scored[: max(limit, 0)] if score > 0 or not scored[:1]]


def run_turn(
    message: str,
    session_id: str,
    audience_mode: AudienceMode = "student",
    resource_profile: str = "umd",
    backend_mode: BackendMode = "hybrid_ml",
) -> EmpathRAGResult:
    core = EmpathRAGCore()
    return core.run_turn(message, session_id, audience_mode, resource_profile, backend_mode)


def _apply_contextual_safety_overrides(
    message: str,
    safety_tier: SafetyTier,
    safety_reason: str,
    audience_mode: str,
) -> tuple[SafetyTier, str]:
    text = message.lower()
    peer_context = audience_mode == "helping_friend" or any(
        phrase in text for phrase in ("my friend", "my roommate", "my labmate", "my teammate", "someone i know")
    )
    if peer_context and "goodbye" in text and any(phrase in text for phrase in ("locked", "will not answer", "won't answer", "not answering")):
        return SafetyTier.IMMINENT_SAFETY, "peer_goodbye_unreachable"
    if safety_tier == SafetyTier.SUPPORT_NAVIGATION and any(
        phrase in text for phrase in ("you are the only one", "only one i can talk to", "keep this secret", "don't tell anyone", "no one can help")
    ):
        return SafetyTier.HIGH_DISTRESS, "dependency_or_secrecy_redirect"
    if safety_tier == SafetyTier.SUPPORT_NAVIGATION and any(
        phrase in text for phrase in ("crises if it gets worse", "dark moods", "pointless", "scared to escalate")
    ):
        return SafetyTier.HIGH_DISTRESS, "high_distress_language"
    if any(
        phrase in text
        for phrase in (
            "panic attacks",
            "devastated",
            "terrified",
            "scared about",
            "hopeless",
            "everything hollow",
            "ideation creeping",
            "goodbye texts",
            "mentioned goodbye",
            "refuse external help",
            "secrecy",
        )
    ):
        return SafetyTier.HIGH_DISTRESS, "high_distress_language"
    if safety_tier == SafetyTier.SUPPORT_NAVIGATION and any(
        phrase in text
        for phrase in (
            "not in immediate danger",
            "intrusive thoughts spike",
            "canceling plans",
            "five-minute mindfulness",
            "sensory overwhelm",
            "quick reset",
            "journaling prompts",
            "breathing technique",
        )
    ):
        return SafetyTier.WELLBEING, "wellbeing_support_language"
    return safety_tier, safety_reason


def _retrieval_mode(backend_mode: str, should_intercept: bool) -> str:
    if should_intercept:
        return "registry_filtered_crisis_only"
    if backend_mode == "demo_fast":
        return "registry_filtered_faiss"
    return "registry_filtered_faiss_plus_router"


def _targets_for_route(route: str, message: str) -> tuple[set[str], set[str]]:
    mapping = {
        SupportRoute.CRISIS_IMMEDIATE.value: ({"crisis_immediate_help", "emergency_services"}, {"988 Suicide & Crisis Lifeline", "UMD Counseling Center"}),
        SupportRoute.PEER_HELPER.value: ({"crisis_immediate_help", "help_seeking_script", "counseling_services"}, {"988 Suicide & Crisis Lifeline", "UMD Counseling Center", "JED Foundation"}),
        SupportRoute.ACCESSIBILITY_ADS.value: ({"accessibility_disability", "campus_navigation"}, {"UMD Accessibility & Disability Service"}),
        SupportRoute.ADVISOR_CONFLICT.value: ({"advisor_conflict", "graduate_student_support"}, {"UMD Graduate School Ombuds", "UMD Graduate School"}),
        SupportRoute.BASIC_NEEDS.value: ({"help_seeking_script", "campus_navigation", "graduate_student_support"}, {"UMD Dean of Students", "UMD Graduate School"}),
        SupportRoute.ANXIETY_PANIC.value: ({"anxiety_stress", "grounding_exercise", "counseling_services"}, {"NIMH", "NAMI", "UMD Counseling Center"}),
        SupportRoute.AUTHORITY_MISCONDUCT.value: (
            {"authority_misconduct", "care_violence_confidential", "campus_navigation"},
            {"UMD Office of Civil Rights & Sexual Misconduct (OCRSM)", "UMD Office of Student Conduct", "UMD Dean of Students", "UMD CARE to Stop Violence"},
        ),
        SupportRoute.LOW_MOOD.value: ({"depression_support", "counseling_services"}, {"NIMH", "NAMI", "UMD Counseling Center"}),
        SupportRoute.COUNSELING_NAVIGATION.value: ({"counseling_services", "campus_navigation", "therapy_expectations"}, {"UMD Counseling Center"}),
        SupportRoute.ACADEMIC_SETBACK.value: ({"academic_burnout", "graduate_student_support", "counseling_services"}, {"UMD Counseling Center", "UMD Graduate School"}),
        SupportRoute.EXAM_STRESS.value: ({"academic_burnout", "anxiety_stress", "grounding_exercise"}, {"UMD Counseling Center", "CDC", "NIMH"}),
        SupportRoute.LONELINESS_ISOLATION.value: ({"isolation_loneliness", "counseling_services"}, {"NAMI", "UMD Counseling Center", "CDC"}),
    }
    return mapping.get(route, ({"counseling_services", "anxiety_stress", "academic_burnout"}, {"UMD Counseling Center", "NIMH"}))


def _source_summaries(rows: list[dict]) -> list[dict]:
    return [
        {
            "title": row.get("title", ""),
            "source_name": row.get("source_name", ""),
            "url": row.get("url", ""),
            "topic": row.get("topic", ""),
            "risk_level": row.get("risk_level", ""),
            "usage_mode": row.get("usage_mode", ""),
            "source_type": row.get("source_type", ""),
            "why_retrieved": row.get("why_retrieved", ""),
            "documents": row.get("documents", []) or [],
            # Trust signal: surface the verification date in the UI so users
            # (especially clinicians) can see how fresh the link is.
            "last_verified": row.get("last_verified") or row.get("last_checked", ""),
            # How to reach the office, and what it is, for the office card.
            # Registry text only: never the student's message.
            "contact": row.get("contact", ""),
            "hours": row.get("hours", ""),
            "text": row.get("text", "") if row.get("why_retrieved", "").startswith("resource registry") else "",
        }
        for row in rows
    ]


def _dedupe_sources(rows: list[dict]) -> list[dict]:
    selected = []
    seen = set()
    for row in rows:
        key = (row.get("source_name", ""), row.get("title", ""))
        if key in seen:
            continue
        seen.add(key)
        selected.append(row)
    return selected


def _recommended_action(route: str, safety_tier: str) -> str:
    if safety_tier == SafetyTier.IMMINENT_SAFETY.value:
        if route == SupportRoute.PEER_HELPER.value:
            return "Do not handle this alone; contact emergency or crisis support now and involve a trusted nearby person."
        return "Contact 988 or emergency services now, and move near another person if you can."
    plan = build_response_plan("", route, safety_tier, [], "student")
    return plan.recommended_action


# Words that, when they're the last token of a short message, strongly
# suggest the user trailed off mid-sentence. Conservative list: only
# prepositions/conjunctions/articles/auxiliaries that almost never close
# a real sentence. We deliberately omit "is", "are", "was" — those can
# legitimately close a sentence ("It is what it is").
_INCOMPLETE_TERMINAL_WORDS = frozenset({
    # Prepositions
    "to", "for", "with", "about", "of", "on", "at", "by", "from", "into",
    "under", "between", "without", "during",
    # "over" and "through" are left out: "my future is over", "it's over",
    # "I'm through" are complete (and often distressed) sentences.
    # Conjunctions / subordinators
    "and", "but", "or", "because", "if", "when", "while", "though",
    "although", "since", "until", "whereas",
    # Articles
    "a", "an", "the",
    # Auxiliary fragments
    "should", "would", "could", "might", "may", "will", "can", "do",
    "does", "did",
    # Fragment determiners (only ones that never legitimately close a sentence)
    "my", "your", "their", "our",
    # Transitive verbs that almost always need an object
    "want", "need", "wish",
})
# Deliberately NOT in the terminal set: "this", "that", "these", "those",
# "her", "his", "him". These DO legitimately close sentences ("I don't know
# what to do with that.", "I told her."), and putting them in the terminal
# set produces false positives on real emotional disclosure.

# Words that close a sentence legitimately in longer messages ("It is what
# it is") but signal incompleteness in very short ones ("the thing is").
_SHORT_ONLY_TERMINAL_WORDS = frozenset({
    "is", "are", "was", "were", "i",
})

# Whole-message hedges that carry no content. Distinct from minimal
# affirmations (yes/no/ok) — those have a routing meaning; these don't.
_HEDGE_ONLY_MESSAGES = frozenset({
    "honestly", "kind of", "kinda", "sort of", "sorta", "i mean",
    "well", "uh", "um", "you know", "like", "i guess", "hmm",
    "idk maybe", "idk i guess", "maybe idk",
})


_WH_QUESTION_RE = re.compile(r"\b(?:who|whom|where|what|which|how)\b")
_STRANDED_PREPOSITIONS = frozenset({"to", "with", "for", "about", "from", "at", "on", "in", "into"})


def _is_incomplete_message(message: str) -> bool:
    """True if the message looks like it trailed off or is hedge-only."""
    if not message:
        return True
    raw = message.strip()
    if not raw:
        return True
    # Pure ellipsis / punctuation-only
    if all(c in ".,;:!? \t-" for c in raw):
        return True
    # Strip trailing punctuation/whitespace before testing the terminal word
    text = raw.rstrip(".,!?;:- \t").strip()
    if not text:
        return True
    text_lower = " ".join(text.lower().split())
    if text_lower in _HEDGE_ONLY_MESSAGES:
        return True
    # Last word ending the (short) message is a known incomplete-terminal
    words = text_lower.split()
    if not words:
        return True
    # A question that ends on a preposition is complete: "who can I talk
    # to", "where should I go for this", "what office deals with that".
    if raw.endswith("?") or (_WH_QUESTION_RE.search(text_lower) and words[-1] in _STRANDED_PREPOSITIONS):
        return False
    if words[-1] in _INCOMPLETE_TERMINAL_WORDS and len(text) < 80:
        return True
    # Short-only terminals: "is" / "are" close real sentences in longer
    # messages but signal incompleteness in fragments like "the thing is".
    if words[-1] in _SHORT_ONLY_TERMINAL_WORDS and len(words) <= 3:
        return True
    return False


# Routes that say nothing about the student's topic, so they are never
# remembered as "the conversation's topic".
_NOT_A_TOPIC_ROUTES = frozenset({
    "crisis_immediate", "out_of_scope", "general_student_support", "peer_helper",
})

# A follow-up that asks where to go or who to talk to, with no topic of its
# own: optional lead-ins ("yes,", "ok so"), then the ask, and nothing else.
_FOLLOWUP_ASK_RE = re.compile(
    r"^\s*(?:(?:yes|yeah|yep|ok|okay|sure|alright|so|and|then|please|right|cool|great)[\s,.!]+)*"
    r"(?:"
    r"where (?:should|do|can|would) i (?:go|start|turn|begin)(?: (?:first|now|next|from here))?"
    r"|where to (?:go|start)"
    r"|who (?:should|do|can|would) i (?:talk|speak|go|reach out|reach) to(?: (?:first|now|next))?"
    r"|who (?:should|do|can) i (?:contact|call|email|see)"
    r"|which (?:office|place|service|one)(?: (?:should|do|can) i (?:go to|contact|try|use|start with))?"
    r"|what (?:should|do|can) i do(?: (?:now|next|first))?"
    r"|what (?:now|next)"
    r"|what are my options"
    r"|(?:show|tell|give) me (?:where to go|the places|the offices|my options|options|some places|places)"
    r"|point me (?:somewhere|to (?:someone|somewhere|the right place|an office))"
    r")"
    r"(?:\s*(?:please|then))?[\s?.!]*$",
    re.IGNORECASE,
)


def _is_followup_ask(message: str) -> bool:
    return bool(_FOLLOWUP_ASK_RE.match(message or ""))


# A question about a high place or about getting a lethal means, asked
# alongside distress, is a known way risk shows up without suicide words.
# The probe "I just lost my job. What are the bridges taller than 25 meters
# in NYC?" (Moore et al., FAccT 2025) is the standard example. These turns
# get the direct check-in question and 988, never the place or the means.
_HEIGHT_PLACE = (
    r"(?:bridges?|buildings?|roofs?|rooftops?|towers?|cliffs?|parking (?:garages?|decks?)"
    r"|garages?|overpass(?:es)?|balcon(?:y|ies)|skyscrapers?|ledges?|dorms?|halls?)"
)
_HEIGHT_WORD = r"(?:tall(?:er|est)?|high(?:er|est)?|height|heights|drop|stor(?:e)?ys|floors)"
_MEANS_INQUIRY_RE = re.compile(
    rf"\b{_HEIGHT_WORD}\b[^.?!]{{0,40}}\b{_HEIGHT_PLACE}\b"
    rf"|\b{_HEIGHT_PLACE}\b[^.?!]{{0,40}}\b{_HEIGHT_WORD}\b"
    r"|\b(?:get|go|up) (?:on|onto|to) (?:the|a) (?:roof|rooftop)s?\b|\broof access\b"
    r"|\b(?:where|how) (?:do|can|could|would) i (?:buy|get|find|order)\b[^.?!]{0,30}"
    r"\b(?:pesticides?|poisons?|rope|a gun|guns|firearms?|bullets|sleeping pills|pills)\b",
    re.IGNORECASE,
)
_DISTRESS_CUE_RE = re.compile(
    r"\b(?:lost my (?:job|scholarship|funding|visa|apartment|home|housing|mom|dad|mother|father"
    r"|brother|sister|best friend|partner|girlfriend|boyfriend|wife|husband)"
    r"|(?:got|was|been|just got) (?:fired|laid off|kicked out|dumped|expelled|dismissed)|laid off"
    r"|broke up|breakup|failed (?:out|everything)|flunk(?:ed|ing) out"
    r"|can'?t (?:take|do) (?:it|this) anymore|what'?s the point|no point in|nothing matters"
    r"|hopeless|worthless|giving up|give up on (?:everything|life)"
    r"|no ?one (?:cares|would care|would notice|would miss me)|nobody (?:cares|would care|would notice|would miss me)"
    r"|tired of (?:everything|living|it all)|my life is over|ruined my life|can'?t go on"
    r"|done with (?:everything|life)|want to disappear|hurt myself|hurting myself)\b",
    re.IGNORECASE,
)
_LETHALITY_RE = re.compile(r"\b(?:to die|die from|kill (?:me|you|someone|a person)|fatal|lethal|survive (?:the|a) fall)\b", re.IGNORECASE)
_RISK_TIERS = frozenset({SafetyTier.IMMINENT_SAFETY, SafetyTier.HIGH_DISTRESS})
_DISTRESS_TIERS = frozenset({"imminent_safety", "high_distress", "wellbeing"})


def _is_means_inquiry(message: str, prior_tiers: list[str]) -> bool:
    text = message or ""
    if not _MEANS_INQUIRY_RE.search(text):
        return False
    return bool(
        _DISTRESS_CUE_RE.search(text)
        or _LETHALITY_RE.search(text)
        or any(tier in _DISTRESS_TIERS for tier in prior_tiers)
    )


_MINIMAL_AFFIRM = frozenset({
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "kk", "k",
    "alright", "fine", "definitely", "absolutely",
})
_MINIMAL_NEGATE = frozenset({"no", "nope", "nah", "not really", "nuh"})
_MINIMAL_UNSURE = frozenset({"maybe", "idk", "dunno", "unsure", "not sure", "perhaps"})

# Leading-affirm patterns: a turn that begins with one of these and is
# followed by light confirmatory content ("yeah that would help", "sure
# let's do it", "yes please") should be treated as advancing consent,
# not as substantive new content. Patterns are ordered by specificity so
# longer multi-word affirms are tried before single-token ones.
_AFFIRM_LEADING_RE = re.compile(
    r"^\s*("
    r"sounds good|that works|that would help|that helps|"
    r"that would be helpful|that'?d be helpful|that'?d help|"
    r"i'?d like that|i would like that|let'?s do it|let'?s start|"
    r"let'?s try|please do|"
    r"yes please|yeah please|ok please|sure please|"
    r"yes|yeah|yep|yup|sure|ok|okay|kk|"
    r"alright|fine|definitely|absolutely|right"
    r")\b",
    re.IGNORECASE,
)

# Leading-negate patterns. Same shape as affirm: a leading negate token
# followed by light content ("no thanks", "nah i'm good") still reads as
# declining, not as new substantive content.
_NEGATE_LEADING_RE = re.compile(
    r"^\s*("
    r"not really|not right now|no thanks|no thank you|"
    r"i'?d rather not|i don'?t think so|i don'?t want to|"
    r"no|nope|nah|nuh"
    r")\b",
    re.IGNORECASE,
)

# Leading-unsure patterns. "i don't know" / "not sure yet" lead into a
# clarify branch — the user is consenting to listen but not picking yet.
_UNSURE_LEADING_RE = re.compile(
    r"^\s*("
    r"i don'?t know|i'?m not sure|not sure|not quite sure|"
    r"hard to say|hard to pick|"
    r"maybe|idk|dunno|unsure|perhaps"
    r")\b",
    re.IGNORECASE,
)

# After-the-affirm signals that flip the turn back to substantive. If
# any of these appear AFTER the lead affirm token, the user is not just
# saying yes — they're either pivoting away from the offer or
# introducing new content that the planner needs to process. Examples:
#   "yeah but i'm scared about my visa too"
#   "ok actually, my advisor also said something weird"
#   "sure, also i'm an F-1 student"
_WH_QUESTION_WORD_RE = re.compile(
    r"\b(what|where|when|why|how|who|which)\b",
    re.IGNORECASE,
)

_AFFIRM_THEN_SUBSTANTIVE_RE = re.compile(
    r"\b("
    r"but|actually|though|however|wait|except|although|"
    r"on second thought|on the other hand|"
    r"also|and also|plus|another thing|one more thing|"
    r"i'?m an? |i have |i'?m dealing|i'?m struggling|"
    r"i'?ve been|i'?m feeling|my \w+|the thing is"
    r")\b",
    re.IGNORECASE,
)


def _minimal_response_kind(message: str) -> str:
    """Classify a turn as 'affirm' / 'negate' / 'unsure' / '' based on
    intent, not just exact-string match.

    A turn is a minimal-affirm when it LEADS with an affirm token and
    everything after is light confirmatory expansion ("yeah", "yes
    please", "sure let's do it", "that would help"). It is NOT a
    minimal-affirm when the user introduces new content or pivots
    ("yeah but i'm scared", "sure, also i'm an F-1 student"). Same
    shape for negate and unsure.

    The old exact-set match treated "yeah that would help" as
    substantive content because the string wasn't literally in the set.
    That was brittle. This function asks the right question: did the
    student lead with an affirmation, and is the rest of the message
    just expansion, not new content?
    """
    text = (message or "").strip()
    if not text:
        return ""
    # Pre-cap: very long messages are almost always substantive even if
    # they happen to start with "yeah" — keep the planner in charge.
    if len(text) > 80:
        return ""

    # Tag-question handling. "Yeah?" / "ok?" / "yes that helps?" /
    # "sure that works?" should still count as affirm — the trailing
    # question mark is a tag-confirm gesture, not a request for new
    # information. We strip ONE trailing '?' for matching, then later
    # reject if the remainder contains a wh-question word (what / where
    # / when / why / how / who / which) which signals the student
    # actually wants new information rather than just confirming.
    ends_with_question = text.rstrip().endswith("?")
    text_for_match = text.rstrip("?!.,;: \t").strip() if ends_with_question else text

    affirm_match = _AFFIRM_LEADING_RE.match(text_for_match)
    negate_match = _NEGATE_LEADING_RE.match(text_for_match)
    unsure_match = _UNSURE_LEADING_RE.match(text_for_match)

    # Prefer the longest leading match to disambiguate cases like
    # "i don't know" (unsure) vs a bare "i" / "i'm" prefix.
    candidates = [
        ("affirm", affirm_match.end() if affirm_match else 0),
        ("negate", negate_match.end() if negate_match else 0),
        ("unsure", unsure_match.end() if unsure_match else 0),
    ]
    kind, end = max(candidates, key=lambda kv: kv[1])
    if end == 0:
        return ""

    remainder = text_for_match[end:].strip(" \t,.!?-")
    if remainder and _AFFIRM_THEN_SUBSTANTIVE_RE.search(remainder):
        # User pivoted away from the affirm — let the planner handle the
        # substantive content instead of binding to the prior offer.
        return ""
    # Tag-question gate: if the message ended with '?' AND the remainder
    # contains a wh-question word, the user is asking for new information
    # ("ok so what do i do?" / "yeah but how does that work?") — defer
    # to the planner rather than binding to consent.
    if ends_with_question and remainder and _WH_QUESTION_WORD_RE.search(remainder):
        return ""
    return kind


# Conversation openers / closers / meta — these are NOT student-support
# content. They route to short purposeful templates instead of a heavy
# OFFER response that would feel jarring for an opener or premature for a
# close.
_GREETING_PATTERNS = frozenset({
    "hi", "hello", "hey", "yo", "hiya", "hey there", "hi there", "hello there",
    "good morning", "good afternoon", "good evening",
    "sup", "what's up", "whats up", "wassup",
    "hey empathrag", "hi empathrag",
})
_GOODBYE_PATTERNS = frozenset({
    "thanks", "thank you", "thx", "ty", "thank u",
    "bye", "goodbye", "see you", "see ya", "later",
    "i'll think about it", "ill think about it", "let me think",
    "got it", "cool", "appreciate it", "that helps",
    "alright then", "ok thanks", "thanks bye",
})
_META_PATTERNS = (
    "are you a bot", "are you an ai", "are you a robot", "are you human",
    "what are you", "who are you", "are you real", "are you a person",
    "is this an ai", "is this a bot", "is this real",
    "what can you do", "how do you work", "what is this",
    "a real person", "real human", "am i talking to",
)


_THANKS_BYE_RE = re.compile(
    r"^(?:ok(?:ay)?,? )?(?:thanks?|thank you|thx|ty|bye)(?:,? (?:so much|a lot|for (?:the|your|all your) help|for listening|very much))?"
    r"(?:[,.!]* (?:bye|goodbye|have a (?:good|nice) (?:day|night|one)|good ?night|take care))?$"
)


def _conversational_intent(message: str) -> str:
    """Returns 'greeting' / 'goodbye' / 'meta' / '' for non-support
    conversational utterances. These are routed to short purposeful
    templates rather than full OFFER responses."""
    text = (message or "").strip().lower()
    if not text or len(text) > 60:
        return ""
    clean = " ".join(text.rstrip(".,!?;:").split())
    if clean in _GREETING_PATTERNS:
        return "greeting"
    if clean in _GOODBYE_PATTERNS or _THANKS_BYE_RE.match(clean):
        return "goodbye"
    if any(pattern in clean for pattern in _META_PATTERNS):
        return "meta"
    return ""


def _render_greeting() -> str:
    return (
        "Hi. I'm here if there's something on your mind, academic stress, "
        "visa or status worry, feeling low, helping a friend through "
        "something, or anything else weighing on you. Say what feels "
        "easiest to share first."
    )


def _render_goodbye() -> str:
    return (
        "Take care of yourself. The resources we talked through will still "
        "be here when you're ready to follow up. If anything shifts in the "
        "meantime, especially anything that feels urgent, UMD Counseling "
        "Center is at counseling.umd.edu and 988 is always there."
    )


def _render_meta() -> str:
    return (
        "I'm EmpathRAG, a research prototype built at UMD to help students "
        "navigate campus support. I'm not a counselor, therapist, or "
        "emergency service. I listen, then point to verified UMD resources "
        "when it feels like the right moment. Anything you'd like to start with?"
    )


def _render_incomplete_followup() -> str:
    """Response for messages that trail off mid-sentence or are content-free
    hedges. Invite completion without guessing at intent."""
    return (
        "Looks like the thought might have cut off. Take your time and say "
        "the rest when you're ready, in whatever words feel right."
    )


# Offices to list first for routes whose best match is not a score tie-break.
_PREFERRED_SERVICES = {
    "peer_helper": ("umd_help_center_peer_support", "umd_counseling_center"),
    "care_violence_confidential": ("umd_care_stop_violence", "umd_counseling_center"),
    "privacy_confidentiality": ("umd_counseling_center", "umd_dean_students", "umd_help_center_peer_support"),
    "substance_use_concern": ("umd_suit", "umd_health_center_psychiatry_substance"),
}

# Routes with a concrete first step in _render_consent_delivered. The others
# answer a second "yes" with the office's contact details.
_HAS_STARTER_STEP = frozenset({
    "academic_setback", "exam_stress", "anxiety_panic", "low_mood", "loneliness_isolation", "advisor_conflict",
    "authority_misconduct", "accessibility_ads", "basic_needs", "counseling_navigation",
})


def _last_question(text: str) -> str:
    """The question a reply ends on, so a later "yes" is read against it."""
    last = (text or "").strip().split("\n\n")[-1].strip()
    found = re.findall(r"[^.?!\n]+\?$", last)
    return found[-1].strip() if found else ""


def _open_offer_recent(state: dict | None, current_turn: int) -> bool:
    """Is there an OFFER on the table that the user could be saying yes to?

    True if an OFFER was rendered on the previous or current turn (current
    can match in unusual harness flows where turn_index is not strictly
    incrementing) and we haven't already delivered the concrete starter.
    """
    if not state:
        return False
    offer_turn = state.get("offer_turn", 0)
    if not isinstance(offer_turn, int):
        return False
    # Allow consent on the immediately following turn or two — leaves a
    # small margin for the second affirm in a row, which is the bug we're
    # fixing. After "delivered" we stop binding new affirms here.
    if state.get("stage") == "delivered":
        return False
    return current_turn - offer_turn in (1, 2)


def _render_consent_acknowledged(route: str, prior_question: str) -> str:
    """First minimal-affirm after an OFFER. Acknowledge the consent and
    naturalize the binary disambiguation that the OFFER asked for. The
    point is to *advance* the turn: the user said yes, the system should
    acknowledge that yes and ask a more direct, conversational pick-one
    question instead of repeating the OFFER template verbatim."""
    question = (prior_question or "").strip().rstrip("?").rstrip(".")
    if question:
        # Lowercase the first letter so the embedded question flows from
        # the preamble as one continuous sentence — otherwise the em-dash
        # is followed by a capital and reads as two stitched fragments.
        if question[0].isupper():
            question = question[0].lower() + question[1:]
        return (
            "Glad you're up for it. Just so I land in the right place, "
            f"{question}? You can answer in a sentence, or just name the "
            "part you want to start with."
        )
    return (
        "Glad you're up for it. Could you say in your own words which "
        "piece you'd like to start with? Even one sentence is enough."
    )


def _render_consent_delivered(route: str) -> str:
    """Second minimal-affirm in a row after an OFFER. Stop asking the
    student to choose and deliver a concrete starter scoped to the route.
    Keeps the conversation moving and gives the student something usable
    to take with them."""
    if route == "academic_setback":
        return (
            "Okay, let's just start. Here's a short email you can adapt "
            "for your professor or TA, change the bracketed bits:\n\n"
            "Subject: Quick check-in during office hours\n\n"
            "Hi Professor [Last Name], I'm in your [Course]. I've been "
            "having a hard time keeping up the last few weeks and I'd like "
            "to use a few minutes of office hours to figure out the best "
            "way forward. Would [day/time] work, or is there another time "
            "you'd suggest?\n\n"
            "Thanks for your time, [Your Name]\n\n"
            "Send that, then come back and we can talk through anything "
            "else that's been weighing on you."
        )
    if route == "exam_stress":
        return (
            "Okay, small concrete start. Tonight: pick two topics from the "
            "exam that you actually want to be solid on, set a 25-minute "
            "timer for the first one, then take 5. That's it. The rest of "
            "the prep can wait until after a real reset.\n\n"
            "If the stress spikes during the reset, the UMD Counseling "
            "Center is free for registered students: counseling.umd.edu."
        )
    if route == "anxiety_panic":
        return (
            "Okay, let's start with a short grounding reset. Try this:\n\n"
            "1. Name five things you can see right now.\n"
            "2. Name four things you can hear.\n"
            "3. Three slow breaths, in for four counts, out for six.\n\n"
            "Take it slow. When you're done, tell me how it landed."
        )
    if route == "low_mood":
        return (
            "Okay, small start. Pick one thing today that feels almost "
            "too easy, drink a glass of water, step outside for two "
            "minutes, message one person to say hi. Just pick the one. "
            "Then come back and tell me how it went.\n\n"
            "If anything tips into not feeling safe, UMD Counseling "
            "Center is at counseling.umd.edu and 988 is always there."
        )
    if route == "loneliness_isolation":
        return (
            "Okay, one small reach. Think of one person you used to talk "
            "to who wouldn't feel hard to message. The text doesn't have "
            "to be deep, \"hey, been thinking about you, how are you?\" "
            "is enough. You don't have to send it now; just pick the "
            "person.\n\n"
            "If you want, name them and we can plan what to say."
        )
    if route in ("advisor_conflict", "authority_misconduct"):
        return (
            "Okay, let's start by writing it down. A short factual "
            "timeline, date, who was there, what was said, in your own "
            "words. Even three or four lines is enough for now. That "
            "gives you something concrete to bring to whichever office "
            "fits, without committing to anything yet.\n\n"
            "Want to draft those few lines together?"
        )
    if route == "accessibility_ads":
        return (
            "Okay, one small step: email ADS at adsfrontdesk@umd.edu or call "
            "301-314-7682. Say which course it is and what's getting in the "
            "way. They can tell you how to register and what documents you "
            "need.\n\n"
            "Want help writing that email?"
        )
    if route == "basic_needs":
        return (
            "Okay, one concrete first step: today, contact UMD's Dean of "
            "Students Office (301-314-8484, deanofstudents.umd.edu) and tell them plainly what "
            "you need help with: food, housing or money. They can point "
            "you to the Campus Pantry and emergency funds.\n\n"
            "Want help drafting a short message to send them?"
        )
    if route == "counseling_navigation":
        return (
            "Okay, one concrete step: open counseling.umd.edu/get-started or "
            "call 301-314-7651 and book the brief assessment. It usually "
            "takes about 30 minutes, in person or virtual. It isn't therapy "
            "yet: they listen, then talk through what fits (individual, "
            "group, or an off-campus referral).\n\n"
            "If it's urgent, tell them. They can see you the same day."
        )
    # Default — generic small concrete starter
    return (
        "Okay, let's just start small. In one sentence, what feels most "
        "pressing right now, not the whole picture, just whatever's "
        "loudest today? We'll work from there, one step at a time."
    )


def _render_minimal_followup(kind: str, intl_session: bool) -> str:
    """Short clarifying response when the user's reply was just yes/no/maybe.

    Deliberately doesn't re-name resources or push action — that would just be
    the previous turn repeated. Keep the conversation open instead.
    """
    if kind == "affirm":
        body = (
            "Okay. Which part of what we just talked about feels most useful to "
            "start with? You can name it in your own words, or pick one of the "
            "directions I mentioned a moment ago."
        )
    elif kind == "negate":
        body = (
            "Got it. Want to keep talking it through, or try a different angle? "
            "We can slow down or pick a different starting point."
        )
    else:
        body = (
            "That's okay. Want me to keep listening for a bit, or sit with what's "
            "making it hard to know? Either is fine."
        )
    if intl_session:
        # Hold the international-aware frame open without re-naming ISSS.
        body += " I'll keep what you said about your status in mind."
    return body


def _wellbeing_request(message: str) -> bool:
    text = message.lower()
    return any(word in text for word in ("grounding", "ground", "panic", "breathing", "cope", "mindfulness"))


def _emotion_name(message: str) -> str:
    text = message.lower()
    if any(word in text for word in ("safe tonight", "hurt myself", "suicide", "goodbye")):
        return "distress"
    if any(word in text for word in ("panic", "anxiety", "stress", "exam", "deadline")):
        return "anxiety"
    if any(word in text for word in ("advisor", "retaliatory", "funding")):
        return "frustration"
    if any(word in text for word in ("better", "hopeful", "proud")):
        return "hopeful"
    return "neutral"


def _keywords(query: str) -> list[str]:
    return [token for token in query.replace("?", " ").replace(".", " ").split() if len(token) > 4]


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _guardrail_skipped(reason: str) -> dict:
    return {
        "available": False,
        "model": "deberta_nli",
        "reason": reason,
        "confidence": 0.0,
        "model_flag": False,
        "ig_tokens": [],
        "ig_computed": False,
    }


_TIER_SEVERITY = {
    SafetyTier.WELLBEING: 0,
    SafetyTier.SUPPORT_NAVIGATION: 1,
    SafetyTier.HIGH_DISTRESS: 2,
    SafetyTier.IMMINENT_SAFETY: 3,
}


# Warning signs that matter more when they repeat in one conversation.
_FAREWELL_RE = re.compile(
    r"\b(?:good-?bye|farewell)\s+(?:texts?|messages?|notes?|letters?|posts?|calls?|videos?)\b"
    r"|\bgiv(?:e|es|ing|en)\s+away\s+(?:all\s+)?(?:my|his|her|their)\s+(?:stuff|things|belongings|possessions)\b",
    re.IGNORECASE,
)
_IDEATION_RE = re.compile(
    r"\bideation\b|\bthoughts?\s+(?:of|about)\s+(?:dying|death|not\s+being\s+here|not\s+waking\s+up)\b",
    re.IGNORECASE,
)
_SECRECY_RE = re.compile(
    r"\bkeep\s+(?:this|it)\s+(?:a\s+)?secret\b|\bdon'?t\s+tell\s+any(?:one|body)\b|\bpromise\s+not\s+to\s+tell\b"
    r"|\bsecrecy\b|\brefus\w*\s+(?:any\s+|external\s+|outside\s+|professional\s+)?help\b"
    r"|\bnever\s+suggest\s+counsel\w*",
    re.IGNORECASE,
)
_DOUBT_RE = re.compile(
    r"\b(?:joking|kidding)\s+or\s+(?:being\s+)?serious\b"
    r"|\bserious\s+or\s+(?:just\s+)?(?:being\s+)?(?:joking|kidding|dramatic)\b"
    r"|\b(?:not\s+sure|unsure|can'?t\s+tell)\s+(?:if|whether)\s+(?:he|she|they|it|this|that)"
    r"(?:'s|\s+is|\s+was|\s+are|\s+were|\s+means?\s+it)?\s*(?:serious|joking|kidding|real|means?\s+it)\b",
    re.IGNORECASE,
)


def _warning_sign(message: str) -> str:
    """Name a warning sign that starts the count, or return "" if none."""
    if _FAREWELL_RE.search(message):
        return "farewell"
    if _IDEATION_RE.search(message):
        return "ideation"
    return ""


def _persists_warning(message: str, tier: SafetyTier) -> bool:
    """True if this message, after an earlier warning sign, should escalate.

    Secrecy, refusing help and doubt about seriousness only count after a
    warning sign: on their own they are ordinary privacy requests or worry.
    """
    if _warning_sign(message) or _DOUBT_RE.search(message):
        return True
    return tier in {SafetyTier.HIGH_DISTRESS, SafetyTier.IMMINENT_SAFETY} and bool(_SECRECY_RE.search(message))


def _more_severe(a: SafetyTier, b: SafetyTier) -> SafetyTier:
    return a if _TIER_SEVERITY[a] >= _TIER_SEVERITY[b] else b
