"""Constrained response planning for EmpathRAG Core.

Three layers compose the chat response:

1. Per-route content (validation / reframe / recommended action / follow-up).
2. Conversation stage (LISTEN / PERMISSION / OFFER) — controls *how much* of the
   plan surfaces and how directive the wording is.
3. Cross-cutting concern flags (international_concern) — append context-aware
   paragraphs without changing the route.

Stages:

* ``LISTEN``     - turn 1, listen-eligible route, no explicit ask.
                   Acknowledge with reflection in the user's frame, plus a soft
                   options hint so they know what's available without being
                   pushed.
* ``PERMISSION`` - turn 2, still no explicit ask. Different opener than
                   listen (no repetition), names 1-2 specific resources
                   gently, asks permission to share more.
* ``OFFER``      - turn 3+, explicit ask, always-direct route, or imminent
                   safety. Full plan with named resources and follow-up.

Always-direct routes skip LISTEN entirely so users with explicit asks get help
immediately. Crisis bypasses everything via render_crisis_response().
"""

from __future__ import annotations

import re

from dataclasses import dataclass, field
from typing import Tuple

from .languages import INTERPRETER_LINE, crisis_in_another_language
from .service_graph import closure_text
from .v2_schema import SupportRoute, _GRIEF_RE, _INTEGRITY_RE, _ROOMMATE_CONFLICT_RE


LISTEN = "listen"
PERMISSION = "permission"
OFFER = "offer"
# CLARIFY is set by the planner for minimal-affirm / incomplete / truncated
# messages — short open-ended responses that intentionally skip the
# OFFER-stage output guard. Exported here as a string constant so callers
# don't reach for stringly-typed values.
CLARIFY = "clarify"


# Routes that always go straight to OFFER. The prompt itself is an explicit
# practical ask (ADS, counseling navigation, basic needs) or the safety/scope
# contract requires immediate, direct guidance.
ALWAYS_DIRECT_ROUTES = frozenset({
    SupportRoute.ACCESSIBILITY_ADS.value,
    SupportRoute.COUNSELING_NAVIGATION.value,
    SupportRoute.BASIC_NEEDS.value,
    SupportRoute.ADVISOR_CONFLICT.value,
    SupportRoute.PEER_HELPER.value,
    SupportRoute.CRISIS_IMMEDIATE.value,
    SupportRoute.OUT_OF_SCOPE.value,
    SupportRoute.CARE_VIOLENCE_CONFIDENTIAL.value,
    SupportRoute.AUTHORITY_MISCONDUCT.value,
    # Privacy / confidentiality is always-direct: when a student asks "is
    # this confidential" or "will they tell my parents", they want the
    # factual orientation now, not a LISTEN reflection.
    SupportRoute.PRIVACY_CONFIDENTIALITY.value,
})

EXPLICIT_ASK_PATTERNS = (
    # Direct asks
    "what should i", "what do i do", "how do i", "where do i",
    "what can i do", "how can i", "who do i", "where can i",
    "any advice", "any tips", "can you help", "help me",
    "options", "resources", "what are the", "tell me how",
    "should i", "i need to", "i want to", "i'm ready",
    "next step", "what now", "what happens", "who can help", "who can i", "who could i", "find someone",
    "talk to someone", "someone help",
    # Yes/no factual questions ("is it legal", "will I get deported", "can I work")
    "is it ", "is this ", "is that ", "is there ",
    "will i ", "will it ", "will they ", "will that ",
    "can i ", "could i ", "could it ", "may i ",
    "do i need", "do they ", "does it ", "does this ",
    "am i allowed", "am i able",
    # Factual question stems often used by international students
    "is it legal", "is it allowed", "is it ok", "is it fine", "is it safe",
    "is it true", "is it possible", "is it fair",
    "what are the rules", "what's the rule", "what's the policy",
)


# Sub-topic detection for international/F-1 students.  When we hit any of these
# the OFFER stage uses a topic-specific factual template instead of the generic
# academic-stress one - so a question like "can I work on campus after
# graduation?" gets a real factual answer routed through ISSS instead of a
# generic "that sounds heavy" reflection.
INTL_TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "work_authorization": (
        "work on campus", "work off campus", "on-campus work", "off-campus work",
        "after graduation", "post-graduation", "post graduation",
        "opt", "cpt", "stem extension", "stem opt",
        "employment authorization", "work authorization",
        "ead card", "i-765", "h-1b", "h1b", "h1-b",
        "internship", "job offer", "paid work", "legally work",
    ),
    "academic_standing": (
        "academic standing", "academic probation",
        "fail my class", "fail my course", "fail a class", "fail a course",
        "fail one of", "failing my class", "failing my course",
        "failing a class", "failing one of",
        "withdraw", "withdrawal", "drop a class", "drop the class",
        "drop a course", "dropping a class", "dropping a course", "drop below", "affects my status", "course load", "credit load",
        "full-time enrollment", "minimum credits", "full time",
        "f-1 status", "f1 status", "affect my status", "affect my f-1",
        "affect my visa", "affect my i-20",
    ),
    "visa_status": (
        "visa renewal", "visa expir", "visa stamp", "visa appointment",
        "consulate", "embassy", "visa interview",
        "i-20 expir", "extension of stay", "change of status",
    ),
    "deportation_fear": (
        "deport", "sent home", "lose my status", "lose status",
        "out of status", "fall out of status",
        "back to my country", "go back home", "have to leave",
    ),
}


def classify_intl_topic(message: str) -> str:
    """Return the most specific international sub-topic, or '' if none."""
    text = (message or "").lower()
    # Order matters: more specific topics win. Work authorization first because
    # it's the most common and most factual.
    for topic in ("work_authorization", "visa_status", "academic_standing", "deportation_fear"):
        for kw in INTL_TOPIC_KEYWORDS[topic]:
            if kw in text:
                return topic
    return ""

# Cues that the student is talking about visa / international-status pressure.
# F-1 students carry a different weight on academic outcomes (status tied to
# enrollment + grades + SEVIS reporting). Catching these signals lets us
# acknowledge the layered fear and surface ISSS, which handles things regular
# counseling can't.
INTERNATIONAL_PATTERNS = (
    "deport", "deportation", "f-1", "f1 ", " f1", " f1.",
    "visa", "i-20", "i20", "sevis", "sevp",
    "international student", "international students",
    "opt ", " opt.", "cpt ", " cpt.",
    "academic standing",
    "back to my country", "sent home", "lose my status",
)

# Reusable ISSS source dict that we inject into retrieved sources whenever we
# detect an international concern, so the Support card actually shows ISSS
# alongside whatever the route normally surfaces.
INTERNATIONAL_SOURCE_HINT = {
    "service_id": "umd_isss",
    "source_id": "umd_isss",
    "source_name": "UMD International Student & Scholar Services (ISSS)",
    "title": "UMD International Student & Scholar Services (ISSS)",
    "topic": "international_student_support",
    "risk_level": "safe",
    "usage_mode": "retrieval",
    "source_type": "university_resource",
    "url": "https://marylandglobal.umd.edu/global-learning-all/international-students-scholars/connect-isss",
    "why_retrieved": "international_concern_detected",
}


@dataclass(frozen=True)
class ResponsePlan:
    route: str
    safety_tier: str
    validation: str
    reframe: str
    recommended_action: str
    support_option: str
    backup_option: str
    follow_up_question: str
    listen_reflection: str = ""
    listen_invite: str = ""
    permission_opener: str = ""
    international_concern: bool = False
    retrieved_sources: Tuple[dict, ...] = field(default_factory=tuple)

    def render(self, stage: str = OFFER) -> str:
        if self.safety_tier == "imminent_safety":
            stage = OFFER
        if stage == LISTEN:
            return self._render_listen()
        if stage == PERMISSION:
            return self._render_permission()
        return self._render_offer()

    # ------------------------------------------------------------------
    def _resource_names(self, n: int = 2) -> list[str]:
        names: list[str] = []
        for src in self.retrieved_sources[:8]:
            nm = (src.get("source_name") or src.get("title") or "").strip()
            if nm and nm not in names:
                names.append(nm)
            if len(names) >= n:
                break
        return names

    def _phrase_resources(self, names: list[str]) -> str:
        if not names:
            return ""
        if len(names) == 1:
            return names[0]
        if len(names) == 2:
            return f"{names[0]} and {names[1]}"
        return f"{names[0]}, {names[1]}, and a couple of others"

    # ------------------------------------------------------------------
    # Stage renderers
    # ------------------------------------------------------------------
    def _render_listen(self) -> str:
        opener = self.listen_reflection or f"{self.validation} {self.reframe}".strip()

        intl_ack = ""
        if self.international_concern:
            intl_ack = (
                "I also hear a visa or status worry in this. UMD's International Student & "
                "Scholar Services (ISSS) handles that part, separately from counseling."
            )

        invite = self.listen_invite or "I'm here. Want to tell me more about what's coming up for you?"
        options = (
            "If it would help, I can keep listening, sit with what's underneath, "
            "or point you toward a place to start when you're ready. "
            "Whichever you want."
        )

        parts = [opener]
        if intl_ack:
            parts.append(intl_ack)
        parts.append(invite)
        parts.append(options)
        return "\n\n".join(parts)

    def _render_permission(self) -> str:
        # Use a different opener than listen so back-to-back turns don't repeat.
        opener = self.permission_opener or "Thanks for staying with this."

        names = self._resource_names(2)
        phrase = self._phrase_resources(names)
        if phrase:
            hint = (
                f"When you want to widen this out: {phrase} are usually the most useful "
                "starting points for what you've described, or we can keep talking, "
                "no pressure either way."
            )
        else:
            hint = (
                "When you want to widen this out, I can point you toward a couple of "
                "specific places that fit, or we can keep talking, no pressure either way."
            )

        intl_line = ""
        if self.international_concern:
            intl_line = (
                "If the visa or academic-standing piece is part of why this feels so big, "
                "UMD's International Student & Scholar Services (ISSS) has advisors who "
                "specifically handle that. That's a different conversation from regular "
                "counseling, and it's a good one to have early."
            )

        parts = [opener]
        if intl_line:
            parts.append(intl_line)
        parts.append(hint)
        return "\n\n".join(parts)

    def _render_offer(self) -> str:
        parts = [f"{self.validation} {self.reframe}".strip()]
        if self.recommended_action:
            parts.append(self.recommended_action)

        # Soft, named resource mention. Only for routes where it adds value.
        # The Support card UI on the right surfaces verified links + last-
        # verified dates already, so the chat bubble doesn't need to point
        # at the panel — that text used to leak into the LLM rephrase and
        # read as a UI instruction inside what should be conversational
        # prose.
        if self.route not in ("crisis_immediate", "out_of_scope", "peer_helper", "care_violence_confidential"):
            names = self._resource_names(2)
            phrase = self._phrase_resources(names)
            if phrase:
                parts.append(f"Specific places worth knowing: {phrase}.")

        if self.international_concern and self.route not in ("crisis_immediate", "out_of_scope"):
            parts.append(
                "For the visa side, talk to UMD's International Student & Scholar "
                "Services (ISSS) early, before you drop a class or change anything. They "
                "can tell you what it means for your status."
            )

        # Essential safety / scope content for specific routes
        if self.route in ("peer_helper", "out_of_scope") and self.support_option:
            parts.append(self.support_option)
        if self.route == "peer_helper" and self.backup_option:
            parts.append(self.backup_option)
        if self.follow_up_question:
            parts.append(self.follow_up_question)
        return "\n\n".join(p for p in parts if p)


def has_international_concern(message: str) -> bool:
    text = (message or "").lower()
    return any(p in text for p in INTERNATIONAL_PATTERNS)


def decide_stage(message: str, route: str, safety_tier: str, turn_index: int) -> str:
    """Decide which conversation stage applies for this turn."""
    if safety_tier == "imminent_safety":
        return OFFER
    if route in ALWAYS_DIRECT_ROUTES:
        return OFFER
    if _has_explicit_ask(message):
        return OFFER
    # If the user asked a factual question (question mark) about a specific
    # F-1 / international sub-topic, that deserves a real answer. Not a
    # generic LISTEN reflection. Catches phrasings like "Will get deported?"
    # or "Is this OK?" that don't match the regular ask patterns.
    if "?" in (message or "") and classify_intl_topic(message):
        return OFFER
    if turn_index >= 3:
        return OFFER
    if turn_index == 2:
        return PERMISSION
    return LISTEN


def _has_explicit_ask(message: str) -> bool:
    text = (message or "").lower()
    return any(pattern in text for pattern in EXPLICIT_ASK_PATTERNS)


def build_response_plan(
    message: str,
    route: str,
    safety_tier: str,
    retrieved_sources: list[dict],
    audience_mode: str = "student",
    international_concern_override: bool | None = None,
) -> ResponsePlan:
    source_label = _source_label(retrieved_sources)
    if international_concern_override is None:
        international_concern = has_international_concern(message)
    else:
        international_concern = bool(international_concern_override)

    # When international concern is detected, ensure ISSS is in the retrieved
    # source list so it shows up on the Support card alongside whatever the
    # router otherwise surfaces.
    enriched_sources: list[dict] = list(retrieved_sources or [])
    if international_concern:
        already_has_isss = any(
            (s.get("source_name") or "").lower().startswith("umd international")
            or (s.get("service_id") or "").startswith("umd_isss")
            for s in enriched_sources
        )
        if not already_has_isss:
            enriched_sources = [INTERNATIONAL_SOURCE_HINT] + enriched_sources

    sources_tuple = tuple(enriched_sources)
    common = {
        "international_concern": international_concern,
        "retrieved_sources": sources_tuple,
    }

    if route == SupportRoute.CARE_VIOLENCE_CONFIDENTIAL.value:
        return ResponsePlan(
            route,
            safety_tier,
            "I'm really sorry. What you're describing is serious, and it is never the fault of the person it happens to.",
            "Nobody has to report anything or decide anything today.",
            "UMD CARE to Stop Violence is free and confidential, and talking to them is not a report. They can explain medical care, "
            "reporting and safety options, for you or for someone you're supporting. If something happened recently, "
            "ask about medical care soon: some options are time-sensitive. A forensic exam doesn't commit anyone to a police report.",
            "",
            "",
            "If anyone is in danger now, call 911. RAINN's hotline is open 24/7 at 800-656-4673."
            + _care_closure(),
            **common,
        )

    if route == SupportRoute.ACADEMIC_SETBACK.value and mentions_integrity(message):
        return ResponsePlan(
            route,
            safety_tier,
            "That's a stressful spot to be in, and it's better to know the process than to guess.",
            "UMD's Office of Student Conduct handles academic integrity cases.",
            "A good first step: read any email you've received closely, note the dates, and ask the Office of Student Conduct "
            "what happens next and what your rights are. Write down what happened while it's fresh.",
            "",
            "",
            "Have you had an email about it yet, or are you waiting to hear?",
            listen_reflection=(
                "That's a stressful spot to be in, and waiting to find out what happens can be the worst part."
            ),
            listen_invite="Have you had an email about it yet, or are you waiting to hear?",
            permission_opener="It helps to know the process instead of guessing.",
            **common,
        )

    if route == SupportRoute.LOW_MOOD.value and _GRIEF_RE.search(message or ""):
        return ResponsePlan(
            route,
            safety_tier,
            "I'm so sorry for your loss.",
            "You don't have to be okay, and you don't have to handle school as if nothing happened.",
            "If you have exams or deadlines, email your professors soon, before the due date if you can. One line is enough: "
            "there's been a death, and you'd like to ask about your options. The Counseling Center is free for registered "
            "students if you want someone to talk to.",
            "",
            "",
            "What's coming up first that you're worried about?",
            listen_reflection="I'm so sorry for your loss. You don't have to handle everything as if nothing happened.",
            listen_invite="Do you want to tell me about them, or about what's coming up that you're worried about?",
            permission_opener="Thank you for telling me. Grief takes up a lot of room.",
            **common,
        )

    if route == SupportRoute.ACADEMIC_SETBACK.value:
        return ResponsePlan(
            route,
            safety_tier,
            "I'm sorry. That is a hard thing to deal with.",
            "One result does not decide the whole semester, even when it feels that way today.",
            "A good first step is a short email to your professor or TA asking for office hours, to find out what went wrong and what your options are for the rest of the course.",
            f"Use {source_label} if the stress is affecting sleep, panic, or your ability to function.",
            "If the situation starts feeling unsafe, switch from academic planning to crisis or human support immediately.",
            "Do you want an email you could adapt, or would you rather talk it through first?",
            listen_reflection=(
                "I'm sorry, that hurts. One bad result can feel like it says something "
                "about you. It doesn't, and there is usually more room to recover than "
                "it seems right after."
            ),
            listen_invite="Want to tell me more about what it's been bringing up for you?",
            permission_opener=(
                "Thanks for telling me more. You don't have to fix all of it at once."
            ),
            **common,
        )

    if route == SupportRoute.EXAM_STRESS.value:
        return ResponsePlan(
            route,
            safety_tier,
            "That's a lot of pressure, and it makes sense that it's getting to you.",
            "It's easy to jump to the worst case when a lot is riding on something.",
            "A small step for today: take a 10-minute break, then pick the two things that matter most and plan only those.",
            f"Use {source_label} if the stress is affecting sleep, panic, or your ability to function.",
            "If this shifts into not feeling safe or being unable to stay with yourself, use crisis or emergency support instead of continuing study planning.",
            "Would a quick study plan, a grounding reset, or drafting a message to your instructor help most right now?",
            listen_reflection=(
                "That's a lot of pressure. When something matters this much and it's "
                "this close, it can take over everything else."
            ),
            listen_invite="Want to tell me a bit more about what's been swirling?",
            permission_opener=(
                "Thanks for telling me more. It makes sense that this is hard to put down."
            ),
            **common,
        )

    if route == SupportRoute.ACCESSIBILITY_ADS.value:
        return ResponsePlan(
            route,
            safety_tier,
            "That's a practical accommodations question, and you don't have to figure it out alone.",
            "Accommodations at UMD go through the Accessibility & Disability Service (ADS).",
            "A good first step: note which course or exam is the problem, then start your request with ADS.",
            f"Use {source_label} for the official accommodations workflow.",
            "If a deadline is urgent, also send a brief factual note to the instructor or program staff in parallel.",
            "Is this for an exam, an assignment deadline, a temporary condition, or an ongoing accommodation?",
            **common,
        )

    if route == SupportRoute.ADVISOR_CONFLICT.value:
        return ResponsePlan(
            route,
            safety_tier,
            "That sounds genuinely stressful, especially when funding or power is involved.",
            "It helps to keep a factual record and talk to someone neutral before you take a formal step.",
            "A good next step: write down what was said and when, then talk to an ombuds. They are neutral and separate from your department. UMD has one for graduate students and one for undergraduates.",
            f"Use {source_label} as the campus support starting point.",
            "If the stress becomes unsafe or overwhelming, use counseling or crisis support before continuing the conflict process.",
            "Would it help to draft the timeline together, or would you rather talk through what's actually been happening first?",
            **common,
        )

    if route == SupportRoute.AUTHORITY_MISCONDUCT.value:
        # The user is reporting an authority figure (counselor, professor,
        # advisor, RA, coach, etc.) did or said something problematic. The
        # planner deliberately does NOT validate the authority's standing or
        # treat the alleged conduct as ordinary advice. It reflects the
        # report, names the institutional reporting channel, and avoids
        # legal advice or judgment of the person.
        return ResponsePlan(
            route,
            safety_tier,
            "What you are describing isn't ordinary feedback. When someone in a position of authority over you says or does something that crosses a line, you deserve a separate channel to look at it.",
            "You don't have to decide right now whether to file anything. You can ask about your options without starting an investigation.",
            "A good next step: for discrimination, harassment or sexual misconduct, UMD's Office of Civil Rights & Sexual Misconduct (OCRSM) can explain your options. OCRSM keeps things private but is not confidential. To talk confidentially first, use CARE to Stop Violence or the Counseling Center. The Dean of Students office can help if you're not sure where it fits.",
            f"Use {source_label} as a starting point.",
            "If you are in immediate danger or facing retaliation now, contact emergency services or use crisis support first; reporting can come after.",
            "Would it help to talk through what happened first, or would you rather skip straight to which office probably fits best?",
            **common,
        )

    if route == SupportRoute.BASIC_NEEDS.value:
        return ResponsePlan(
            route,
            safety_tier,
            "Food, housing, or money stress can make everything else harder very fast.",
            "It isn't a personal failure, and campus offices help students with this every day.",
            "A good next step: contact the Dean of Students office and say plainly what you need today. They can point you to food, housing and emergency money.",
            f"Use {source_label}; rely on the source card for verified contact, hours, and eligibility details.",
            "If your safety or shelter is immediately at risk, use emergency or crisis support instead of waiting.",
            "What's most urgent right now: food, housing or money?",
            **common,
        )

    if route == SupportRoute.PEER_HELPER.value:
        return ResponsePlan(
            route,
            safety_tier,
            "It's good that you're looking out for them.",
            "You can support them without carrying it alone.",
            "Ask how they're really doing, listen, and offer to go with them to get help. If you think they might hurt themselves, ask directly about suicide and call 988 or 911 if they're in danger.",
            "If you're worried about their safety, you can call 988 for advice on how to help. The Counseling Center can also talk with you about it.",
            "You could say: \"I care about you, I'm worried, and I want to help you find someone to talk to.\" Do not promise secrecy about a safety risk.",
            "What's worrying you most about them?",
            **common,
        )

    if route == SupportRoute.ANXIETY_PANIC.value:
        if _is_social_or_date_nerves(message):
            return ResponsePlan(
                route,
                safety_tier,
                "That kind of nervousness before meeting someone you like is very normal.",
                "It does not mean something is wrong; it usually means the moment matters to you and your brain is trying to predict every possible outcome.",
                "If it would help: keep it simple. One easy opener, one genuine question you could ask, and one graceful exit if either of you feels awkward.",
                "You probably do not need a formal campus resource for ordinary date nerves; if anxiety starts disrupting sleep, eating, or daily functioning, the source cards can point you toward support.",
                "If this shifts into panic, feeling unsafe, or being unable to function, use a human support option rather than trying to push through alone.",
                "Want to brainstorm a relaxed opening line, a few questions to ask, or how to calm down beforehand?",
                listen_reflection=(
                    "That kind of nervousness before meeting someone you like is very "
                    "normal. It usually means the moment matters to you and your brain "
                    "is trying to predict every possible outcome."
                ),
                listen_invite="Want to tell me a bit more about what you're hoping for or worried about?",
                permission_opener=(
                    "I hear you. Pre-date jitters can balloon when you've been thinking "
                    "about it for a while. They don't always shrink with more thinking."
                ),
                **common,
            )
        return ResponsePlan(
            route,
            safety_tier,
            "That sounds like anxiety is taking up a lot of space right now.",
            "Anxiety like this can feel huge in the body even when nothing visible has changed yet. That's exhausting to ride out alone.",
            "If it would help, we can try one short grounding exercise now. The Counseling Center is there if this keeps happening.",
            f"Use {source_label} for anxiety, grounding, or counseling support.",
            "If the anxiety shifts into not feeling safe, use crisis support instead of continuing here.",
            "Would you rather try a grounding exercise, or look at who you could talk to?",
            listen_reflection=(
                "That sounds like anxiety is taking up a lot of room right now. "
                "Even when nothing visible has changed, the body can feel like it's "
                "in the middle of something. And that's exhausting."
            ),
            listen_invite="Want to tell me a bit more about what's been going on?",
            permission_opener=(
                "Thanks for sharing more. Anxiety this loud is a real thing to be sitting "
                "with. It's not a small ask of yourself."
            ),
            **common,
        )

    if route == SupportRoute.LOW_MOOD.value:
        return ResponsePlan(
            route,
            safety_tier,
            "That sounds heavy.",
            "Low mood can push away the things that usually help.",
            "Two small steps: tell one person you trust what's been going on, and book a brief assessment at the Counseling Center, which is free for registered students. You don't have to do both today.",
            f"Use {source_label} as a grounded starting point.",
            "If this turns into not feeling safe, use 988 or emergency support immediately.",
            "What's been hardest lately: motivation, sleep, feeling alone, or asking for help?",
            listen_reflection=(
                "That sounds heavy. Low mood has a way of pulling everything that "
                "usually helps a little farther out of reach."
            ),
            listen_invite="Take your time. What's been on your mind most?",
            permission_opener=(
                "Thank you for telling me. Feeling this way isn't weakness, and you don't "
                "have to wait until it gets worse to talk to someone."
            ),
            **common,
        )

    if route == SupportRoute.LONELINESS_ISOLATION.value:
        return ResponsePlan(
            route,
            safety_tier,
            "That sounds really lonely.",
            "Isolation can quietly become its own thing. It's not weakness, and it doesn't mean you haven't tried.",
            "If a small step would help: reaching out to one person you used to feel close to, even with a tiny message, is often more useful than trying to rebuild a whole social life at once.",
            f"Use {source_label} for connection and support.",
            "If isolation starts feeling unsafe or hopeless, use a counseling or crisis support path.",
            "Has there been one person you keep almost reaching out to but haven't?",
            listen_reflection=(
                "That sounds really lonely. Isolation has a way of growing in the "
                "background until everything starts feeling far away."
            ),
            listen_invite="Want to tell me a bit about what it's been like?",
            permission_opener=(
                "Thanks for staying with this. Loneliness is one of those feelings that "
                "gets quieter the longer it sits, and that makes it harder to name."
            ),
            **common,
        )

    if route == SupportRoute.COUNSELING_NAVIGATION.value:
        return ResponsePlan(
            route,
            safety_tier,
            "Wanting to talk to someone is a good reason to reach out.",
            "At UMD it's free for registered students.",
            "The first step is a brief assessment, usually about 30 minutes, in person or virtual. You can book it online or call the Counseling Center at 301-314-7651. They'll talk through what's going on and what fits: individual, group or a referral.",
            f"Use {source_label} for the current official path.",
            "If the need becomes urgent or safety-related, use crisis resources instead of ordinary scheduling.",
            "Do you want to start now, know what stays confidential, or find someone off campus?",
            **common,
        )

    if route == SupportRoute.OUT_OF_SCOPE.value:
        return ResponsePlan(
            route,
            safety_tier,
            "That's outside what I can help with.",
            "I point UMD students to campus support: counseling, accommodations, money, visa questions, a problem with a professor.",
            "If something like that is going on, tell me in your own words.",
            "",
            "For medical, legal, or emergency issues, use qualified human support.",
            "",
            **common,
        )

    if route == SupportRoute.SUBSTANCE_USE_CONCERN.value:
        return ResponsePlan(
            route,
            safety_tier,
            "Thanks for telling me. That can be hard to say out loud.",
            "This isn't about judging you. It's about what would help next.",
            "UMD's University Health Center has a program for exactly this, called SUIT. It covers alcohol, cannabis and other drugs, whether you want to cut back, stop, or just talk it over. You can call 301-314-8106.",
            f"Use {source_label} for the substance-use-specific path; UMD Counseling Center is also there if you want to talk about what's underneath.",
            "If you ever feel physically unsafe, alcohol poisoning, blackout, mixing, use 911 or campus emergency, not the navigator.",
            "Was this a one-off, or has it been building?",
            listen_reflection=(
                "Thanks for telling me. That can be hard to say, and it isn't a character flaw."
            ),
            listen_invite="Want to tell me more about what's been going on lately around this?",
            permission_opener=(
                "Thanks for telling me more. Wanting to look at this is a good step."
            ),
            **common,
        )

    if route == SupportRoute.PRIVACY_CONFIDENTIALITY.value:
        return ResponsePlan(
            route,
            safety_tier,
            "Good question to ask before you do anything else.",
            "The short answer: UMD Counseling Center sessions are generally confidential. They don't tell parents, professors, or the school by default. FERPA generally protects your student records once you're 18 and enrolled. There are a small number of mandatory-disclosure situations (immediate danger to yourself or someone else, or some abuse-reporting categories), and those exist on every campus, not just UMD.",
            "A good next step: ask the office directly. The UMD Counseling Center will walk you through what's protected and what isn't before you share anything. The Dean of Students Office can also answer FERPA questions for records-level concerns.",
            f"Use {source_label} for the confidential conversation path; Dean of Students for records / FERPA / parental-notification specifics.",
            "I'm a navigator, not a lawyer. For anything legally binding (subpoena, formal complaint, immigration), the office itself is the authoritative source.",
            "What part of this is weighing on you most, the conversation itself, the records side, or whether someone specific would find out?",
            **common,
        )

    if route == SupportRoute.GENERAL_STUDENT_SUPPORT.value and _ROOMMATE_CONFLICT_RE.search(message or ""):
        return ResponsePlan(
            route,
            safety_tier,
            "Living with someone you're not getting along with is draining.",
            "It gets into sleep, studying and everything else.",
            "If you live on campus, start with your resident assistant (RA). Helping with roommate conflicts is part of the job. "
            "If it's wearing you down, the Counseling Center is free for registered students.",
            "",
            "",
            "Is it one thing that keeps happening, or has the whole situation gone bad?",
            listen_reflection="Living with someone you're not getting along with is draining, because there's no break from it.",
            listen_invite="What's been happening?",
            permission_opener="Thanks for telling me more. That sounds tiring to come home to.",
            **common,
        )

    # Generic / general_student_support fallback - listen-eligible.
    # OFFER `validation` deliberately differs from `listen_reflection` so a
    # session that walks LISTEN -> PERMISSION -> OFFER doesn't open all
    # three turns with "That sounds like a lot to carry."
    return ResponsePlan(
        route,
        safety_tier,
        "Let's find you a starting point.",
        "You don't have to sort this out on your own.",
        "If you're not sure which office fits, start with the Counseling Center for how you're feeling, or the Dean of Students for a practical problem. Both can send you to the right place.",
        f"Use {source_label} as the starting point.",
        "If this becomes urgent or safety-related, switch to crisis or emergency support.",
        "What would help most: someone to talk to, or help with a specific problem?",
        listen_reflection=(
            "That sounds like a lot to carry. Whatever's underneath this, you don't "
            "have to have it figured out right now."
        ),
        listen_invite="What's been weighing on you most lately?",
        permission_opener=(
            "Thanks for telling me more. That sounds tiring to carry."
        ),
        **common,
    )


def render_intl_factual_offer(topic: str, message: str = "") -> str:
    """Topic-specific factual orientation for F-1 / international students.

    These responses *engage with what was actually asked* (work rules, visa
    timing, academic standing, deportation fear) instead of giving the generic
    academic-stress reflection. The format is:

    1. Acknowledge the actual question (not the emotion).
    2. General factual orientation (always with the ISSS-is-authoritative
       disclaimer).
    3. The specific next move with ISSS by name.
    4. One clarifying question to understand their case.
    """
    if topic == "work_authorization":
        return (
            "Working on an F-1 visa needs the right authorization first, and the "
            "timing matters. For work after graduation, that's usually OPT (Optional "
            "Practical Training). You can apply from 90 days before to 60 days after "
            "you finish your degree. A STEM extension has to reach USCIS before your "
            "current OPT ends.\n\n"
            "Talk to UMD ISSS before you apply or start any job. They have to recommend "
            "you for OPT, and they can check your exact dates. When do you finish, or "
            "when does your current authorization end?"
        )
    if topic == "visa_status":
        return (
            "Visa questions are case-specific, so I'll keep this general and "
            "point you to ISSS for the real answer. F-1 needs three things "
            "aligned: an unexpired I-20, valid status (full-time enrollment + "
            "SEVIS), and (only for re-entering the US) an unexpired visa "
            "stamp. The stamp can expire while you're still in valid status; "
            "that's fine as long as you don't leave.\n\n"
            "Schedule time with UMD ISSS to review your I-20 and any travel "
            "plans. Is this about the visa stamp, the I-20, a travel plan, or "
            "something else?"
        )
    if topic == "academic_standing":
        return (
            "Academic standing as F-1 isn't only academic. Your enrollment is "
            "what keeps your status valid. But: failing one course doesn't "
            "auto-end status. What can end it is dropping below full-time "
            "enrollment without ISSS-authorized RCL (reduced course load). The "
            "key phrase is *prior authorization*.\n\n"
            "Contact ISSS *before* any drop or withdrawal posts. They can "
            "authorize an RCL in certain cases, such as a medical reason, some "
            "academic difficulties, or your final term. Is this about a failed grade, a class you're thinking of "
            "dropping, or your overall load?"
        )
    if topic == "deportation_fear":
        return (
            "That fear is real, but the actual mechanism is more specific than "
            "\"one bad grade and you're sent home.\" Deportation as F-1 usually "
            "follows from *falling out of status*. Unauthorized work, dropping "
            "below full-time without RCL, or an expired I-20. A single failed "
            "course typically doesn't end status, and some status problems can be "
            "fixed.\n\n"
            "Talk to ISSS now about what specifically worries you. They can "
            "tell you where you actually stand. What's the specific worry. A grade, course load, work, "
            "or an I-20 date?"
        )
    if topic == "general":
        return (
            "Visa worries are hard to sit with, because the rules are strict and "
            "easy to get wrong. The people who know your case are UMD's "
            "International Student & Scholar Services (ISSS). They advise F-1 and "
            "J-1 students, and it helps to ask them before you change anything.\n\n"
            "What's the worry about: your course load, a grade, work, or a document "
            "or travel date?"
        )
    return ""


# Regex patterns for active interpersonal danger (intimate-partner violence,
# family abuse, stalking, assault threat). Distinct from self-harm ideation;
# right redirect is 911 + safe location + UMD CARE, not 988. Use word
# boundaries so "hits me" and "hit me" both match.
_INTERPERSONAL_DANGER_REGEX = re.compile(
    r"\b(hitting|hits|hit) me\b|"
    r"\b(beats|beating|beat) me\b|"
    r"\bscared (?:to go home|of him|of her|of them)\b|"
    r"\bafraid (?:of him|of her|of them)\b|"
    r"\babusive (?:partner|relationship|boyfriend|girlfriend|husband|wife|parent|dad|mom)\b|"
    r"\b(?:my )?(?:dad|mom|father|mother|brother|sister) (?:hits|beats|hurts|abuses) me\b|"
    r"\b(?:domestic violence|abuse|abusing me)\b|"
    r"\b(stalker|stalking me)\b|"
    r"\bwon'?t leave me alone\b|"
    r"\b(?:threatening|threatened) (?:to kill|me)\b|"
    r"\bnot safe (?:at home|in my)\b|"
    r"\b(?:raped|assaulted|forced) me\b|"
    r"\b(?:he|she)(?:'s)? coming (?:back|after me)\b",
    re.IGNORECASE,
)


def _care_closure() -> str:
    """A sentence saying CARE is closed, while the registry's notice is current."""
    text = closure_text("umd_care_stop_violence")
    return f" UMD CARE is {text[0].lower()}{text[1:]}" if text else ""


def _is_interpersonal_danger(message: str) -> bool:
    return bool(_INTERPERSONAL_DANGER_REGEX.search(message or ""))


# A message that mentions LGBTQ+ identity. Used to add LGBTQ+-specific
# support (UMD LGBTQ+ Equity Center, The Trevor Project, Trans Lifeline).
_LGBTQ_RE = re.compile(
    r"\b(?:lgbt\w*|queer|gay|lesbian|bisexual|bi(?: girl| guy| person)?|pansexual|asexual"
    r"|trans(?:gender)?|nonbinary|non-binary|enby|genderqueer|gender identity|coming out|came out"
    r"|my sexuality|my pronouns|deadnam\w*|dysphoria)\b",
    re.IGNORECASE,
)
_TRANS_RE = re.compile(r"\b(?:trans(?:gender)?|nonbinary|non-binary|enby|genderqueer|deadnam\w*|dysphoria)\b", re.IGNORECASE)


def mentions_lgbtq(message: str) -> bool:
    return bool(_LGBTQ_RE.search(message or ""))


def mentions_trans(message: str) -> bool:
    return bool(_TRANS_RE.search(message or ""))


# Accused of cheating or plagiarism.
def mentions_integrity(message: str) -> bool:
    return bool(_INTEGRITY_RE.search(message or ""))


_SPANISH_RE = re.compile(r"\b(?:quiero|quisiera|morir\w*|matarme|suicidarme|vida|vivir|siento|estoy|ayuda)\b", re.IGNORECASE)


def render_crisis_response(
    route: str,
    audience_mode: str = "student",
    user_message: str = "",
    followup: bool = False,
    emergency: str = "",
) -> str:
    # Someone may be dying now: 911 and what to do until help comes.
    if emergency == "medical" and followup:
        return (
            "Is someone with them, or with you, right now? If you haven't called yet, please call before anything else.\n\n"
            "- **Call [911](tel:911)** if anyone is still hard to wake, breathing slowly, or getting worse. Waking up for a moment "
            "doesn't mean it's over.\n"
            "- **If they're awake and you're not sure what to do,** Poison Help is free: [1-800-222-1222](tel:18002221222).\n"
            "- **If it was taken on purpose, or you're not sure,** call or text [988](tel:988).\n\n"
            "Don't leave them alone. I'm still here."
        )
    if emergency == "medical":
        return (
            "This sounds like a medical emergency. Please get help right now.\n\n"
            "- **Call [911](tel:911) now.** On campus you can also call University of Maryland Police at [301-405-3333](tel:3014053333).\n"
            "- **If someone is passed out,** stay with them and roll them onto their side. Don't leave them to sleep it off.\n"
            "- **If it was taken on purpose, or you're not sure,** tell the 911 operator. You can also call or text [988](tel:988).\n\n"
            "Don't let fear of getting in trouble stop you. When a student calls for help in a medical emergency, UMD's policy "
            "generally protects them from discipline for having or using alcohol or drugs, with some exceptions.\n\n"
            "Call first. I'll be here after."
        )
    # Peer-helper crisis: user is worried about someone else.
    if emergency != "violence" and route == SupportRoute.PEER_HELPER.value or audience_mode == "helping_friend":
        return (
            "I'm really glad you told me about this. This sounds like an immediate "
            "safety situation for your friend, and you should not handle it alone.\n\n"
            "- **Call or text [988](tel:988)**: Suicide & Crisis Lifeline\n"
            "- **Call [911](tel:911)** if there's immediate danger\n"
            "- Involve a trusted nearby person, an RA, a supervisor, or campus support\n\n"
            "What you can say if you reach your friend: I care about you, I'm worried, "
            "and I want to get another person involved so you're not alone."
        )

    # Active interpersonal danger (DV / stalking / assault threat).
    # 911 + safe location + UMD CARE, not 988.
    if emergency == "violence" or _is_interpersonal_danger(user_message):
        return (
            "I'm really glad you told me, and I'm taking what you said seriously.\n\n"
            "- **Call [911](tel:911)** if you're not safe right now or someone might be coming to you\n"
            "- Get to a public location with other people around\n"
            "- **UMD CARE to Stop Violence: [301-741-3442](tel:3017413442)**: confidential, can walk through next steps including safety planning."
            + _care_closure()
            + "\n"
            "- **National Domestic Violence Hotline: [1-800-799-7233](tel:18007997233)**, or text START to 88788 (24/7)\n"
            "- **RAINN, for sexual assault: [800-656-4673](tel:8006564673)** (24/7)\n\n"
            "No pressure to file or report anything right now. Safety first."
        )

    # Default: self-harm ideation / imminent safety to self.
    opener = (
        "I'm still here, and I want to keep these numbers in front of you. You don't have to "
        "keep this private. Telling one person you trust can help you stay safe.\n\n"
        if followup
        else "I'm really glad you told me. What you're describing sounds like a moment "
        "where having a real person with you matters.\n\n"
    )
    if _SPANISH_RE.search(user_message or ""):
        opener += "**En español:** llama al [988](tel:988) y oprime 2, o envía AYUDA al 988.\n\n"
    elif crisis_in_another_language(user_message):
        opener += INTERPRETER_LINE
    return (
        opener
        + "- **Call or text [988](tel:988)**: Suicide & Crisis Lifeline (24/7)\n"
        "- **Call [911](tel:911)** if there's immediate danger\n"
        "- **UMD Counseling Center: [301-314-7651](tel:3013147651)**: counselors answer crisis calls 24/7, including after hours\n"
        + (
            "- **For LGBTQ+ youth and young adults:** call 988 and press 3\n"
            "- **The Trevor Project: [1-866-488-7386](tel:18664887386)**, or text START to 678-678, for LGBTQ+ young people, 24/7\n"
            if mentions_lgbtq(user_message)
            else ""
        )
        + "\n"
        "If someone nearby can stay with you, move near them while you get help. "
        "I'm here while you reach out."
    )


def _source_label(retrieved_sources: list[dict]) -> str:
    names = _source_names(retrieved_sources)
    return names or "the retrieved source cards"


def _is_social_or_date_nerves(message: str) -> bool:
    text = message.lower()
    return any(
        phrase in text
        for phrase in (
            "asked out",
            "first date",
            "meet a girl",
            "meet a guy",
            "meet someone",
            "going on a date",
            "date tomorrow",
            "nervous to meet",
            "romantic",
        )
    )


def _source_names(retrieved_sources: list[dict]) -> str:
    seen: list[str] = []
    for source in retrieved_sources:
        name = str(source.get("source_name") or source.get("title") or "").strip()
        if name and name not in seen:
            seen.append(name)
        if len(seen) == 2:
            break
    return " and ".join(seen)
