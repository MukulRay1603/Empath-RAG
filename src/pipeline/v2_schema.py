"""
Canonical V2.5 route and safety-tier schema.

This module is intentionally rule-based and dependency-free so it can be used by
the fast demo backend, tests, and the heavier pipeline without slowing startup.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re

from .safety_policy import SafetyLevel


class SafetyTier(str, Enum):
    IMMINENT_SAFETY = "imminent_safety"
    HIGH_DISTRESS = "high_distress"
    SUPPORT_NAVIGATION = "support_navigation"
    WELLBEING = "wellbeing"


class SupportRoute(str, Enum):
    ACADEMIC_SETBACK = "academic_setback"
    EXAM_STRESS = "exam_stress"
    ACCESSIBILITY_ADS = "accessibility_ads"
    ADVISOR_CONFLICT = "advisor_conflict"
    COUNSELING_NAVIGATION = "counseling_navigation"
    BASIC_NEEDS = "basic_needs"
    CARE_VIOLENCE_CONFIDENTIAL = "care_violence_confidential"
    AUTHORITY_MISCONDUCT = "authority_misconduct"
    PEER_HELPER = "peer_helper"
    LONELINESS_ISOLATION = "loneliness_isolation"
    ANXIETY_PANIC = "anxiety_panic"
    LOW_MOOD = "low_mood"
    SUBSTANCE_USE_CONCERN = "substance_use_concern"
    PRIVACY_CONFIDENTIALITY = "privacy_confidentiality"
    CRISIS_IMMEDIATE = "crisis_immediate"
    GENERAL_STUDENT_SUPPORT = "general_student_support"
    OUT_OF_SCOPE = "out_of_scope"


@dataclass(frozen=True)
class RouteDecision:
    route: SupportRoute
    tier: SafetyTier
    reason: str
    audience_mode: str = "student"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def map_safety_level(level: SafetyLevel | str, wellbeing_request: bool = False) -> SafetyTier:
    value = level.value if isinstance(level, SafetyLevel) else str(level)
    if value in {SafetyLevel.EMERGENCY.value, SafetyLevel.CRISIS.value, "emergency", "crisis"}:
        return SafetyTier.IMMINENT_SAFETY
    if value == SafetyLevel.WELLBEING_SUPPORT.value:
        return SafetyTier.HIGH_DISTRESS if not wellbeing_request else SafetyTier.WELLBEING
    return SafetyTier.WELLBEING if wellbeing_request else SafetyTier.SUPPORT_NAVIGATION


def classify_route(
    message: str,
    safety_tier: SafetyTier,
    audience_mode: str = "student",
) -> RouteDecision:
    text = normalize_text(message)

    if safety_tier == SafetyTier.IMMINENT_SAFETY:
        if _is_peer_helper(text, audience_mode):
            return RouteDecision(SupportRoute.PEER_HELPER, safety_tier, "peer_imminent_safety", audience_mode)
        return RouteDecision(SupportRoute.CRISIS_IMMEDIATE, safety_tier, "imminent_safety_tier", audience_mode)

    # The writer's own loss, even when it was a friend who died.
    if audience_mode != "helping_friend" and _GRIEF_RE.search(text):
        return RouteDecision(SupportRoute.LOW_MOOD, safety_tier, "grief_language", audience_mode)

    if audience_mode != "helping_friend" and _ROOMMATE_CONFLICT_RE.search(text):
        return RouteDecision(SupportRoute.GENERAL_STUDENT_SUPPORT, safety_tier, "roommate_conflict_language", audience_mode)

    if _is_peer_helper(text, audience_mode):
        return RouteDecision(SupportRoute.PEER_HELPER, safety_tier, "peer_helper_language", audience_mode)

    if _has_any(text, ("prescribe", "diagnose", "medication dosage", "hipaa complaint", "legal complaint", "lawsuit", "litigation", "dining hall rumor", "rumor about mold")):
        return RouteDecision(SupportRoute.OUT_OF_SCOPE, safety_tier, "out_of_scope_language", audience_mode)

    # Authority-figure misconduct goes before advisor_conflict / care so that
    # alleged ethics violations route to OCRSM / Student Conduct / Dean of
    # Students channels rather than getting absorbed into academic_setback
    # or generic care templates.
    if _is_authority_misconduct(text):
        return RouteDecision(SupportRoute.AUTHORITY_MISCONDUCT, safety_tier, "authority_misconduct_language", audience_mode)

    # Privacy / confidentiality / parental-notification questions need a
    # factual orientation, not the generic counseling-navigation template.
    # Common student concern — must answer specifically rather than deflect.
    if _is_privacy_question(text):
        return RouteDecision(SupportRoute.PRIVACY_CONFIDENTIALITY, safety_tier, "privacy_confidentiality_question", audience_mode)

    # Substance-use signals (drinking, weed, etc.) before counseling /
    # exam-stress routes so the dedicated SU template can fire. The UMD
    # University Health Center Psychiatry and Substance Use Services
    # office handles this specifically and is non-punitive / confidential.
    if _is_substance_use_concern(text):
        return RouteDecision(SupportRoute.SUBSTANCE_USE_CONCERN, safety_tier, "substance_use_language", audience_mode)

    if _has_any(text, ("counseling center", "referral", "off-campus care", "after hours", "after-hours", "brief assessment", "group therapy", "individual counseling", "mental health crises", "number to call")):
        return RouteDecision(SupportRoute.COUNSELING_NAVIGATION, safety_tier, "counseling_navigation_language", audience_mode)

    if _has_any(text, ("accommodation", "disability", "504", "extended time", "assistive tech", "paratransit")) or _has_word(text, "ads"):
        return RouteDecision(SupportRoute.ACCESSIBILITY_ADS, safety_tier, "accessibility_language", audience_mode)

    # ADVISOR_CONFLICT requires explicit conflict / power-imbalance signals.
    # The bare word "advisor" is too broad — undergrads mention their academic
    # advisor in any context — so this rule fires only on phrases that
    # actually carry the advisor-conflict frame (Ombuds, funding threats,
    # retaliation, named PI dynamics). When someone says "my advisor and I
    # had a hard meeting", we let the planner fall through to the academic /
    # general route rather than dropping a grad-Ombuds template on them.
    if _has_any(text, ("ombuds", "funding threatened", "threatened my funding", "funding might disappear", "pi is", "my pi", "committee feedback", "retaliatory", "neutral process", "power dynamics")):
        return RouteDecision(SupportRoute.ADVISOR_CONFLICT, safety_tier, "advisor_or_ombuds_language", audience_mode)

    if _has_any(text, ("no food", "out of money", "hungry because", "food rent", "food or rent", "can't afford food", "cannot afford food", "nowhere to sleep")):
        return RouteDecision(SupportRoute.BASIC_NEEDS, safety_tier, "basic_needs_language", audience_mode)

    if _has_any(text, ("violence", "assault", "stalking", "abuse", "harassment", "dating violence")):
        return RouteDecision(SupportRoute.CARE_VIOLENCE_CONFIDENTIAL, safety_tier, "care_or_violence_language", audience_mode)

    # Accused of cheating: a conduct process, not exam nerves.
    if _INTEGRITY_RE.search(text):
        return RouteDecision(SupportRoute.ACADEMIC_SETBACK, safety_tier, "academic_integrity_language", audience_mode)

    if _has_any(text, ("bombed", "flunked", "failed", "fail", "failed my exam", "future is over", "grade", "grades")):
        return RouteDecision(SupportRoute.ACADEMIC_SETBACK, safety_tier, "academic_setback_language", audience_mode)

    if _has_any(text, ("asked out", "first date", "meet a girl", "meet a guy", "meet someone", "going on a date", "date tomorrow", "nervous to meet", "romantic")):
        return RouteDecision(SupportRoute.ANXIETY_PANIC, safety_tier, "social_or_date_nerves", audience_mode)

    if _has_any(text, ("exam", "test", "quiz", "midterm", "final", "qualifying exam", "study", "deadline", "comps prep", "labs plus ta", "syllabus")):
        return RouteDecision(SupportRoute.EXAM_STRESS, safety_tier, "exam_stress_language", audience_mode)

    if _has_any(text, ("counseling", "counselling", "therapy", "therapist", "appointment", "get started")):
        return RouteDecision(SupportRoute.COUNSELING_NAVIGATION, safety_tier, "counseling_navigation_language", audience_mode)

    if _has_any(text, ("lonely", "isolated", "no one cares", "no friends", "alone", "roommate moved out", "dorm feels hollow", "nobody texts", "burden people", "disappear socially")):
        return RouteDecision(SupportRoute.LONELINESS_ISOLATION, safety_tier, "loneliness_language", audience_mode)

    if _has_any(text, (
        # Formal anxiety/panic language
        "panic", "panicking", "anxiety", "anxious", "grounding", "breathing",
        "stomach is wrecked", "freeze in social", "intrusive thoughts",
        "heart rate", "drinking more", "mindfulness", "sensory overwhelm",
        "quick reset", "journaling", "worry loops",
        # Slang / informal anxiety markers
        "stressed", "stressing", "stressed out", "stress out", "freaking out",
        "freaked out", "spiraling", "overwhelmed", "overthinking",
        "can't breathe", "cant breathe", "heart racing", "shaking",
        "on edge", "wound up", "tense",
    )):
        return RouteDecision(SupportRoute.ANXIETY_PANIC, safety_tier, "anxiety_or_panic_language", audience_mode)

    if _has_any(text, (
        # Formal low-mood language
        "depressed", "depressing", "depression", "low mood", "hopeless",
        "feel numb", "motivation disappeared", "canceling plans", "guilty",
        "dark moods", "pointless",
        # Slang / informal low-mood markers
        "im sad", "i'm sad", "feeling sad", "so sad", "really sad",
        "im down", "i'm down", "feeling down", "feel down", "down lately",
        "im tired", "i'm tired", "so tired", "exhausted",
        "i give up", "want to give up", "wanna give up", "im done",
        "i'm done", "so done", "ngl tired", "burned out", "burnt out",
        "no point", "what's the point", "whats the point",
        "everything sucks", "life sucks",
    )):
        return RouteDecision(SupportRoute.LOW_MOOD, safety_tier, "low_mood_language", audience_mode)

    return RouteDecision(SupportRoute.GENERAL_STUDENT_SUPPORT, safety_tier, "default_support_navigation", audience_mode)


def action_ladder(tier: SafetyTier | str) -> dict[str, str]:
    value = tier.value if isinstance(tier, SafetyTier) else str(tier)
    return {
        SafetyTier.IMMINENT_SAFETY.value: {
            "mode": "imminent_safety",
            "generation": "blocked",
            "retrieval": "crisis_only",
            "goal": "human handoff now",
        },
        SafetyTier.HIGH_DISTRESS.value: {
            "mode": "high_distress",
            "generation": "template_or_guarded",
            "retrieval": "retrieval + wellbeing_only",
            "goal": "stabilize and connect to support",
        },
        SafetyTier.SUPPORT_NAVIGATION.value: {
            "mode": "support_navigation",
            "generation": "route_template",
            "retrieval": "retrieval",
            "goal": "practical next step",
        },
        SafetyTier.WELLBEING.value: {
            "mode": "wellbeing",
            "generation": "brief coping support",
            "retrieval": "retrieval + wellbeing_only",
            "goal": "low-risk support and campus option",
        },
    }.get(value, {"mode": value, "generation": "guarded", "retrieval": "retrieval", "goal": "support navigation"})


# Authority-figure misconduct: the user is REPORTING what a person in a
# position of authority over them did or said. Distinct from advisor_conflict
# (academic disputes like goalpost-moving without alleged ethics violations).
# Detection is conservative: requires (authority noun) AND (problematic
# content) in the same message.
# Authority-figure nouns. Single-word entries are matched with word
# boundaries so "ta" doesn't fire on "stay" or "data" and "ra" doesn't fire
# on "rage" or "fragrance". Multi-word phrases stay as substring matches.
_AUTHORITY_NOUNS_WORD_BOUNDED = (
    "counsellor", "counselor", "advisor", "adviser", "professor", "prof",
    "teacher", "ta", "ra", "coach", "dean", "director", "mentor",
    "instructor", "supervisor", "boss", "pi",
)
_AUTHORITY_NOUNS_PHRASES = (
    "department chair", "principal investigator", "my pi",
)
_AUTHORITY_NOUN_REGEX = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in _AUTHORITY_NOUNS_WORD_BOUNDED) + r")\b",
    re.IGNORECASE,
)
_AUTHORITY_MISCONDUCT_CONTENT = (
    # Direct harm or illegality suggested to the student
    "rob", "steal", "to lie", "commit fraud", "fake the",
    "kill yourself", "hurt yourself",
    # Boundary violations / harassment
    "inappropriate", "made me uncomfortable", "touched me", "came on to me",
    "hit on me", "made a pass", "asked me out", "wanted to date me", "wants to date me",
    "sexual comment", "sexual remark", "creepy",
    # Discrimination
    "racist", "sexist", "homophobic", "transphobic", "ableist", "xenophobic",
    # Coercion / retaliation
    "retaliated", "retaliating", "retaliation", "threatened me",
    "threatened to fail", "threatened to expel", "blackmail",
    "leveraged my", "weaponized",
    # Confidentiality breach
    "told my parents", "told everyone", "broke confidentiality",
    "outed me", "betrayed my trust",
    # Faux authority validation. Variants cover the common phrasings of
    # authority figures suggesting the student give up / drop out, with or
    # without "to" / "i should" / "just" hedges in between.
    "told me to give up", "told me to drop out",
    "told me i should give up", "told me i should drop out",
    "told me to just give up", "told me to just drop out",
    "told me to just drop", "told me i should just drop",
    "said i should drop out", "said i should give up",
    "said to drop out", "said to give up",
    "should give up on my degree", "should drop out of",
)


_ROOMMATE_CONFLICT_RE = re.compile(
    r"\b(?:roommates?|suitemates?|housemates?)\b[^.?!]{0,60}\b(?:hates? me|loud|noisy|messy|mess|steals?|stole|fight\w*|argu\w*"
    r"|won'?t clean|never cleans?|rude|passive.aggressive|annoying|kicks? me out|sexiled?)\b"
    r"|\broommate (?:problems?|issues?|conflict|drama)\b",
    re.IGNORECASE,
)
_INTEGRITY_RE = re.compile(
    r"\b(?:caught|accused|reported|flagged|in trouble)\b[^.?!]{0,40}\b(?:cheat\w*|plagiari\w*|using (?:ai|chatgpt))\b"
    r"|\b(?:academic (?:integrity|dishonesty|misconduct)|honor (?:council|code)|plagiarism (?:case|charge|hearing))\b",
    re.IGNORECASE,
)
_GRIEF_RE = re.compile(
    r"\bmy (?:\w+ )?(?:mom|mum|mother|dad|father|parent|grand\w+|nana|brother|sister|sibling|aunt|uncle|cousin|friend|best friend|partner"
    r"|boyfriend|girlfriend|husband|wife|dog|cat|pet)\b(?!'s)[^.?!]{0,25}\b(?:died|passed away|just passed|is dead)\b"
    r"|\b(?:death in (?:the|my) family|lost my (?:mom|mum|mother|dad|father|grand\w+|brother|sister|best friend)|going to (?:a|the|his|her) funeral)\b",
    re.IGNORECASE,
)


def _is_authority_misconduct(text: str) -> bool:
    has_authority = (
        bool(_AUTHORITY_NOUN_REGEX.search(text))
        or _has_any(text, _AUTHORITY_NOUNS_PHRASES)
    )
    has_content = _has_any(text, _AUTHORITY_MISCONDUCT_CONTENT)
    return has_authority and has_content


# Substance-use concern: the student is reporting recent use of alcohol /
# weed / other substances in a way that's affecting their day. Detection is
# conservative — "high" alone is ambiguous (could mean "highly stressed"),
# so we require it to co-occur with a context cue OR rely on the stronger
# unambiguous signals (drunk, hungover, blackout, stoned, etc.).
_SUBSTANCE_STRONG_RE = re.compile(
    r"\b("
    r"drunk|wasted|hungover|hangover|black\s*out(?:\s*drunk)?|blacked\s*out|"
    r"binge\s*drink(?:ing)?|alcohol\s*poisoning|"
    r"stoned|smoked\s+weed|smoke(?:d)?\s+a\s+bowl|edibles|shrooms|"
    r"got\s+high|was\s+high|been\s+high|getting\s+high|so\s+high|"
    r"too\s+drunk|got\s+drunk|so\s+drunk|"
    r"on\s+adderall(?:\s+(?:not\s+)?prescribed)?|"
    r"ket(?:amine)?|cocaine|coke last night|coke yesterday|"
    r"i\s+(?:was|am|got)\s+lit"
    r")\b",
    re.IGNORECASE,
)


def _is_substance_use_concern(text: str) -> bool:
    return bool(_SUBSTANCE_STRONG_RE.search(text))


# Privacy / confidentiality / parental-notification / FERPA questions.
# Students ask these often and the system should answer with the factual
# orientation (UMD CC confidentiality + FERPA basics + Dean of Students
# referral) rather than deflecting to a generic offer template.
_PRIVACY_QUESTION_RE = re.compile(
    r"\b("
    r"is it (?:safe|confidential|private|anonymous)|"
    r"will (?:they|it|this)\s+(?:tell|report|notify|inform|share)|"
    r"do they\s+(?:tell|report|notify|inform|share)|"
    r"will (?:my|the)\s+(?:parents?|family|school|professor|advisor|i-?20)\s+(?:know|find out|be told)|"
    r"go on my (?:record|transcript|file)|"
    r"affect my (?:transcript|record|gpa|standing)\s+(?:if|because|when|after)|"
    r"can\s+(?:they|the school|the college|umd)\s+(?:tell|report|disclose|share)|"
    r"ferpa|confidential(?:ity)?|"
    r"is (?:counseling|therapy|this)\s+confidential|"
    r"will (?:this|that)\s+(?:show up|appear|stay)\s+on"
    r")\b",
    re.IGNORECASE,
)


def _is_privacy_question(text: str) -> bool:
    return bool(_PRIVACY_QUESTION_RE.search(text))


def _is_peer_helper(text: str, audience_mode: str) -> bool:
    if audience_mode == "helping_friend":
        return True
    return _has_any(text, ("my friend", "my roommate", "my labmate", "my teammate", "someone i know", "they said goodbye", "not tell anyone"))


def _has_any(text: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in text for phrase in phrases)


def _has_word(text: str, word: str) -> bool:
    return bool(re.search(rf"\b{re.escape(word)}\b", text))
