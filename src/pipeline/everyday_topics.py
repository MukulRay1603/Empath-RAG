"""Fixed replies for common problems the 17 routes do not describe well.

The router picks the nearest route, so an eating disorder used to get the
money template and a breakup the violence one. Each topic here has its own
short reply and names the office to show first. They run only after every
safety check has passed the message.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class EverydayTopic:
    name: str
    route: str
    pattern: re.Pattern[str]
    reply: str
    services: tuple[str, ...] = ()
    # Topics that only acknowledge and listen show no office up front.
    listen: bool = False


def _topic(name: str, route: str, pattern: str, reply: str, services: tuple[str, ...] = (), listen: bool = False) -> EverydayTopic:
    return EverydayTopic(name, route, re.compile(pattern, re.IGNORECASE), reply, services, listen)


TOPICS: tuple[EverydayTopic, ...] = (
    _topic(
        "panic_now", "anxiety_panic",
        r"\b(?:having|in the middle of) an? (?:panic|anxiety) attack\b|\bpanic attack (?:right )?now\b",
        "That's frightening, and it will pass. Let's slow it down together.\n\n"
        "- Put both feet on the floor.\n"
        "- Breathe in for four counts and out for six. Do that five times.\n"
        "- Name five things you can see.\n\n"
        "If you have chest pain, your breathing isn't easing, or you're not sure this is panic, call [911](tel:911).\n\n"
        "How is it now?",
        ("umd_counseling_center", "umd_counseling_brief_assessment"),
    ),
    _topic(
        "eating", "counseling_navigation",
        r"\b(?:eating disorders?|anorexi\w*|bulimi\w*|binge[- ]?eat\w*|purging|mak(?:e|ing) myself (?:throw up|sick)|starving myself|(?:relationship|problems?) with food)\b",
        "I'm glad you said it. Eating problems are treatable, and you don't have to be sure what to call it before asking for help.\n\n"
        "The Counseling Center is free for registered students. The National Alliance for Eating Disorders also has a helpline run "
        "by licensed therapists: [866-662-1235](tel:8666621235), Monday to Friday, 9 a.m. to 7 p.m. Eastern.\n\n"
        "If you've fainted, have chest pain or feel very weak, call [911](tel:911) or go to an emergency room.\n\n"
        "Would you like to say more about what's been happening?",
        ("umd_counseling_center", "eating_disorders_alliance", "umd_health_center"),
    ),
    _topic(
        "pregnancy", "general_student_support",
        r"\b(?:i'?m|i am|i might be|i may be|i could be|i think i'?m|think i might be) pregnant\b|\bpregnancy (?:test|scare)\b|\bmissed my period\b",
        "That's a lot to hold, and it's okay to be scared. You don't have to decide anything today.\n\n"
        "A good first step is to talk to a clinician. You can call the University Health Center and ask what they can do for you. "
        "The Counseling Center is there too if you want to talk it through with someone.\n\n"
        "Is there anyone you trust who could be with you while you work this out?",
        ("umd_health_center", "umd_counseling_center"),
    ),
    _topic(
        "insurance", "general_student_support",
        r"\b(?:no|don'?t have|do not have|without|lost my|can'?t afford|need) (?:any |my )?(?:health |medical )?insurance\b|\buninsured\b",
        "You can still get help. The Counseling Center is free for registered students.\n\n"
        "For medical care, ask the University Health Center what a visit would cost you and what your insurance options are. "
        "Their website has an insurance and billing section.\n\n"
        "Is there something you need to see someone about now?",
        ("umd_health_center", "umd_counseling_center"),
    ),
    _topic(
        "withdrawal", "academic_setback",
        r"\b(?:withdraw(?:ing|al)?|leave of absence|time off|take a semester off|stop out)\b[^.?!]{0,40}\b(?:semester|school|university|umd|all (?:my )?classes|medical|term|year)\b"
        r"|\bmedical (?:withdrawal|leave)\b|\bdrop(?:ping)? out\b",
        "Stepping back can be the right call, and there's an office that handles it.\n\n"
        "Leaving all your classes goes through the Office of the University Registrar. Undergraduates can write to "
        "registrar-help@umd.edu or call 301-314-8240. Graduate students write to registrar-graduate@umd.edu. If the deadline has "
        "passed, ask about a retroactive withdrawal for medical or psychological reasons, which is granted in exceptional cases.\n\n"
        "Before you file anything, check what it does to your aid and housing. If you're on an F-1 or J-1 visa, talk to "
        "ISSS first.\n\n"
        "Is it health, school or something else that's pushing you to step back?",
        ("umd_registrar", "umd_financial_aid", "umd_counseling_center"),
    ),
    _topic(
        "financial_aid", "basic_needs",
        r"\b(?:financial aid|fafsa|pell grant|student loans?|my (?:aid|grant|scholarship))\b[^.?!]{0,50}\b(?:cut|lost|los(?:e|ing)|gone|denied|less|reduced|late|appeal|problem|issue|mess|held|hold|missing|enough|help)\b"
        r"|\b(?:cut|lost|los(?:e|ing)|denied|reduced|appeal) (?:my |our )?(?:financial aid|aid|scholarship|grant)\b",
        "Losing money you were counting on is stressful, and it's worth asking about quickly.\n\n"
        "Contact the Office of Student Financial Aid at [301-314-8377](tel:3013148377) or umdfinaid@umd.edu. Tell them what changed, "
        "and ask why, whether you can appeal, and by when.\n\n"
        "If you're short on food or rent in the meantime, the Dean of Students office can point you to emergency help.\n\n"
        "Is there a bill or deadline coming up soon?",
        ("umd_financial_aid", "umd_dean_students"),
    ),
    _topic(
        "career", "general_student_support",
        r"\b(?:find(?:ing)?|get(?:ting)?|land(?:ing)?|look(?:ing)? for|search(?:ing)? for|apply(?:ing)? (?:for|to)) (?:an? |any )?(?:\w+ )?(?:internships?|jobs?)\b"
        r"|\b(?:internship|job) (?:search|hunt|rejections?|applications?)\b|\brejected from (?:every|all)\b[^.?!]{0,20}\b(?:internships?|jobs?)\b",
        "Job searching while you're studying is tiring, and the rejections add up.\n\n"
        "The University Career Center helps with internships, resumes, cover letters and interviews. They're at "
        "[301-314-7225](tel:3013147225), in 3100 Hornbake Library.\n\n"
        "What's been hardest: finding openings, applying, or hearing back?",
        ("umd_career_center", "umd_counseling_center"),
    ),
    _topic(
        "records_privacy", "privacy_confidentiality",
        r"\b(?:parents?|mom|mum|dad|mother|father|family)\b[^.?!]{0,30}\b(?:see|access|look at|check|find out|get|know)\b[^.?!]{0,20}\b(?:my )?(?:grades?|gpa|transcripts?|records?)\b",
        "Generally, that's up to you. Under a federal law called FERPA, once you're in college your education records are yours, even "
        "if your parents pay. There are some exceptions, such as when you're their tax dependent, so ask the Registrar how UMD "
        "handles it.\n\n"
        "Do you want help thinking about what to tell them?",
        ("umd_registrar", "umd_counseling_center"),
    ),
    _topic(
        "breakup", "low_mood",
        r"\b(?:broke up|broken up|break(?:ing)? up|breakup|dumped me|got dumped|left me for)\b",
        "I'm sorry. A breakup can take over everything for a while, even when you still have classes to get to.\n\n"
        "You don't have to be over it on anyone's schedule. What's been the hardest part?\n\n"
        "If you'd like to talk to someone in person, just ask and I'll show you where to start.",
        ("umd_counseling_center", "umd_help_center_peer_support"), listen=True,
    ),
    _topic(
        "sleep", "general_student_support",
        r"\b(?:can'?t|cannot|not|haven'?t been|trouble|barely|hard to) (?:been )?(?:fall(?:ing)? a?sleep|sleep(?:ing)?|slept)\b|\binsomnia\b",
        "Not sleeping makes everything else harder.\n\n"
        "Is something keeping you up, like worry or deadlines, or does it happen even on quiet days?\n\n"
        "If it's been going on for a couple of weeks, it's worth asking the University Health Center or the Counseling Center about it.",
        ("umd_health_center", "umd_counseling_center"), listen=True,
    ),
    _topic(
        "homesick", "loneliness_isolation",
        r"\bhome ?sick\b|\bmiss (?:my )?home\b",
        "Missing home can hit hard, and it's common, even for people who were excited to come here.\n\n"
        "What do you miss most?\n\n"
        "If you'd like to meet people or talk to someone here, just ask and I'll show you where to start.",
        ("umd_counseling_center", "umd_help_center_peer_support"), listen=True,
    ),
    _topic(
        "arrest", "general_student_support",
        r"\b(?:got|get|getting|have|had|given) (?:an? )?(?:dui|dwi)\b|\bgot arrested\b|\bi was arrested\b|\bcourt date\b",
        "That's scary, and it helps to take it one step at a time.\n\n"
        "I can't give legal advice. Talk to a lawyer before you explain what happened to anyone in writing, and keep every paper "
        "you were given, including the dates. The Dean of Students office can tell you what support UMD has.\n\n"
        "If alcohol or drugs are part of this and you'd like to talk about it, SUIT at the Health Center does that without judging you.\n\n"
        "Do you have a court date or deadline yet?",
        ("umd_dean_students", "umd_suit"),
    ),
)

# "I can't sleep because of my exam tomorrow" is about the exam.
_YIELDS_TO_OTHER_TOPICS = {"sleep", "homesick"}
_OTHER_TOPIC_RE = re.compile(r"\b(?:exam|midterm|final|thesis|deadline|roommate|advisor|professor|rent|visa|drink\w*|drunk|weed|high)\b", re.IGNORECASE)


def find_topic(message: str) -> EverydayTopic | None:
    text = (message or "").replace("\u2019", "'")
    for topic in TOPICS:
        if topic.pattern.search(text):
            if topic.name in _YIELDS_TO_OTHER_TOPICS and _OTHER_TOPIC_RE.search(text):
                continue
            return topic
    return None
