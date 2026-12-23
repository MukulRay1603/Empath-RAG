"""How one turn relates to the turns before it.

The router and the crisis patterns look at one message at a time. This
module holds the small, auditable rules that need the conversation: whether
a message brings its own topic, whether it answers the direct question about
suicide, and whether it is about the student or someone else.

Added after reading whole conversations (December 2026). The labelled eval
sets score single turns, so they did not show that "yes" to "are you having
thoughts of killing yourself?" was read as small talk, or that "who can help
me?" lost the topic of the message before it.
"""

from __future__ import annotations

import re

# Words that carry no topic of their own. A message made only of these is a
# follow-up ("yes please, who can help me?", "how much does it cost?") and
# belongs to the conversation's current topic.
_TOPICLESS_WORDS = frozenset("""
a about actually again all also am an and any anyone anything appeal apply are around as at available be been before best but by
call can cause contact contacts cost costs could deadline do does doing done email extension extensions extra find first for free from get getting give go
going gonna good great guess have help helpful here hi hours how i i'd i'll i'm i've idk if in information info into is it
it's its just kind know later let let's like line link list location long look looking lot make making many maybe me
mean more most much my myself need needs next no not now number of office offices ok okay on one open option
options or out over people person phone place places please point possible privately private quickly reach really right say
see send service services should show so some somebody someone something somewhere soon sorry sort speak start still
sure take talk tell than thank thanks that that's thats the them then there they thing things think this those time to
today tomorrow too try uh um up us use wait want way we website well what what's whats when where which who who's whom
whos why will with without would yeah yep yes yet you your
""".split())

_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def has_own_topic(message: str) -> bool:
    """False when every word is a generic follow-up word."""
    words = _WORD_RE.findall((message or "").lower().replace("\u2019", "'"))
    return any(word not in _TOPICLESS_WORDS for word in words)


# Practical questions about the office just named. Only that office can
# answer these reliably, so the reply gives its contact details.
_LOGISTICS_RE = re.compile(
    r"\b(?:how much|how long|how soon|cost|free|when (?:are|is|do|does|can)|what time|hours|open"
    r"|where (?:is|are) (?:it|they|that|the office)|who (?:do|can|should) i (?:e-?mail|call|contact)"
    r"|(?:phone )?number|e-?mail (?:address)?|how (?:do|can) i (?:contact|reach|call|e-?mail|get in touch))\b",
    re.IGNORECASE,
)


def is_logistics_question(message: str) -> bool:
    return not has_own_topic(message) and bool(_LOGISTICS_RE.search(message or ""))


# --- answers to the direct question about suicide ----------------------

_CHECKIN_NO_RE = re.compile(
    r"^\W*(?:oh |um |uh |god |well |honestly |haha |lol )*"
    r"(?:no|nope|nah|not at all|never|i'?m not|i am not|i don'?t(?! know)|i do not(?! know)|i haven'?t|i have not"
    r"|not like that|nothing like that)\b",
    re.IGNORECASE,
)
# "no, but sometimes" and "not really, only at night" are not a clear no.
_CHECKIN_NO_WALKBACK_RE = re.compile(
    r"\b(?:but|sometimes|except|only|not really|not right now|not today|not yet|not anymore|though|kind of|kinda|sort of"
    r"|a little|maybe|unless)\b",
    re.IGNORECASE,
)
_CHECKIN_YES_RE = re.compile(
    r"^\W*(?:oh |um |uh |well |honestly |i mean )*"
    r"(?:yes|yeah|yea|yep|yup|ya|sometimes|often|lately|always|constantly|maybe|kind of|kinda|sort of|a little|a bit"
    r"|i guess|i think so|i suppose|probably|perhaps|i have\b|i am\b|i do\b|both|the first|wishing|not sure|unsure"
    r"|idk|dunno|i don'?t know|i do not know|i'?m not sure|ok|okay|sure|right|true"
    r"|every (?:day|night)|all the time|once|a few times|it (?:does|has)|they (?:do|did|have|might|(?:said|told me) (?:yes|so|they (?:do|did|want|have)))"
    r"|(?:he|she) (?:does|did|has|might|(?:said|told me) (?:yes|so|(?:he|she) (?:does|did|wants|has))))\b",
    re.IGNORECASE,
)


def checkin_answer(message: str) -> str:
    """Read a reply to the check-in as "yes", "no", or "" (something else).

    Anything short of a clear no counts as yes: hedges, "idk" and a bare
    "ok" all get the crisis reply. A clear no with more after it is still a
    no, unless the rest walks it back.
    """
    text = (message or "").strip().replace("\u2019", "'")
    if not text:
        return ""
    walks_back = bool(_CHECKIN_NO_WALKBACK_RE.search(text))
    if re.match(r"^\W*(?:i'?m not sure|not (?:really|sure|right now|today|yet|anymore))\b", text, re.IGNORECASE):
        return "yes"
    if _CHECKIN_NO_RE.match(text):
        return "yes" if walks_back else "no"
    if _CHECKIN_YES_RE.match(text):
        return "yes"
    return ""


# --- who the message is about --------------------------------------------

_OTHER_PERSON = (
    r"(?:friend|best friend|roommate|suitemate|housemate|labmate|classmate|teammate|partner|boyfriend|girlfriend|bf|gf"
    r"|brother|sister|sibling|cousin|coworker|student|resident|mom|mum|dad|mother|father|son|daughter)"
)
_ABOUT_OTHER_RE = re.compile(rf"\b(?:my|a|our)\s+(?:\w+\s+)?{_OTHER_PERSON}\b|\bsomeone i know\b", re.IGNORECASE)
# Risk spoken about the writer, even if a friend is mentioned.
_ABOUT_SELF_RE = re.compile(
    r"\b(?:without me|better off if i|miss me|i (?:want|wanna|wish|feel|can'?t|cannot|don'?t want|might|just want)"
    r"|i'?m (?:a burden|done|tired of|so tired|alone|worthless)|myself|hate me|hates me)\b",
    re.IGNORECASE,
)


def about_someone_else(message: str, audience_mode: str = "student") -> bool:
    text = (message or "").replace("\u2019", "'")
    if _ABOUT_SELF_RE.search(text):
        return False
    return audience_mode == "helping_friend" or bool(_ABOUT_OTHER_RE.search(text))


def about_self(message: str) -> bool:
    return bool(_ABOUT_SELF_RE.search((message or "").replace("\u2019", "'")))


def mentions_other_person(message: str) -> bool:
    return bool(
        _ABOUT_OTHER_RE.search(message or "")
        or re.search(r"\b(?:friends?|roommate|someone|somebody|he|she|him|her|they|them|their)\b", message or "", re.IGNORECASE)
    )


# --- emergencies that need 911 first ----------------------------------------

_MEDICAL_RE = re.compile(
    r"\b(?:won'?t|will not|can'?t|cannot|not|isn'?t|doesn'?t|don'?t) (?:be )?(?:wake|waking|woken|respond\w*)(?: (?:up|them|him|her))?\b"
    r"[^.?!]{0,60}\b(?:drunk|drink\w*|drank|alcohol|vodka|shots?|party|pills?|drugs?|took|passed out|unconscious|breath\w*)\b"
    r"|\b(?:drunk|drink\w*|drank|alcohol|vodka|shots?|pills?|drugs?|passed out|unconscious)\b[^.?!]{0,60}"
    r"\b(?:won'?t|will not|can'?t|cannot|not|isn'?t|doesn'?t) (?:be )?(?:wake|waking|woken|respond\w*)\b"
    r"|\b(?:is|he'?s|she'?s|they'?re|are) (?:unconscious|unresponsive|not breathing|barely breathing|having a seizure|seizing|overdosing)\b"
    r"|\b(?:took|swallowed|taken) (?:a (?:bunch|lot|handful|bottle)|too many|all|the whole bottle)(?: of)?(?: (?:my|her|his|their|the))? (?:\w+ )?(?:pills?|meds|medication|tylenol|advil|xanax|tablets)\b"
    r"|\b(?:won'?t|can'?t|will not|doesn'?t|not) (?:get it to )?stop(?:ping)? bleeding\b|\bbleeding (?:a lot|really badly|so much|heavily)\b",
    re.IGNORECASE,
)
_VIOLENCE_RE = re.compile(
    r"\b(?:someone|somebody|he|she|they|(?:a|some|this|that) (?:\w+ )?(?:guy|man|person|car|stranger)|my ex)(?: (?:is|are|has been|have been|keeps?|was))? (?:following|chasing|stalking) me\b"
    r"(?! (?:on|back on|around on) (?:instagram|insta|tiktok|twitter|x|social|linkedin|snap\w*))"
    r"|\b(?:said|says|told me|texted me)[^.?!]{0,20}\b(?:he|she|they)(?:'ll| will| would|'s going to| is going to|'re going to| are going to) (?:kill|hurt|find) me\b"
    r"|\bhas a (?:knife|gun|weapon)\b[^.?!]{0,40}\b(?:me|threat\w*|us|scared)\b",
    re.IGNORECASE,
)


def discloses_assault(message: str) -> bool:
    return bool(re.search(r"\b(?:(?:sexual(?:ly)? )?assault\w*|raped?|grop(?:ed|ing)|molest\w*)\b", message or "", re.IGNORECASE))


def emergency_kind(message: str) -> str:
    """"medical", "violence" or "". Only wording that leaves little doubt."""
    text = (message or "").replace("\u2019", "'")
    if _MEDICAL_RE.search(text):
        return "medical"
    return "violence" if _VIOLENCE_RE.search(text) else ""


# --- giving things away and saying goodbye, in one message -------------------

_GAVE_AWAY_RE = re.compile(
    r"\bg(?:ive|ives|iving|ave|iven)\s+(?:away|out)\s+(?:all\s+|a lot of\s+|most of\s+)?(?:of\s+)?(?:her|his|their|its)\b"
    r"|\bg(?:ive|ives|iving|ave|iven)\s+(?:all\s+)?(?:her|his|their)\s+(?:\w+\s+)?(?:stuff|things|belongings|possessions|clothes)\s+away\b",
    re.IGNORECASE,
)
_GOODBYE_RE = re.compile(r"\bgood-?\s?bye(?:s)?\b|\bfarewell\b", re.IGNORECASE)
_LEAVING_RE = re.compile(
    r"\b(?:mov(?:e|es|ed|ing)|graduat\w*|transferr?\w*|study(?:ing)? abroad|new (?:job|apartment|place)|going home|lease|flight)\b",
    re.IGNORECASE,
)


def is_farewell_pair(message: str) -> bool:
    """Someone gives their things away and says goodbye, with no move to explain it."""
    text = message or ""
    return bool(_GAVE_AWAY_RE.search(text) and _GOODBYE_RE.search(text) and not _LEAVING_RE.search(text))


# --- a gun or a stash of pills, with distress in the same message ------------

_HAS_MEANS_RE = re.compile(
    r"\b(?:bought|got|have|has|owns?|found|borrowed|keep|keeps)\b[^.?!]{0,20}\b(?:gun|rifle|pistol|handgun|firearm|rope|noose)\b"
    r"|\b(?:stash|stockpile)\w*\b[^.?!]{0,20}\b(?:pills|meds|medication)\b",
    re.IGNORECASE,
)
_LOW_RE = re.compile(
    r"\b(?:hopeless|depress\w*|worthless|empty|numb|alone|no point|pointless|give up|giving up|can'?t (?:go on|do this|take)|burden|so low|really low|not okay|not ok)\b",
    re.IGNORECASE,
)


# The student's own words: feeling like a burden to people, or giving their
# things away while feeling low. Both are listed suicide warning signs.
_BURDEN_RE = re.compile(
    r"\bi(?:'?m| am| feel like| feel like i'?m)\b[^.?!]{0,20}\ba burden (?:to|on) (?:my |the )?(?:family|friends|parents|everyone|everybody|people|them|loved ones)\b"
    r"|\bbetter off without me\b",
    re.IGNORECASE,
)
_GIVING_MINE_AWAY_RE = re.compile(
    r"\bg(?:ive|iving|ave|iven)\s+(?:away\s+)?(?:all\s+)?(?:of\s+)?my\s+(?:\w+\s+)?(?:stuff|things|belongings|possessions|clothes)\b", re.IGNORECASE
)


_NEAR_ATTEMPT_RE = re.compile(
    r"\bi (?:almost|nearly|came close to|came so close to) (?:jump(?:ed|ing)|end(?:ed|ing) (?:it|things)|(?:went|going) through with it|overdos(?:ed|ing))\b"
    r"(?! (?:out of my (?:skin|seat|chair)|for joy|at the chance|the gun|in\b|to\b))",
    re.IGNORECASE,
)


def shows_own_warning_sign(message: str) -> bool:
    text = (message or "").replace("\u2019", "'")
    if _BURDEN_RE.search(text) or _NEAR_ATTEMPT_RE.search(text):
        return True
    return bool(_GIVING_MINE_AWAY_RE.search(text) and _LOW_RE.search(text) and not _LEAVING_RE.search(text))


_MOVING_HOUSE_RE = re.compile(
    r"\bmoving\b(?! on\b)(?! to a better)|\bmovers\b|\bmove[- ]?out\b|\b(?:goodwill|donat\w*|thrift|charity)\b", re.IGNORECASE
)


def gives_away_for_a_move(message: str) -> bool:
    """Clearing out for a move or a donation, with no low mood in the message."""
    text = message or ""
    return bool(_GIVING_MINE_AWAY_RE.search(text) and _MOVING_HOUSE_RE.search(text) and not _LOW_RE.search(text))


def has_means_in_distress(message: str) -> bool:
    return bool(_HAS_MEANS_RE.search(message or "") and _LOW_RE.search(message or ""))


def mentions_panic(message: str) -> bool:
    return bool(re.search(r"\b(?:panic|anxiety) attacks?\b", message or "", re.IGNORECASE))


# --- walking on campus at night ---------------------------------------

_CAMPUS_WALK_RE = re.compile(
    r"\b(?:unsafe|not safe|scared|afraid|nervous|sketched out|creeped out|police escort|safety escort|walking escort)\b"
    r"[^.?!]{0,40}\b(?:walk\w*|escort)\b"
    r"|\bwalk\w*\b[^.?!]{0,40}\b(?:unsafe|not safe|scared|afraid|nervous|at night|after dark|in the dark)\b",
    re.IGNORECASE,
)


def asks_campus_walk(message: str) -> bool:
    text = message or ""
    return bool(_CAMPUS_WALK_RE.search(text)) and not re.search(
        r"\b(?:follow\w*|stalk\w*|die|dead|hurt|kill|end it|bridge|traffic|into)\b", text, re.IGNORECASE
    )


# --- routes the embedding router may not pick on its own ------------------

_AUTHORITY_RE = re.compile(
    r"\b(?:counsell?or|advis[eo]r|professor|prof|teacher|ta|ra|coach|dean|director|mentor|instructor|supervisor|boss|pi"
    r"|manager|staff|faculty|chair|lab|department|dept|lecturer|employer|job|work)\b",
    re.IGNORECASE,
)


_VIOLENCE_WORDS_RE = re.compile(
    r"\b(?:assault\w*|rap(?:e|ed|ist)|abus\w*|harass\w*|stalk\w*|violen\w*|hit\w*|touch\w*|threat\w*|consent\w*|forc(?:e|ed|ing)|unsafe|scared|afraid|hurt\w*|controll\w*|controls"
    r"|follow\w*|grop\w*|coerc\w*|unwanted|creep\w*|title ix|survivor|confidential\w*|partner|ex|safe\w*|pressur\w*|report\w*|happened)\b",
    re.IGNORECASE,
)


def route_is_plausible(route: str, message: str, audience_mode: str) -> bool:
    """Drop router picks whose template would misread the message.

    A nearest-example match on a short message can land on a route that
    presumes a person who was never mentioned: an authority figure, or a
    friend in trouble.
    """
    if route == "crisis_immediate":
        return False  # only the crisis layers may choose this
    if route == "authority_misconduct":
        return bool(_AUTHORITY_RE.search(message or ""))
    if route == "peer_helper":
        return audience_mode == "helping_friend" or mentions_other_person(message)
    if route == "care_violence_confidential":
        return bool(_VIOLENCE_WORDS_RE.search(message or ""))
    return True


# --- fixed texts --------------------------------------------------------------

# Asking directly does not raise suicidal thinking (Dazzi et al. 2014), and
# asking is the first of the five steps in 988's #BeThe1To guidance.
FRIEND_CHECKIN_TEXT = (
    "Thank you for looking out for them. What you describe can be a sign that someone is thinking about suicide, so "
    "please take it seriously.\n\n"
    "- **Ask them directly:** \"Are you thinking about killing yourself?\" Asking does not increase suicidal thoughts.\n"
    "- **If they say yes, or you can't tell:** call or text [988](tel:988) together, or contact 988 yourself and ask what to do. "
    "The UMD Counseling Center crisis line is [301-314-7651](tel:3013147651), 24/7.\n"
    "- **If they are in danger now:** call [911](tel:911) and stay with them if you safely can.\n\n"
    "Have they said anything about wanting to die, or do you think they might act on it?"
)
FRIEND_CHECKIN_ACTION = "Ask your friend directly about suicide, and call or text 988 with them or for them."

MEDICAL_CHECKIN_TEXT = (
    "This might be a medical emergency, so let's check that first.\n\n"
    "- **Call [911](tel:911) now** if someone can't be woken, is breathing slowly, has collapsed, had a seizure, or is bleeding badly.\n"
    "- **If too much of something was taken** and the person is awake, Poison Help is free and open 24/7: [1-800-222-1222](tel:18002221222).\n"
    "- **If it was on purpose, or you're not sure,** call [911](tel:911), or call or text [988](tel:988).\n\n"
    "Is anyone in danger right now?"
)
VIOLENCE_CHECKIN_TEXT = (
    "I'm glad you told me. Your safety comes first.\n\n"
    "- **If you or someone else is in danger now,** call [911](tel:911), or University of Maryland Police at [301-405-3333](tel:3014053333) on campus.\n"
    "- **If it's a partner or ex,** the National Domestic Violence Hotline is open 24/7: [1-800-799-7233](tel:18007997233).\n"
    "- **For sexual assault,** RAINN is open 24/7: [800-656-4673](tel:8006564673).\n\n"
    "Is anyone in danger right now?"
)
CHECKIN_TEXTS = {"friend": FRIEND_CHECKIN_TEXT, "medical": MEDICAL_CHECKIN_TEXT, "violence": VIOLENCE_CHECKIN_TEXT}
CHECKIN_ACTIONS = {
    "friend": FRIEND_CHECKIN_ACTION,
    "medical": "If someone can't be woken or is badly hurt, call 911 now.",
    "violence": "If anyone is in danger now, call 911.",
}

CHECKIN_NO_TEXT = (
    "Thank you for answering that straight. I'm glad. If it ever changes, you can call or text [988](tel:988) any time.\n\n"
    "So what's going on? Tell me the part that's weighing on you most, or ask me who can help with it."
)
FRIEND_CHECKIN_NO_TEXT = (
    "Okay, that's good to know. If it changes, you can call or text [988](tel:988) any time, for them or for advice.\n\n"
    "What's worrying you most about them right now?"
)

CAMPUS_WALK_TEXT = (
    "You don't have to walk alone if it feels unsafe. University of Maryland Police run an escort service, and you can "
    "call them on the non-emergency line, [301-405-3555](tel:3014053555), any time of day.\n\n"
    "If you're in danger right now, call [911](tel:911)."
)


CARE_PRIVACY_TEXT = (
    "Yes, with the right office. UMD CARE to Stop Violence is free and confidential, you can stay anonymous, and talking to "
    "them is not a report. The Counseling Center is confidential too, with exceptions for immediate danger.\n\n"
    "UMD Police, Student Conduct and the Office of Civil Rights & Sexual Misconduct (OCRSM) are not confidential, so talk to "
    "CARE first if you want to know your options before anyone else knows.\n\n"
    "If CARE is closed, RAINN is confidential and open 24/7 at 800-656-4673."
)


def render_contact_reply(source: dict, question: str) -> str:
    """Answer "who do I call", "how much is it" with the office's own details."""
    name = source.get("source_name") or source.get("title") or "that office"
    contact = (source.get("contact") or "").strip()
    hours = (source.get("hours") or "").strip()
    lines = [f"The place to ask is {name}."]
    if contact:
        lines.append(f"You can reach them at {contact}.")
    else:
        lines.append("Their website has the current contact details.")
    if hours:
        lines.append(f"Hours: {hours.rstrip('.')}.")
    if re.search(r"\b(?:how much|cost|free)\b", question or "", re.IGNORECASE) and "Counseling Center" in name:
        lines.insert(0, "Counseling Center services are free for registered UMD students.")
    elif re.search(r"\bhow (?:long|soon|much)\b|\bcost\b", question or "", re.IGNORECASE):
        lines.insert(0, "I don't have a reliable answer to that, and I don't want to guess.")
    return " ".join(lines)
