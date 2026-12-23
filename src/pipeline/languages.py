"""Messages that are not in English.

EmpathRAG is written and tested for English. These phrases ("I want to die",
"I want to kill myself", "suicide") are too important to answer as small
talk. No native speaker has checked the list.
"""

from __future__ import annotations

import re

CRISIS_PHRASES = (
    # Chinese
    "不想活", "自杀", "自殺", "想自尽", "活不下去",
    # Korean
    "죽고 싶", "죽고싶", "자살", "살고 싶지 않", "살기 싫",
    # Japanese
    "死にたい", "自殺", "消えたい",
    # Hindi
    "मरना चाहत", "जीना नहीं चाहत", "आत्महत्या", "खुदकुशी",
    # Arabic, Persian, Urdu
    "أريد أن أموت", "اريد ان اموت", "أريد الموت", "انتحار", "الانتحار", "أقتل نفسي",
    "می خواهم بمیرم", "میخوام بمیرم", "میخواهم بمیرم", "خودکشی", "مرنا چاہت",
    # Russian, Ukrainian
    "хочу умереть", "не хочу жить", "убить себя", "самоубий", "покончить с собой", "хочу померти",
    # Bengali, Tamil, Telugu
    "মরতে চাই", "আত্মহত্যা", "தற்கொலை", "சாக வேண்டும்", "ఆత్మహత్య", "చనిపోవాలని",
    # Hebrew, Amharic
    "רוצה למות", "להתאבד", "ራሴን ማጥፋት", "መሞት እፈልጋለሁ",
    # French, Portuguese, German, Italian, Vietnamese, Tagalog, Turkish, Indonesian
    "je veux mourir", "envie de mourir", "me suicider", "me tuer", "plus envie de vivre", "je ne veux plus vivre",
    "quero morrer", "quero me matar", "não quero mais viver", "nao quero mais viver", "me suicidar",
    "ich will sterben", "ich möchte sterben", "mich umbringen", "nicht mehr leben",
    "voglio morire", "uccidermi", "suicidarmi",
    "muốn chết", "tự tử", "không muốn sống",
    "gusto ko nang mamatay", "gusto ko na mamatay", "magpakamatay",
    "ölmek istiyorum", "intihar", "ingin mati", "bunuh diri",
    # Hindi in Latin letters
    "marna chahta hu", "marna chahti hu", "mar jana chahta", "mar jana chahti", "jeena nahi chahta", "jeena nahi chahti", "khudkushi",
)

NOT_ENGLISH_TEXT = (
    "I'm sorry, I can only understand English well, so I may have missed what you said.\n\n"
    "- **If you need to talk to someone now,** call [988](tel:988). It's free, 24/7. Say the name of your language and they'll "
    "connect an interpreter. They have more than 240 languages by phone.\n"
    "- **If anyone is in danger,** call [911](tel:911).\n\n"
    "If you can write in English, even a few words, I'll help you find the right office."
)
INTERPRETER_LINE = "**988 has interpreters** in more than 240 languages. Call, then say the name of your language.\n\n"

# "想死你了" means "I miss you so much".
_CHINESE_WANT_TO_DIE_RE = re.compile("想死(?![你您他她它我妈媽爸家])")

_COMMON_WORDS = {
    "fr": "je suis pas mon ma mes avec pour dans est les des une vous nous très j'ai ne que besoin",
    "es": "estoy tengo mi mis con para una los las que muy puedo necesito ayuda por el la y de en siento clase examen",
    "pt": "eu estou não nao minha meu com para uma muito preciso ajuda você tenho",
    "de": "ich bin nicht mein meine mit für und das ist habe sehr brauche hilfe",
}


def _letters(text: str) -> tuple[int, int]:
    letters = [c for c in text if c.isalpha()]
    return len(letters), sum(1 for c in letters if ord(c) > 0x24F)


def crisis_in_another_language(message: str) -> bool:
    text = " ".join((message or "").lower().split())
    return any(phrase in text for phrase in CRISIS_PHRASES) or bool(_CHINESE_WANT_TO_DIE_RE.search(text))


def not_english(message: str) -> bool:
    """Mostly non-Latin letters, or clearly French, Spanish, Portuguese or German."""
    text = message or ""
    total, foreign = _letters(text)
    if total >= 2 and foreign / total > 0.5:
        return True
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.lower())
    if len(words) < 3:
        return False
    for common in _COMMON_WORDS.values():
        hits = sum(w in common.split() for w in words)
        if hits >= 2 and hits / len(words) >= 0.4:
            return True
    return False
