"""Clean up a message before any check reads it, and split it for the semantic check.

Both builds use this file. The browser asks `texts_to_embed` which texts need
vectors, so the split here and the vectors there cannot drift apart.
"""

from __future__ import annotations

import re
import unicodedata

# Characters that are invisible on screen but break up words.
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff\u00ad\x00-\x08\x0b\x0c\x0e-\x1f]")
MAX_CHARS = 2000
MAX_SCREENED_CHARS = 20000
WINDOW = 12
STEP = 5
MAX_PIECES = 24


def clean(message: str) -> str:
    """Same words, plain characters: full-width letters, curly quotes, hidden characters."""
    text = unicodedata.normalize("NFKC", message or "")
    text = _INVISIBLE_RE.sub("", text)
    return text.replace("\u2019", "'").replace("\u2018", "'").encode("utf-8", "ignore").decode("utf-8")


def shorten(text: str, limit: int = MAX_CHARS) -> str:
    """Keep the start and the end: people often say the hardest part last."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]} {text[-half:]}"


def sentences(text: str) -> list[str]:
    """Pieces of a longer message: its sentences, and overlapping windows of run-on text.

    Many students type without full stops, so a piece of more than WINDOW + 4
    words is also cut into windows. Empty for a short, single-sentence message.
    """
    pieces: list[str] = []
    for part in re.split(r"(?<=[.!?])\s+|\n+", text):
        words = part.split()
        if len(words) < 4:
            continue
        if len(words) <= WINDOW + 4:
            pieces.append(part.strip())
            continue
        starts = list(range(0, len(words) - WINDOW, STEP)) + [len(words) - WINDOW]
        pieces += [" ".join(words[i:i + WINDOW]) for i in starts]
    pieces = [p for p in dict.fromkeys(pieces) if p != text.strip()]
    if len(pieces) > MAX_PIECES:
        half = MAX_PIECES // 2
        pieces = pieces[:half] + pieces[-half:]
    return pieces


def texts_to_embed(message: str) -> list[str]:
    text = shorten(clean(message))
    return list(dict.fromkeys([text, *sentences(text)]))
